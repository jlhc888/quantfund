"""Crash-safe persistence (SPEC-08 §08.1; fixes defects D2/D3).

* ``AtomicJSON``: temp file -> fsync -> os.replace -> fsync(dir). Payload is wrapped with a generation
  counter and a sha256 checksum, so a torn or tampered file is detected (never silently reset).
* ``WriterLock``: one writer per state directory (fcntl.flock); a second runner fails fast.
* ``Journal``: append-only JSONL, fsync per append, each line hash-chained to the previous one
  (contract C6). Editing, deleting or truncating any line breaks ``validate()``.

State must live on a local filesystem (flock semantics differ on network filesystems).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


class CorruptStateError(RuntimeError):
    pass


class ConcurrentWriter(RuntimeError):
    pass


class StaleGeneration(RuntimeError):
    pass


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class AtomicJSON:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> tuple[dict, int] | None:
        if not self.path.exists():
            return None
        try:
            env = json.loads(self.path.read_text())
            payload, gen, digest = env["payload"], int(env["generation"]), env["sha256"]
        except (ValueError, KeyError, TypeError) as e:
            raise CorruptStateError(f"{self.path}: unreadable state ({e})") from e
        if hashlib.sha256(_canonical(payload).encode()).hexdigest() != digest:
            raise CorruptStateError(f"{self.path}: checksum mismatch")
        return payload, gen

    def read(self, default: dict | None = None) -> dict:
        got = self.load()
        return got[0] if got else (default if default is not None else {})

    def save(self, payload: dict, expected_generation: int | None = None) -> int:
        cur = self.load()
        cur_gen = cur[1] if cur else 0
        if expected_generation is not None and expected_generation != cur_gen:
            raise StaleGeneration(f"{self.path}: expected generation {expected_generation}, found {cur_gen}")
        gen = cur_gen + 1
        env = {"generation": gen, "sha256": hashlib.sha256(_canonical(payload).encode()).hexdigest(), "payload": payload}
        atomic_write_text(self.path, json.dumps(env, sort_keys=True, default=str))
        return gen


class WriterLock:
    def __init__(self, state_dir: str | Path):
        self.path = Path(state_dir) / ".lock"
        self._fd: int | None = None

    def __enter__(self) -> WriterLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            os.close(fd)
            raise ConcurrentWriter(f"another process holds {self.path}") from e
        self._fd = fd
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None


class Journal:
    """Append-only, hash-chained event log (contract C6)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _lines(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for n, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError as e:
                raise CorruptStateError(f"{self.path}:{n} unparseable journal line") from e
        return out

    @staticmethod
    def _digest(prev_hash: str, seq: int, ts: str, event: str, payload: dict) -> str:
        return hashlib.sha256((prev_hash + _canonical([seq, ts, event, payload])).encode()).hexdigest()

    def validate(self) -> tuple[int, str]:
        prev, seq = GENESIS, 0
        for rec in self._lines():
            if rec.get("seq") != seq + 1 or rec.get("prev_hash") != prev:
                raise CorruptStateError(f"journal chain broken at seq {seq + 1}")
            if self._digest(prev, rec["seq"], rec["ts"], rec["event"], rec["payload"]) != rec.get("hash"):
                raise CorruptStateError(f"journal hash mismatch at seq {rec['seq']}")
            prev, seq = rec["hash"], rec["seq"]
        return seq, prev

    def append(self, event: str, **payload) -> dict:
        seq, prev = self.validate()
        ts = datetime.now(UTC).isoformat()
        payload = json.loads(_canonical(payload))  # normalise types so the hash is reproducible
        rec = {"seq": seq + 1, "ts": ts, "prev_hash": prev, "event": event, "payload": payload,
               "hash": self._digest(prev, seq + 1, ts, event, payload)}
        with self.path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec

    def since(self, seq: int = 0) -> Iterator[dict]:
        for rec in self._lines():
            if rec["seq"] > seq:
                yield rec

    def events(self, event: str | None = None) -> list[dict]:
        return [r for r in self._lines() if event is None or r["event"] == event]
