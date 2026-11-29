"""Housekeeping (SPEC-19 §19.4): backup with checksums, pruning that never deletes evidence, raw-archive dedupe.

Principle 5 of SPEC-19: anything referenced by a ledger trial, a research lock, an approval or a production version
is never a prune candidate. References are found by scanning every journal under ``research/`` and ``state/`` for
``run_id`` values, so a new kind of reference is protected without changing this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

SUMS = "SHA256SUMS"
DAY = 86400.0


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions(d: Path) -> list[int]:
    return sorted(int(p.name[2:]) for p in d.glob("v=*") if p.name[2:].isdigit())


# ---------------------------------------------------------------------------------------------------- backup
def backup(root: str | Path, dest: str | Path = "backups", store: str = "data_store", keep: int = 14,
           now: datetime | None = None) -> dict:
    """Copy state/, research/, runs/index.jsonl and the latest version of every store dataset into
    ``<dest>/<UTC timestamp>/`` with a SHA256SUMS file, verify it, then keep only the newest ``keep`` backups."""
    root = Path(root)
    dest = (root / dest) if not Path(dest).is_absolute() else Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    tmp = dest / f".{stamp}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        for name in ("state", "research"):
            if (root / name).is_dir():
                shutil.copytree(root / name, tmp / name, ignore=shutil.ignore_patterns("*.lock"))
        if (root / "runs" / "index.jsonl").exists():
            (tmp / "runs").mkdir()
            shutil.copy2(root / "runs" / "index.jsonl", tmp / "runs" / "index.jsonl")
        sroot = root / store
        if sroot.is_dir():
            for d in sorted(p for p in sroot.iterdir() if p.is_dir()):
                if vs := _versions(d):
                    shutil.copytree(d / f"v={vs[-1]}", tmp / store / d.name / f"v={vs[-1]}")
        files = sorted(p for p in tmp.rglob("*") if p.is_file())
        sums = {p.relative_to(tmp).as_posix(): _sha(p) for p in files}
        nbytes = sum(p.stat().st_size for p in files)
        (tmp / SUMS).write_text("".join(f"{h}  {k}\n" for k, h in sums.items()))
        final = dest / stamp
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    bad = verify(final)
    if bad:
        raise RuntimeError(f"backup {final} failed verification: {bad[:3]}")
    removed = []
    done = sorted(p for p in dest.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / SUMS).exists())
    for old in done[:-keep] if keep > 0 else []:
        shutil.rmtree(old)
        removed.append(old.name)
    return {"path": str(final), "files": len(sums), "bytes": nbytes,
            "verified": True, "removed": removed}


def verify(backup_dir: str | Path) -> list[str]:
    """Paths whose content no longer matches SHA256SUMS (or that are missing)."""
    d = Path(backup_dir)
    bad = []
    for line in (d / SUMS).read_text().splitlines():
        h, rel = line.split("  ", 1)
        p = d / rel
        if not p.exists() or _sha(p) != h:
            bad.append(rel)
    return bad


# ---------------------------------------------------------------------------------------------------- prune
def referenced_run_ids(root: str | Path) -> set[str]:
    """Every ``run_id`` mentioned in any journal under research/ or state/ (ledger trials, production versions…)."""
    root = Path(root)
    out: set[str] = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "run_id" and isinstance(v, str):
                    out.add(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for base in ("research", "state"):
        for p in (root / base).rglob("*.jsonl") if (root / base).is_dir() else []:
            if p.parent.name == "jobs" and p.name == "runs.jsonl":
                continue  # job records name job runs, not bundles
            for line in p.read_text().splitlines():
                try:
                    walk(json.loads(line))
                except ValueError:
                    continue
    return out


def prune_plan(root: str | Path, store: str = "data_store", runs: str = "runs", keep_versions: int = 10,
               log_days: int = 30, now: float | None = None) -> list[dict]:
    """What ``prune`` would delete, and why. Never: the newest ``keep_versions`` of a dataset, a referenced bundle,
    a bundle younger than a day (its trial may be being recorded), or a job log younger than ``log_days``."""
    root, now = Path(root), now or time.time()
    plan = []
    sroot = root / store
    if sroot.is_dir():
        for d in sorted(p for p in sroot.iterdir() if p.is_dir()):
            vs = _versions(d)
            for v in vs[:-keep_versions] if keep_versions > 0 else []:
                plan.append({"kind": "store_version", "path": str(d / f"v={v}"),
                             "reason": f"older than the newest {keep_versions} versions of {d.name}"})
    rroot = root / runs
    if rroot.is_dir():
        refs = referenced_run_ids(root)
        for p in sorted(rroot.iterdir()):
            if not p.is_dir() or p.name == "_static" or now - p.stat().st_mtime < DAY:
                continue
            if p.name.startswith("."):
                plan.append({"kind": "partial_bundle", "path": str(p), "reason": "unfinished bundle write"})
            elif p.name not in refs:
                plan.append({"kind": "orphan_bundle", "path": str(p), "reason": "no trial or version references it"})
    jroot = root / "state" / "jobs"
    if jroot.is_dir():
        for p in sorted(jroot.iterdir()):
            if p.is_dir() and now - p.stat().st_mtime > log_days * DAY:
                plan.append({"kind": "job_logs", "path": str(p), "reason": f"older than {log_days} days"})
    return plan


def prune(plan: list[dict], apply: bool = False) -> list[dict]:
    """Delete the planned paths only when ``apply``; returns what was (or would be) removed."""
    if apply:
        for item in plan:
            shutil.rmtree(item["path"], ignore_errors=True)
    return plan


# ---------------------------------------------------------------------------------------------------- dedupe
def dedupe_raw(store_root: str | Path, min_bytes: int = 1024) -> dict:
    """Hard-link identical archived raw payloads (``raw.*`` attachments and files under ``raw/`` folders). Files are
    never deleted: every path still exists with the same bytes, it just shares storage."""
    root = Path(store_root)
    groups: dict[tuple[int, str], list[Path]] = {}
    if root.is_dir():
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink() and (p.name.startswith("raw.") or "raw" in p.parts[len(root.parts):-1]):
                size = p.stat().st_size
                if size >= min_bytes:
                    groups.setdefault((size, _sha(p)), []).append(p)
    linked, saved = 0, 0
    for (size, _), paths in groups.items():
        first = sorted(paths)[0]
        for p in sorted(paths)[1:]:
            if os.path.samefile(first, p):
                continue
            tmp = p.with_name(p.name + ".dedupe")
            os.link(first, tmp)
            os.replace(tmp, p)
            linked += 1
            saved += size
    return {"files": sum(len(v) for v in groups.values()), "linked": linked, "bytes_saved": saved}
