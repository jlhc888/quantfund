"""Notifications (SPEC-19 §19.4). In ``core`` so the live runner and the job runner share one notifier.

Channels, several at once:
- ``log`` (always): appends to ``state/notifications.jsonl``;
- ``macos``: a desktop notification through ``osascript``;
- ``webhook``: a JSON POST to the URL in ``QF_NOTIFY_WEBHOOK`` (Slack ``text`` and Discord ``content`` fields).

A failing channel never raises: an alert must not lose a decision or fail a job (Hands-On ch17). Every message is
redacted before it leaves the process: secrets from the environment are replaced, never sent.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|WEBHOOK|USER_AGENT|AUTH)", re.I)


def secrets_from(env: Mapping[str, str]) -> dict[str, str]:
    """Environment values that must never appear in a log or an alert (names that look like credentials)."""
    return {k: v for k, v in env.items() if SECRET_NAME.search(k) and v and len(v) >= 6}


def redact(text: str, secrets: Mapping[str, str]) -> str:
    for name, value in sorted(secrets.items(), key=lambda kv: -len(kv[1])):
        text = text.replace(value, f"[REDACTED:{name}]")
    return text


class Notifier:
    def __init__(self, log_path: str | Path, channels: tuple[str, ...] = ("log",), webhook_url: str | None = None,
                 secrets: Mapping[str, str] | None = None, post: Callable[[str, bytes], None] | None = None,
                 run: Callable[[list[str]], None] | None = None):
        self.log_path = Path(log_path)
        self.channels = tuple(dict.fromkeys(("log", *channels)))
        self.webhook_url = webhook_url
        self.secrets = dict(secrets or {})
        self._post = post or _http_post
        self._run = run or (lambda argv: subprocess.run(argv, check=True, timeout=10, capture_output=True))
        self.failures: list[str] = []

    @classmethod
    def from_env(cls, state_dir: str | Path = "state", env: Mapping[str, str] | None = None) -> Notifier:
        env = dict(os.environ if env is None else env)
        chans = tuple(c.strip() for c in env.get("QF_NOTIFY", "log").split(",") if c.strip())
        url = env.get("QF_NOTIFY_WEBHOOK")
        if url and "webhook" not in chans:
            chans += ("webhook",)
        return cls(Path(state_dir) / "notifications.jsonl", chans, url, secrets_from(env))

    def __call__(self, message: str, title: str = "quantfund", level: str = "info") -> list[str]:
        """Send on every channel; returns the channels that failed (never raises)."""
        msg, title = redact(message, self.secrets), redact(title, self.secrets)
        failed = []
        for ch in self.channels:
            try:
                getattr(self, f"_send_{ch}")(title, msg, level)
            except Exception as e:  # noqa: BLE001 — a failed alert is recorded, never raised
                failed.append(ch)
                self.failures.append(f"{ch}: {e!r}"[:200])
        return failed

    def _send_log(self, title: str, msg: str, level: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(UTC).isoformat(), "level": level, "title": title,
                                "message": msg}, sort_keys=True) + "\n")

    def _send_macos(self, title: str, msg: str, level: str) -> None:
        def q(s: str) -> str:
            return s.replace("\\", "\\\\").replace('"', '\\"')

        body = msg.splitlines()[0] if msg else ""
        self._run(["osascript", "-e", f'display notification "{q(body[:200])}" with title "{q(title[:80])}"'])

    def _send_webhook(self, title: str, msg: str, level: str) -> None:
        if not self.webhook_url:
            raise RuntimeError("QF_NOTIFY_WEBHOOK is not set")
        text = f"*{title}* ({level})\n{msg}"[:1900]
        self._post(self.webhook_url, json.dumps({"text": text, "content": text}).encode())


def _http_post(url: str, body: bytes) -> None:
    import urllib.request

    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "quantfund-research/0.1"})
    with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 — URL comes only from the operator's env
        if r.status >= 300:
            raise RuntimeError(f"webhook HTTP {r.status}")
