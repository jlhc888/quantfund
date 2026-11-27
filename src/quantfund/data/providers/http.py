"""Shared JSON client for data providers (SPEC-18 §18.1).

Rules: the API key travels in a header, never in a URL we keep; every response is archived exactly as served with a
REDACTED request description (AC-18.1.1); 429 and 5xx are retried with ``Retry-After`` or exponential back-off; any
other error raises ``ProviderError`` carrying the provider's own message.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd

Transport = Callable[[str, dict], tuple[int, dict, bytes]]
SECRET_PARAMS = {"apikey", "api_key", "apiKey", "token", "key"}


class ProviderError(RuntimeError):
    pass


def _urllib(url: str, headers: dict) -> tuple[int, dict, bytes]:  # pragma: no cover - network
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


def redact(params: dict) -> dict:
    return {k: ("<redacted>" if k in SECRET_PARAMS else v) for k, v in sorted(params.items())}


class JSONClient:
    def __init__(self, name: str, base_url: str, key_env: str, auth: Callable[[str], dict[str, str]],
                 api_key: str | None = None, transport: Transport | None = None, cache_dir: str | Path | None = None,
                 min_interval: float = 0.2, max_retries: int = 4, sleep: Callable[[float], None] = time.sleep):
        self.name, self.base = name, base_url.rstrip("/")
        self.key = api_key if api_key is not None else os.environ.get(key_env, "")
        self.key_env, self.auth = key_env, auth
        self.transport = transport or _urllib
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.min_interval, self.max_retries, self.sleep = min_interval, max_retries, sleep
        self._last = 0.0
        self.requests = 0

    def _archive(self, path: str, params: dict, body: bytes) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        desc = {"provider": self.name, "path": path, "params": redact(params),
                "sha256": hashlib.sha256(body).hexdigest(), "fetched_at": pd.Timestamp.now(tz="UTC").isoformat()}
        k = hashlib.sha256(json.dumps(desc["params"] | {"path": path}, sort_keys=True).encode()).hexdigest()[:24]
        (self.cache_dir / f"{k}.json").write_bytes(body)
        (self.cache_dir / f"{k}.meta.json").write_text(json.dumps(desc, sort_keys=True))

    def get(self, path: str, params: dict | None = None):
        if not self.key:
            raise ProviderError(f"{self.name}: no API key (set {self.key_env} in .env)")
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = f"{self.base}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"Accept": "application/json", "User-Agent": "quantfund-research/0.1"} | self.auth(self.key)
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            status, hdrs, body = self.transport(url, headers)
            self.requests += 1
            if status == 200:
                self._archive(path, params, body)
                return json.loads(body)
            if (status == 429 or status >= 500) and attempt < self.max_retries:
                ra = {k.lower(): v for k, v in hdrs.items()}.get("retry-after")
                self.sleep(float(ra) if ra and str(ra).replace(".", "", 1).isdigit() else 2.0 ** attempt)
                continue
            raise ProviderError(f"{self.name} {path} -> HTTP {status}: {_message(body)}")
        raise ProviderError(f"{self.name} {path}: retries exhausted")

    def paginate_offset(self, path: str, params: dict | None = None, limit: int = 500,
                        max_pages: int = 1000) -> Iterator[dict]:
        """Equibles-style: ``limit``/``offset`` with ``meta.hasMore``; yields each page's JSON."""
        offset = 0
        for _ in range(max_pages):
            page = self.get(path, (params or {}) | {"limit": limit, "offset": offset})
            yield page
            meta = page.get("meta", {}) if isinstance(page, dict) else {}
            n = len(page.get("data", [])) if isinstance(page, dict) else 0
            if not meta.get("hasMore") or n == 0:
                return
            offset += n

    def paginate_page(self, path: str, params: dict | None = None, limit: int = 100,
                      max_pages: int = 1000) -> Iterator[list]:
        """FMP-style: ``page``/``limit``; stops on a short or empty page."""
        for page in range(max_pages):
            rows = self.get(path, (params or {}) | {"page": page, "limit": limit})
            yield rows
            if not rows or len(rows) < limit:
                return


def _message(body: bytes) -> str:
    try:
        j = json.loads(body)
    except ValueError:
        return body[:200].decode("utf-8", "replace")
    if isinstance(j, dict):
        e = j.get("error")
        if isinstance(e, dict):
            return str(e.get("message") or e)
        return str(j.get("Error Message") or j.get("message") or e or j)[:300]
    return str(j)[:300]
