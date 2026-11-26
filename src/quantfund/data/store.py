"""Versioned Parquet store with DuckDB queries (SPEC-01 §01.3; ML4T ch2 "never overwrite").

Layout: ``root/<name>/v=<n>/data.parquet`` and ``meta.json``.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from quantfund.core.hashing import frame_hash


class ParquetStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self, name: str) -> list[int]:
        d = self.root / name
        if not d.exists():
            return []
        return sorted(int(m.group(1)) for p in d.iterdir() if (m := re.fullmatch(r"v=(\d+)", p.name)))

    def write(self, name: str, df: pd.DataFrame, meta: dict | None = None,
              attachments: dict[str, bytes] | None = None) -> int:
        """New version with data + meta; ``attachments`` (e.g. the raw vendor payload) are stored beside it."""
        v = (self.versions(name) or [0])[-1] + 1
        d = self.root / name / f"v={v}"
        d.mkdir(parents=True, exist_ok=False)
        df.to_parquet(d / "data.parquet", index=False)
        for fname, blob in (attachments or {}).items():
            if "/" in fname or fname in ("data.parquet", "meta.json"):
                raise ValueError(f"bad attachment name {fname!r}")
            (d / fname).write_bytes(blob)
        info = {
            "name": name,
            "version": v,
            "rows": len(df),
            "content_hash": frame_hash(df.reset_index(drop=True)),
            "created_at": datetime.now(UTC).isoformat(),
            **(meta or {}),
        }
        (d / "meta.json").write_text(json.dumps(info, indent=2, default=str))
        return v

    def read(self, name: str, version: int | None = None) -> pd.DataFrame:
        vs = self.versions(name)
        if not vs:
            raise KeyError(name)
        v = version or vs[-1]
        return pd.read_parquet(self.root / name / f"v={v}" / "data.parquet")

    def meta(self, name: str, version: int | None = None) -> dict:
        v = version or self.versions(name)[-1]
        return json.loads((self.root / name / f"v={v}" / "meta.json").read_text())

    def attachment(self, name: str, fname: str, version: int | None = None) -> bytes:
        v = version or self.versions(name)[-1]
        return (self.root / name / f"v={v}" / fname).read_bytes()

    def query(self, sql: str) -> pd.DataFrame:
        """SQL over the latest version of every dataset; each dataset is a view named after it."""
        con = duckdb.connect()
        for p in self.root.iterdir():
            if p.is_dir() and (vs := self.versions(p.name)):
                path = (p / f"v={vs[-1]}" / "data.parquet").as_posix()
                con.execute(f"CREATE VIEW \"{p.name}\" AS SELECT * FROM read_parquet('{path}')")
        return con.execute(sql).df()
