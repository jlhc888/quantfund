"""Spec-hash artifact lineage (SPEC-11 §11.7; ML4T 3e `registry/specs.py`, Hands-On release manifests).

An artifact's identity is the hash of WHAT produced it: function, params, the hashes of its inputs, the data
snapshot and the code revision. Changing a label horizon therefore changes the labels' hash, which changes the
predictions' and the backtest's hashes, while features are untouched. Stale predictions silently mixed with new
labels — a classic source of phantom alpha — become impossible: loading the "latest" artifact under a spec that
no longer matches raises ``StaleArtifact``. No pickles: Parquet + JSON only.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from quantfund.core.hashing import frame_hash, stable_hash
from quantfund.core.persist import AtomicJSON, atomic_write_text


class StaleArtifact(RuntimeError):
    pass


@dataclass(frozen=True)
class ArtifactSpec:
    kind: str  # feature | label | prediction | backtest | ...
    name: str
    fn: str
    params: dict = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)  # input name -> spec hash
    data_hash: str = ""
    code_rev: str = ""

    @property
    def hash(self) -> str:
        return stable_hash({"kind": self.kind, "fn": self.fn, "params": self.params, "inputs": self.inputs,
                            "data": self.data_hash, "code": self.code_rev}, length=24)


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, spec: ArtifactSpec) -> Path:
        return self.root / spec.kind / spec.hash

    def _pointer(self, kind: str, name: str) -> AtomicJSON:
        return AtomicJSON(self.root / kind / f"{name}.latest.json")

    def save(self, spec: ArtifactSpec, df: pd.DataFrame) -> str:
        d = self._dir(spec)
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "data.parquet")
        manifest = {"spec": spec.__dict__ | {"hash": spec.hash}, "content_hash": frame_hash(df), "rows": len(df)}
        atomic_write_text(d / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True, default=str))
        self._pointer(spec.kind, spec.name).save({"hash": spec.hash})
        return spec.hash

    def exists(self, spec: ArtifactSpec) -> bool:
        return (self._dir(spec) / "data.parquet").exists()

    def load(self, spec: ArtifactSpec) -> pd.DataFrame:
        if not self.exists(spec):
            raise KeyError(f"{spec.kind}/{spec.name} @ {spec.hash} not built")
        return pd.read_parquet(self._dir(spec) / "data.parquet")

    def load_latest(self, kind: str, name: str, current: ArtifactSpec) -> pd.DataFrame:
        """Load the most recently built artifact, refusing it if it was built from a different spec."""
        ptr = self._pointer(kind, name).read()
        if not ptr:
            raise KeyError(f"no {kind}/{name} built yet")
        if ptr["hash"] != current.hash:
            raise StaleArtifact(f"{kind}/{name}: latest was built from {ptr['hash']}, current spec is {current.hash}")
        return pd.read_parquet(self.root / kind / ptr["hash"] / "data.parquet")

    def get_or_build(self, spec: ArtifactSpec, build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        if self.exists(spec):
            return self.load(spec)
        df = build()
        self.save(spec, df)
        return df
