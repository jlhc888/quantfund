"""Read-only, point-in-time tools for agents (SPEC-13 §13.10) and an optional MCP server wrapper.

Every tool REQUIRES ``as_of`` and the server enforces it: no row with ``available_at > as_of`` is ever returned,
whatever the caller asks for. There are no write tools and no execution tools; the registry is an allowlist and
each entry is declared read-only. Tiered isolation: the agent that READS untrusted documents gets no tools at
all; a separate critic re-verifies its claims through these tools.

The MCP server needs the official SDK (optional: ``uv add mcp``); the tool layer itself has no dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantfund.data.evidence import MemoryEvidenceStore


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    read_only: bool = True


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("prices", "Daily bars for one symbol known at as_of (raw OHLCV, adj_factor)."),
    ToolSpec("facts", "Point-in-time facts (fundamentals / insiders / 13F) for one entity known at as_of."),
    ToolSpec("evidence", "Resolve evidence IDs; returns only items available at as_of."),
)
ALLOWED = {t.name for t in TOOLS}
FORBIDDEN_WORDS = ("write", "submit", "order", "cancel", "delete", "update", "set", "trade", "execute", "approve")


def _ts(as_of) -> pd.Timestamp:
    if as_of is None:
        raise ValueError("as_of is required")
    t = pd.Timestamp(as_of)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class PITTools:
    def __init__(self, panel, evidence: MemoryEvidenceStore | None = None):
        self.panel, self.evidence = panel, evidence or MemoryEvidenceStore()

    def prices(self, symbol: str, as_of, lookback: int = 60) -> list[dict]:
        v = self.panel.as_of(_ts(as_of)).frame
        v = v[v["symbol"] == symbol].tail(lookback)
        cols = ["date", "open", "high", "low", "close", "volume", "adj_factor", "available_at"]
        return [{k: (str(x) if k in ("date", "available_at") else float(x)) for k, x in r.items()}
                for r in v[cols].to_dict("records")]

    def facts(self, entity: str, as_of, dataset: str = "fundamentals", field: str | None = None,
              limit: int = 200) -> list[dict]:
        t = _ts(as_of)
        facts = getattr(self.panel, "facts", None) or {}
        if dataset not in facts:
            return []
        obj = facts[dataset].as_of(t) if hasattr(facts[dataset], "as_of") else facts[dataset]
        df = obj.df if hasattr(obj, "df") else obj
        df = df[pd.to_datetime(df["available_at"], utc=True) <= t]  # enforced again here, whatever the input
        df = df[df["entity"] == entity]
        if field is not None and "field" in df.columns:
            df = df[df["field"] == field]
        return [{k: (str(x) if not isinstance(x, (int, float, bool)) else x) for k, x in r.items()}
                for r in df.tail(limit).to_dict("records")]

    def evidence_items(self, ids: list[str], as_of) -> list[dict]:
        t = _ts(as_of)
        got = self.evidence.get(list(ids))
        return [i.model_dump(mode="json") for i in got.values()
                if i.available_at is not None and pd.Timestamp(i.available_at) <= t]

    def call(self, name: str, **kwargs):
        if name not in ALLOWED:
            raise PermissionError(f"tool {name!r} is not on the allowlist")
        fn = {"prices": self.prices, "facts": self.facts, "evidence": self.evidence_items}[name]
        return fn(**kwargs)


def build_mcp_server(tools: PITTools, name: str = "quantfund-pit"):  # pragma: no cover - optional dependency
    """FastMCP server exposing only the allowlisted read-only tools. Each requires ``as_of``."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as e:
        raise ImportError("install the MCP SDK: uv add mcp") from e
    server = FastMCP(name)

    @server.tool(description=TOOLS[0].description)
    def prices(symbol: str, as_of: str, lookback: int = 60) -> list[dict]:
        return tools.call("prices", symbol=symbol, as_of=as_of, lookback=lookback)

    @server.tool(description=TOOLS[1].description)
    def facts(entity: str, as_of: str, dataset: str = "fundamentals", field: str | None = None) -> list[dict]:
        return tools.call("facts", entity=entity, as_of=as_of, dataset=dataset, field=field)

    @server.tool(description=TOOLS[2].description)
    def evidence(ids: list[str], as_of: str) -> list[dict]:
        return tools.call("evidence", ids=ids, as_of=as_of)

    return server
