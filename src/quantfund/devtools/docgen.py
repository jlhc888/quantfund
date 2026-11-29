"""Generated documentation and knowledge graph (``quantfund docs``).

First principle: documentation that is written by hand drifts from the code; documentation that is DERIVED from
the code cannot. This module reads the source tree (AST, no imports executed), the specs and the tests, and writes:

  docs/reference/codebase.md        every module by layer: purpose, specs, public API, dependencies
  docs/reference/traceability.md    spec → acceptance criterion → tests, with untested ACs listed
  docs/reference/dependencies.md    layer-to-layer import graph (Mermaid) and dependency-rule violations
  docs/knowledge_graph.json         one graph tying layers, packages, modules, specs, ACs, tests, CLI commands,
                                    datasets/state files and docs together
  docs/knowledge_graph.html         an interactive, self-contained viewer of that graph

Output is deterministic (sorted, no timestamps), so a test can assert the committed files are up to date.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

LAYERS = {  # package -> (layer id, layer label, rank: lower layers must not import higher ones)
    "core": ("core", "Core (config, calendar, persistence)", 0),
    "data": ("data", "L1 Data (point-in-time)", 1),
    "features": ("features", "L2 Features & labels", 2),
    "labels": ("features", "L2 Features & labels", 2),
    "models": ("ml", "L3 ML models", 3),
    "signals": ("alpha", "L3 Alpha / signals", 3),
    "agents": ("agents", "L3 Agents (LLM signals)", 3),
    "portfolio": ("portfolio", "L4 Portfolio construction", 4),
    "risk": ("risk", "L5 Risk", 5),
    "costs": ("risk", "L5 Risk", 5),
    "execution": ("execution", "L6 Execution", 6),
    "live": ("live", "L7 Live operations", 7),
    "monitoring": ("live", "L7 Live operations", 7),
    "backtest": ("backtest", "Backtest (cross-cutting)", 8),
    "research": ("research", "Research integrity (cross-cutting)", 8),
    "options": ("options", "Options (cross-cutting)", 8),
    "dashboard": ("operator", "Operator surface", 9),
    "ops": ("operator", "Operator surface", 9),
    "devtools": ("tooling", "Developer tooling", 9),
    "": ("operator", "Operator surface", 9),  # quantfund/cli.py, __init__.py
}
COMPOSITION = ("composition", "Composition root (pipeline)", 8)  # quantfund.pipeline wires the layers together


def layer_of(m) -> tuple[str, str, int]:
    if m.name == "quantfund.pipeline":
        return COMPOSITION
    return LAYERS.get(m.package, LAYERS[""])
SPEC_RE = re.compile(r"SPEC-(\d{2})")
AC_RE = re.compile(r"AC-(\d{2})\.(\d+)(?:\.(\d+))?")
TEST_AC_RE = re.compile(r"^test_ac_((?:\d+_|and_)+)")
STORE_RE = re.compile(r"""\.(?:write|read|versions)\(\s*["']([a-z0-9_]+)["']|store_append_only\([^,]+,\s*["']([a-z0-9_]+)["']""")
FILE_RE = re.compile(r"""["']([A-Za-z0-9_]+\.(?:jsonl|json))["']""")
IGNORED_FILES = {"index.json", "raw.json", "plugin.json"}


@dataclass
class Module:
    name: str  # dotted
    path: str
    package: str
    doc: str
    loc: int
    specs: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    api: list[tuple[str, str, str]] = field(default_factory=list)  # (kind, name, first doc line)
    stores: list[str] = field(default_factory=list)


def _first_para(doc: str | None) -> str:
    if not doc:
        return ""
    return " ".join(doc.strip().split("\n\n")[0].split())


def _first_line(doc: str | None) -> str:
    return _first_para(doc).split(". ")[0].rstrip(".") if doc else ""


def _resolve_import(mod: str, node: ast.ImportFrom, is_pkg: bool) -> str | None:
    if node.level == 0:
        return node.module
    base = mod.split(".")
    if not is_pkg:
        base = base[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def scan_modules(src: Path) -> dict[str, Module]:
    out: dict[str, Module] = {}
    for p in sorted(src.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(src.parent)
        parts = list(rel.with_suffix("").parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        name = ".".join(parts)
        text = p.read_text()
        tree = ast.parse(text)
        pkg = parts[1] if len(parts) > 2 or (len(parts) == 2 and is_pkg) else ""
        m = Module(name=name, path=str(rel), package=pkg, doc=_first_para(ast.get_docstring(tree)),
                   loc=len(text.splitlines()))
        m.specs = sorted({f"SPEC-{x}" for x in SPEC_RE.findall(text)})
        imps = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = _resolve_import(name, node, is_pkg)
                if target and target.startswith("quantfund"):
                    imps.add(target)
                    for a in node.names:  # `from quantfund.data import panel` imports a submodule
                        imps.add(f"{target}.{a.name}")
            elif isinstance(node, ast.Import):
                imps |= {a.name for a in node.names if a.name.startswith("quantfund")}
        m.imports = sorted(imps)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                m.api.append(("class", node.name, _first_line(ast.get_docstring(node))))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                m.api.append(("def", node.name, _first_line(ast.get_docstring(node))))
        stores = {a or b for a, b in STORE_RE.findall(text)} | {f for f in FILE_RE.findall(text)
                                                                if f not in IGNORED_FILES}
        m.stores = sorted(stores)
        out[name] = m
    for m in out.values():  # keep only imports that are real modules (a `from x import func` adds x.func)
        m.imports = sorted({i for i in m.imports if i in out and i != m.name})
    return out


def scan_specs(spec_dir: Path, root: Path | None = None) -> dict[str, dict]:
    specs = {}
    root = root or spec_dir.parent.parent
    for p in sorted(spec_dir.glob("SPEC-*.md")):
        text = p.read_text()
        sid = p.stem[:7]
        title = text.splitlines()[0].lstrip("# ").split("—", 1)[-1].strip() if text else sid
        status = next((ln.split("**Status:**", 1)[1].strip() for ln in text.splitlines() if "**Status:**" in ln), "")
        acs = sorted({_ac(a, b, c) for a, b, c in AC_RE.findall(text) if a == sid[5:]},
                     key=lambda s: tuple(int(x) for x in s[3:].split(".")))
        specs[sid] = {"title": title, "path": str(p.relative_to(root)), "status": status, "acs": acs}
    return specs


def _ac(a, b, c="") -> str:
    return f"AC-{a}.{b}.{c}" if c else f"AC-{a}.{b}"


def ac_ids_from_name(name: str, known: set[str]) -> set[str]:
    """``test_ac_09_4_2_x`` -> AC-09.4.2; ``test_ac_10_1_x`` -> AC-10.1; ``test_ac_14_2_1_and_3`` -> 14.2.1 and
    14.2.3; ``test_ac_15_1_and_15_2`` -> 15.1 and 15.2. Ambiguous depth is resolved against the specs' ACs."""
    m = TEST_AC_RE.match(name)
    if not m:
        return set()
    groups, cur = [], []
    for tok in m.group(1).strip("_").split("_"):
        if tok == "and":
            groups.append(cur)
            cur = []
        elif tok:
            cur.append(tok)
    groups.append(cur)
    out, prev = set(), None
    for g in groups:
        if not g:
            continue
        comps = g if prev is None or len(g) >= 2 else prev[:-1] + g
        if len(comps) >= 3 and _ac(*comps[:3]) in known:
            out.add(_ac(*comps[:3]))
            prev = comps[:3]
        elif len(comps) >= 2:
            pick = _ac(*comps[:2]) if _ac(*comps[:2]) in known or len(comps) == 2 else _ac(*comps[:3])
            out.add(pick)
            prev = comps[:2] if pick.count(".") == 1 else comps[:3]
    return out


def scan_tests(test_dir: Path, modules: dict[str, Module], known: set[str] | frozenset = frozenset()) -> dict[str, dict]:
    tests = {}
    root = test_dir.parent
    for p in sorted(test_dir.glob("test_*.py")):
        text = p.read_text()
        tree = ast.parse(text)
        acs: dict[str, set[str]] = {}
        funcs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                funcs.append(node.name)
                body = ast.get_source_segment(text, node) or ""
                ids = ac_ids_from_name(node.name, set(known))
                ids |= {_ac(a, b, c) for a, b, c in AC_RE.findall(body)}
                for i in ids:
                    acs.setdefault(i, set()).add(node.name)
        imps = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quantfund"):
                imps.add(node.module)
                imps |= {f"{node.module}.{a.name}" for a in node.names}
        tests[p.stem] = {"path": str(p.relative_to(root)), "functions": sorted(funcs), "acs": {k: sorted(v) for k, v in sorted(acs.items())},
                         "modules": sorted(i for i in imps if i in modules)}
    return tests


def scan_cli(cli_path: Path, modules: dict[str, Module]) -> dict[str, dict]:
    text = cli_path.read_text()
    tree = ast.parse(text)
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        cmd = None
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "command":
                cmd = d.args[0].value if d.args and isinstance(d.args[0], ast.Constant) else node.name
        if cmd is None:
            continue
        imps = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.ImportFrom) and sub.module and sub.module.startswith("quantfund"):
                imps.add(sub.module)
                imps |= {f"{sub.module}.{a.name}" for a in sub.names}
        out[cmd] = {"function": node.name, "doc": _first_line(ast.get_docstring(node)),
                    "modules": sorted(i for i in imps if i in modules)}
    return dict(sorted(out.items()))


def scan_docs(doc_root: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(list(doc_root.glob("*.md")) + [doc_root.parent / "README.md"]):
        if not p.exists():
            continue
        text = p.read_text()
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), p.stem)
        out[str(p.relative_to(doc_root.parent))] = {"title": title,
                                                    "specs": sorted({f"SPEC-{x}" for x in SPEC_RE.findall(text)})}
    return out


# ------------------------------------------------------------------ graph
def build_graph(root: Path) -> dict:
    root = Path(root).resolve()
    src, specs_dir, tests_dir = root / "src" / "quantfund", root / "docs" / "specs", root / "tests"
    mods = scan_modules(src)
    specs = scan_specs(specs_dir)
    tests = scan_tests(tests_dir, mods, {a for s in specs.values() for a in s["acs"]})
    cli = scan_cli(src / "cli.py", mods)
    docs = scan_docs(root / "docs")
    nodes, edges = {}, []

    def node(nid, kind, label, **attrs):
        nodes.setdefault(nid, {"id": nid, "kind": kind, "label": label} | attrs)

    def edge(a, b, rel):
        if a in nodes and b in nodes and a != b:
            edges.append({"source": a, "target": b, "rel": rel})

    for lid, label, rank in sorted({v for v in LAYERS.values()} | {COMPOSITION}, key=lambda v: (v[2], v[0])):
        node(f"layer:{lid}", "layer", label, rank=rank)
    for m in mods.values():
        lid = layer_of(m)[0]
        node(f"module:{m.name}", "module", m.name, path=m.path, doc=m.doc, loc=m.loc, layer=lid,
             api=[f"{k} {n}" for k, n, _ in m.api])
    for sid, s in specs.items():
        node(f"spec:{sid}", "spec", f"{sid} {s['title']}", path=s["path"], status=s["status"])
        for ac in s["acs"]:
            node(f"ac:{ac}", "ac", ac, spec=sid)
    for t, info in tests.items():
        node(f"test:{t}", "test", t, path=info["path"], n_tests=len(info["functions"]))
    for c, info in cli.items():
        node(f"cli:{c}", "cli", f"quantfund {c}", doc=info["doc"])
    for d, info in docs.items():
        node(f"doc:{d}", "doc", info["title"], path=d)
    stores = sorted({s for m in mods.values() for s in m.stores})
    from quantfund.data import schema as S

    for s in stores:
        sc = S.BY_NAME.get(s)
        node(f"store:{s}", "store", s, doc=sc.description if sc else "", kind_detail=sc.kind if sc else "",
             path=sc.location if sc else "")
    for sc in S.SCHEMAS:  # datasets declared in the schema but written under a dynamic name still appear
        node(f"store:{sc.name}", "store", sc.name, doc=sc.description, kind_detail=sc.kind, path=sc.location)

    for m in mods.values():
        lid = layer_of(m)[0]
        edge(f"module:{m.name}", f"layer:{lid}", "in_layer")
        for i in m.imports:
            edge(f"module:{m.name}", f"module:{i}", "imports")
        for s in m.specs:
            edge(f"module:{m.name}", f"spec:{s}", "implements")
        for s in m.stores:
            edge(f"module:{m.name}", f"store:{s}", "persists")
    for sid, s in specs.items():
        for ac in s["acs"]:
            edge(f"ac:{ac}", f"spec:{sid}", "part_of")
    for t, info in tests.items():
        for ac in info["acs"]:
            edge(f"test:{t}", f"ac:{ac}", "verifies")
        for i in info["modules"]:
            edge(f"test:{t}", f"module:{i}", "tests")
    for c, info in cli.items():
        for i in info["modules"]:
            edge(f"cli:{c}", f"module:{i}", "uses")
    for d, info in docs.items():
        for s in info["specs"]:
            edge(f"doc:{d}", f"spec:{s}", "describes")
    edges = sorted({(e["source"], e["target"], e["rel"]) for e in edges})
    return {"nodes": sorted(nodes.values(), key=lambda n: n["id"]),
            "edges": [{"source": a, "target": b, "rel": r} for a, b, r in edges],
            "_scan": {"modules": mods, "specs": specs, "tests": tests, "cli": cli, "docs": docs}}


# ------------------------------------------------------------------ renderers
def layer_dependencies(mods: dict[str, Module]) -> tuple[dict[tuple[str, str], int], list[str]]:
    counts: dict[tuple[str, str], int] = {}
    violations = []
    for m in mods.values():
        la, _, ra = layer_of(m)
        for i in m.imports:
            lb, _, rb = layer_of(mods[i])
            if la == lb:
                continue
            counts[(la, lb)] = counts.get((la, lb), 0) + 1
            # dependency rule: the numbered layers L1..L7 may import only lower layers (and core)
            if 1 <= ra <= 7 and 1 <= rb <= 7 and rb > ra:
                violations.append(f"`{m.name}` ({la}) imports `{i}` ({lb})")
            if ra == 0:  # core imports nothing above it
                violations.append(f"`{m.name}` ({la}) imports `{i}` ({lb})")
            if ra < 8 and rb >= 8 and lb in ("research", "dashboard", "operator"):
                violations.append(f"`{m.name}` ({la}) imports `{i}` ({lb})")
    return dict(sorted(counts.items())), sorted(violations)


def render_codebase(g: dict) -> str:
    sc = g["_scan"]
    mods: dict[str, Module] = sc["modules"]
    used_by: dict[str, list[str]] = {}
    for m in mods.values():
        for i in m.imports:
            used_by.setdefault(i, []).append(m.name)
    tested_by: dict[str, list[str]] = {}
    for t, info in sc["tests"].items():
        for i in info["modules"]:
            tested_by.setdefault(i, []).append(t)
    lines = ["# Codebase reference (generated)", "",
             "> Generated by `uv run quantfund docs` from the source tree. Do not edit by hand: change the docstrings "
             "and regenerate. A test fails if this file is stale.", "",
             f"{len(mods)} modules · {sum(m.loc for m in mods.values()):,} lines · "
             f"{sum(len(t['functions']) for t in sc['tests'].values())} test functions in {len(sc['tests'])} files · "
             f"{len(sc['cli'])} CLI commands.", "", "## Layers", ""]
    by_layer: dict[str, list[Module]] = {}
    for m in mods.values():
        by_layer.setdefault(layer_of(m)[0], []).append(m)
    order = sorted({v for v in LAYERS.values()} | {COMPOSITION}, key=lambda v: (v[2], v[0]))
    for lid, label, _ in order:
        ms = by_layer.get(lid, [])
        lines.append(f"- [{label}](#{_anchor(label)}): {len(ms)} modules, {sum(m.loc for m in ms):,} lines")
    for lid, label, _ in order:
        ms = sorted(by_layer.get(lid, []), key=lambda m: m.name)
        if not ms:
            continue
        lines += ["", f"## {label}", ""]
        for m in ms:
            lines += [f"### `{m.name}`", "", f"`{m.path}` · {m.loc} lines"
                      + (f" · specs: {', '.join(m.specs)}" if m.specs else ""), ""]
            if m.doc:
                lines += [m.doc, ""]
            if m.api:
                lines += ["| API | summary |", "|---|---|"]
                lines += [f"| `{k} {n}` | {d.replace('|', '/')} |" for k, n, d in m.api]
                lines.append("")
            deps = [i for i in m.imports]
            if deps:
                lines.append("Imports: " + ", ".join(f"`{d}`" for d in deps))
            if m.name in used_by:
                lines.append("Used by: " + ", ".join(f"`{d}`" for d in sorted(used_by[m.name])))
            if m.stores:
                lines.append("Persists / reads: " + ", ".join(f"`{s}`" for s in m.stores))
            if m.name in tested_by:
                lines.append("Tested in: " + ", ".join(f"`{t}`" for t in sorted(tested_by[m.name])))
            lines.append("")
    lines += ["## CLI commands", "", "| command | what it does | modules |", "|---|---|---|"]
    for c, info in sc["cli"].items():
        lines.append(f"| `quantfund {c}` | {info['doc'].replace('|', '/')} | "
                     + ", ".join(f"`{x}`" for x in info["modules"]) + " |")
    return "\n".join(lines).rstrip() + "\n"


def _anchor(s: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", s.lower()).replace(" ", "-")


def render_traceability(g: dict) -> str:
    sc = g["_scan"]
    verified: dict[str, list[str]] = {}
    for t, info in sc["tests"].items():
        for ac, fns in info["acs"].items():
            verified.setdefault(ac, []).extend(f"{t}::{f}" for f in fns)
    lines = ["# Traceability: spec → acceptance criterion → test (generated)", "",
             "> Generated by `uv run quantfund docs`. An AC counts as verified when a test function is named after it "
             "(`test_ac_09_4_2_…`) or cites it (`AC-09.4.2`) in its body.", ""]
    total = sum(len(s["acs"]) for s in sc["specs"].values())
    done = sum(1 for s in sc["specs"].values() for a in s["acs"] if a in verified)
    lines += [f"**{done} of {total} acceptance criteria are verified by a named test.**", "",
              "| spec | title | ACs | verified | status |", "|---|---|---|---|---|"]
    for sid, s in sc["specs"].items():
        n = len(s["acs"])
        v = sum(1 for a in s["acs"] if a in verified)
        st = re.sub(r"[`*>]", "", s["status"]).strip()
        status = (st[:90].rsplit(" ", 1)[0] + "…" if len(st) > 90 else st) if st else "v1, implemented"
        lines.append(f"| [{sid}](../specs/{Path(s['path']).name}) | {s['title']} | {n} | {v} | {status} |")
    for sid, s in sc["specs"].items():
        if not s["acs"]:
            continue
        lines += ["", f"## {sid} — {s['title']}", "", "| AC | tests |", "|---|---|"]
        for ac in s["acs"]:
            ts = verified.get(ac)
            lines.append(f"| {ac} | " + ("<br>".join(f"`{x}`" for x in sorted(ts)) if ts else "**not verified by a "
                                                                                              "named test**") + " |")
    return "\n".join(lines).rstrip() + "\n"


def render_dependencies(g: dict) -> str:
    mods = g["_scan"]["modules"]
    counts, violations = layer_dependencies(mods)
    labels = {v[0]: v[1] for v in LAYERS.values()} | {COMPOSITION[0]: COMPOSITION[1]}
    lines = ["# Layer dependencies (generated)", "",
             "> Generated by `uv run quantfund docs` from the import statements. An arrow A → B means modules in A "
             "import modules in B (number = import statements).", "", "```mermaid", "flowchart TB"]
    used = sorted({a for a, _ in counts} | {b for _, b in counts})
    for lid in used:
        lines.append(f'    {lid}["{labels[lid]}"]')
    for (a, b), n in counts.items():
        lines.append(f"    {a} -->|{n}| {b}")
    lines += ["```", "", "## Dependency rule",
              "", "The numbered layers L1–L7 may import only lower layers and `core`; nothing below the cross-cutting "
              "layers imports research, the dashboard or the CLI (docs/02_architecture.md §2.2).", ""]
    lines += ["No violations." if not violations else
              f"{len(violations)} import(s) break the rule as written. Each is listed so it is a decision, not an "
              "accident; see docs/02_architecture.md §2.2 for the accepted exceptions:"]
    lines += [f"- {v}" for v in violations]
    return "\n".join(lines).rstrip() + "\n"


ER_LINKS = [  # (parent, child, label): how store datasets join, always through the point-in-time security master
    ("secmaster", "prices", "symbol = ticker id, valid on date"),
    ("secmaster", "fundamentals", "entity"), ("secmaster", "form4", "entity"), ("secmaster", "reference", "entity"),
    ("secmaster", "holdings13f", "cusip id, valid on period_end"), ("secmaster", "congress", "exch_ticker, valid on tx_date"),
    ("secmaster", "beneficial_ownership", "entity"), ("secmaster", "short_interest", "entity"),
    ("secmaster", "fails_to_deliver", "entity"), ("securities", "secmaster", "builds"),
    ("cusip_map", "secmaster", "cusip/figi rows"), ("profiles", "secmaster", "cross-check"),
]


def render_data_schema() -> str:
    from quantfund.data import schema as S

    store = [s for s in S.SCHEMAS if s.kind == "store"]
    lines = ["# Data schema (generated)", "",
             "> Generated by `uv run quantfund docs` from `src/quantfund/data/schema.py` (SPEC-18 §18.4). Validate "
             "stored data with `uv run quantfund schema --validate`; show one dataset with "
             "`uv run quantfund schema --name <dataset>`.", "",
             "Our database has three parts:",
             "- **Store** (`data_store/`): versioned Parquet, one `v=<n>` directory per write, never overwritten, "
             "with the raw vendor bytes archived beside it. Query it with SQL through DuckDB: "
             "`ParquetStore('data_store').query('select * from prices limit 5')`.",
             "- **State** (`state/<strategy>/`, `state/dashboard/`): atomic JSON snapshots and hash-chained journals.",
             "- **Research** (`research/`): the trial ledger (plus per-trial returns) and the lifecycle journal.", "",
             "Every store dataset has an **event time** (what the row is about) and a **knowledge time** "
             "(`available_at`, UTC: when it could first be known). Joins between datasets always go through the "
             "point-in-time security master.", "", "## How the store datasets join", "", "```mermaid", "erDiagram"]
    for sc in store:
        cols = [c for c in sc.key] + [c for c in (sc.event_time, sc.knowledge_time) if c and c not in sc.key]
        lines.append(f"    {sc.name.upper()} {{")
        for c in cols:
            col = sc.columns.get(c)
            if col is not None:
                tag = " PK" if c in sc.key else ""
                lines.append(f"        {col.dtype} {c}{tag}")
        lines.append("    }")
    for a, b, label in ER_LINKS:
        lines.append(f'    {a.upper()} ||--o{{ {b.upper()} : "{label}"')
    lines += ["```", "", "## Summary", "", "| dataset | kind | rows are | key | event time | knowledge time | spec |",
              "|---|---|---|---|---|---|---|"]
    for sc in S.SCHEMAS:
        lines.append(f"| [`{sc.name}`](#{_anchor(sc.name)}) | {sc.kind} | {sc.description.split('.')[0]} | "
                     f"{', '.join(f'`{k}`' for k in sc.key) or '—'} | {sc.event_time or '—'} | "
                     f"{sc.knowledge_time or '—'} | {sc.spec} |")
    for kind, title in (("store", "Store datasets"), ("state", "State files"), ("research", "Research records"),
                        ("report", "Reports")):
        lines += ["", f"## {title}"]
        for sc in [s for s in S.SCHEMAS if s.kind == kind]:
            lines += ["", f"### {sc.name}", "", sc.description, "", f"- **Location:** `{sc.location}`"]
            if sc.contract:
                lines.append(f"- **Contract:** {sc.contract}")
            if sc.key:
                lines.append(f"- **Key:** {', '.join(f'`{k}`' for k in sc.key)}")
            if sc.event_time or sc.knowledge_time:
                lines.append(f"- **Event time:** `{sc.event_time or '—'}` · **knowledge time:** "
                             f"`{sc.knowledge_time or '—'}`")
            if sc.producers:
                lines.append("- **Written by:** " + ", ".join(sc.producers))
            if sc.consumers:
                lines.append("- **Read by:** " + ", ".join(sc.consumers))
            if sc.spec:
                lines.append(f"- **Spec:** {sc.spec}")
            if sc.columns:
                lines += ["", "| column | type | required | description |", "|---|---|---|---|"]
                lines += [f"| `{k}` | {c.dtype} | {'yes' if c.required else 'no'} | {c.doc.replace('|', '/')} |"
                          for k, c in sc.columns.items()]
    lines += ["", "## Types", "", "| type | meaning |", "|---|---|"] + [f"| {k} | {v} |" for k, v in S.DTYPES.items()]
    return "\n".join(lines).rstrip() + "\n"


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>quantfund knowledge graph</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
:root{--bg:#fafafa;--fg:#111827;--muted:#6b7280;--card:#fff;--line:#e5e7eb;--accent:#7c3aed}
@media (prefers-color-scheme:dark){:root{--bg:#0b0d12;--fg:#e5e7eb;--muted:#9ca3af;--card:#141821;--line:#262b36}}
*{box-sizing:border-box}body{margin:0;font:14px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;gap:12px;flex-wrap:wrap;align-items:center}
header b{font-size:16px}input,select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 8px}
label{color:var(--muted);font-size:12px;display:inline-flex;gap:4px;align-items:center;margin-right:8px}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;grid-template-rows:minmax(0,1fr);height:calc(100vh - 58px)}
#g{height:100%;min-height:0;overflow:hidden}
aside{border-left:1px solid var(--line);padding:12px 14px;overflow:auto;min-height:0;background:var(--card)}
aside h3{margin:0 0 6px}aside .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}
aside ul{padding-left:16px;margin:6px 0}aside li{margin:2px 0;cursor:pointer}aside li:hover{color:var(--accent)}
.legend span{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}
@media (max-width:800px){main{grid-template-columns:1fr;grid-template-rows:60vh auto;height:auto}aside{border-left:none;border-top:1px solid var(--line)}}
</style></head><body>
<header><b>quantfund knowledge graph</b>
<input id="q" placeholder="search a module, spec, AC, test, command…" size="34">
<span id="kinds"></span>
<label><input type="checkbox" id="acs"> show ACs</label>
<span class="legend" id="legend"></span></header>
<main><div id="g"></div><aside id="side"><p class="k">How to use</p><p>Click a node to see what it connects to.
Layers group modules; specs link to their acceptance criteria and the tests that verify them; CLI commands link to
the modules they call; stores are datasets and state files.</p><p id="stats"></p></aside></main>
<script>
const G = __DATA__;
const COLORS = {layer:"#7c3aed",module:"#2563eb",spec:"#d97706",ac:"#f59e0b",test:"#16a34a",cli:"#db2777",store:"#0891b2",doc:"#6b7280"};
const SHAPES = {layer:"box",spec:"diamond",ac:"dot",test:"triangle",cli:"star",store:"database",doc:"square",module:"dot"};
const show = new Set(["layer","module","spec","test","cli","store","doc"]);
const byId = Object.fromEntries(G.nodes.map(n=>[n.id,n]));
document.getElementById("legend").innerHTML = Object.entries(COLORS).map(([k,c])=>`<span style="background:${c}"></span>${k} `).join("");
document.getElementById("kinds").innerHTML = ["module","spec","test","cli","store","doc"].map(k=>`<label><input type="checkbox" data-k="${k}" checked>${k}</label>`).join(" ");
document.getElementById("stats").textContent = G.nodes.length+" nodes · "+G.edges.length+" edges";
const nodes = new vis.DataSet(), edges = new vis.DataSet();
function visible(n){return show.has(n.kind)}
function rebuild(){
  nodes.clear(); edges.clear();
  nodes.add(G.nodes.filter(visible).map(n=>({id:n.id,label:n.kind==="module"?n.label.replace("quantfund.",""):n.label,
    color:COLORS[n.kind],shape:SHAPES[n.kind],size:n.kind==="layer"?24:n.kind==="module"?6+Math.sqrt(n.loc||1)/3:8,
    font:{color:getComputedStyle(document.body).color,size:n.kind==="layer"?16:11},title:n.doc||n.status||n.path||""})));
  edges.add(G.edges.filter(e=>visible(byId[e.source])&&visible(byId[e.target])).map((e,i)=>({id:i,from:e.source,to:e.target,
    arrows:"to",color:{opacity:.25},title:e.rel,dashes:e.rel==="in_layer"})));
}
rebuild();
const net = new vis.Network(document.getElementById("g"),{nodes,edges},{physics:{solver:"forceAtlas2Based",
  forceAtlas2Based:{gravitationalConstant:-60,springLength:90},stabilization:{iterations:250}},interaction:{hover:true}});
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function side(id){
  const n = byId[id]; if(!n) return;
  const out = G.edges.filter(e=>e.source===id), inc = G.edges.filter(e=>e.target===id);
  const grp = (arr,key)=>{const m={};arr.forEach(e=>{(m[e.rel]=m[e.rel]||[]).push(e[key])});return m};
  const list = (m)=>Object.entries(m).map(([r,ids])=>`<p class="k">${esc(r)} (${ids.length})</p><ul>`+ids.slice(0,60).map(x=>`<li data-id="${esc(x)}">${esc(byId[x]?byId[x].label:x)}</li>`).join("")+"</ul>").join("");
  document.getElementById("side").innerHTML = `<p class="k">${esc(n.kind)}</p><h3>${esc(n.label)}</h3>`+
    (n.path?`<p><code>${esc(n.path)}</code></p>`:"")+(n.doc?`<p>${esc(n.doc)}</p>`:"")+(n.status?`<p>${esc(n.status)}</p>`:"")+
    (n.api&&n.api.length?`<p class="k">API</p><ul>`+n.api.map(a=>`<li>${esc(a)}</li>`).join("")+"</ul>":"")+
    `<p class="k" style="margin-top:12px">outgoing</p>`+list(grp(out,"target"))+`<p class="k" style="margin-top:12px">incoming</p>`+list(grp(inc,"source"));
  document.querySelectorAll("aside li[data-id]").forEach(li=>li.onclick=()=>{const t=li.dataset.id;if(nodes.get(t)){net.selectNodes([t]);net.focus(t,{scale:1.1})}side(t)});
}
net.on("click",p=>{if(p.nodes.length) side(p.nodes[0])});
document.querySelectorAll("[data-k]").forEach(cb=>cb.onchange=()=>{cb.checked?show.add(cb.dataset.k):show.delete(cb.dataset.k);rebuild()});
document.getElementById("acs").onchange=e=>{e.target.checked?show.add("ac"):show.delete("ac");rebuild()};
document.getElementById("q").oninput=e=>{const q=e.target.value.toLowerCase();if(q.length<2)return;
  const hit=G.nodes.find(n=>visible(n)&&(n.label.toLowerCase().includes(q)||n.id.toLowerCase().includes(q)));
  if(hit){net.selectNodes([hit.id]);net.focus(hit.id,{scale:1.2,animation:true});side(hit.id)}};
</script></body></html>
"""


def render_html(g: dict) -> str:
    data = {"nodes": g["nodes"], "edges": g["edges"]}
    return HTML.replace("__DATA__", json.dumps(data, sort_keys=True).replace("</", "<\\/"))


def generate(root: str | Path = ".") -> dict[str, str]:
    """Path -> content for every generated file (nothing written). Output is identical for any spelling of root."""
    root = Path(root).resolve()
    g = build_graph(root)
    graph_json = json.dumps({"nodes": g["nodes"], "edges": g["edges"]}, indent=1, sort_keys=True) + "\n"
    return {"docs/reference/codebase.md": render_codebase(g),
            "docs/reference/traceability.md": render_traceability(g),
            "docs/reference/dependencies.md": render_dependencies(g),
            "docs/reference/data_schema.md": render_data_schema(),
            "docs/knowledge_graph.json": graph_json,
            "docs/knowledge_graph.html": render_html(g)}


def write(root: str | Path = ".") -> list[str]:
    root = Path(root)
    changed = []
    for rel, content in generate(root).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists() or p.read_text() != content:
            p.write_text(content)
            changed.append(rel)
    return changed


def stale(root: str | Path = ".") -> list[str]:
    root = Path(root)
    return [rel for rel, content in generate(root).items()
            if not (root / rel).exists() or (root / rel).read_text() != content]
