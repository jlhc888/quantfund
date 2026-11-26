"""Static look-ahead / leakage linter (SPEC-11 §11.3; alpha-skills QT rules, ML4T skills data-leakage).

Most look-ahead bugs are syntactic, so an AST scan catches them for the price of a CI step. It covers code the
FEAT-CAUSAL property test never sees (research scripts, notebooks).

Rules
  QL001 ERROR  .shift(-k) outside labels/          (future values pulled into the present)
  QL002 ERROR  rolling(..., center=True)            (centred windows include future bars)
  QL003 ERROR  bfill / fillna(method="bfill")       (back-fill copies future values backwards)
  QL004 WARN   fit / fit_transform / SelectKBest / mutual_info_* outside split-aware modules
  QL005 WARN   .merge(...) without on=/left_on=/left_index=   (implicit key = silent mis-join)
  QL006 ERROR  fwd|forward|target|label = ...pct_change... outside labels/
  QL007 WARN   x - x.mean() / x.std() with no axis    (full-sample normalisation)

Exemption (same line only):  ``# leaklint: allow QL00x <reason>``
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

SEVERITY = {"QL001": "ERROR", "QL002": "ERROR", "QL003": "ERROR", "QL004": "WARN", "QL005": "WARN",
            "QL006": "ERROR", "QL007": "WARN"}
LABEL_DIRS = ("labels",)
SPLIT_AWARE = ("models", "risk/covariance.py")  # fit() here is called on training windows by construction
TARGET_NAME = re.compile(r"(^|_)(fwd|forward|target|label)s?($|_)", re.I)
ALLOW = re.compile(r"#\s*leaklint:\s*allow\s+(QL\d{3})")


@dataclass(frozen=True)
class LintFinding:
    rule: str
    file: str
    line: int
    severity: str
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.rule} [{self.severity}] {self.message}"


def _is_negative(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return True
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value < 0


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str, in_labels: bool, split_aware: bool):
        self.path, self.in_labels, self.split_aware = path, in_labels, split_aware
        self.findings: list[LintFinding] = []

    def add(self, rule: str, node: ast.AST, msg: str) -> None:
        self.findings.append(LintFinding(rule, self.path, node.lineno, SEVERITY[rule], msg))

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node)
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        if name == "shift" and not self.in_labels:
            arg = node.args[0] if node.args else kw.get("periods")
            if arg is not None and _is_negative(arg):
                self.add("QL001", node, "negative shift pulls future values into the present")
        if name == "rolling" and isinstance(kw.get("center"), ast.Constant) and kw["center"].value is True:
            self.add("QL002", node, "centred rolling window uses future bars")
        if name in ("bfill", "backfill"):
            self.add("QL003", node, "back-fill copies future values backwards")
        if name == "fillna" and isinstance(kw.get("method"), ast.Constant) and kw["method"].value in ("bfill", "backfill"):
            self.add("QL003", node, "fillna(method='bfill') copies future values backwards")
        if not self.split_aware and (name in ("fit", "fit_transform", "SelectKBest") or name.startswith("mutual_info_")):
            self.add("QL004", node, f"{name}() outside a split-aware wrapper: is it fitted on training data only?")
        if name == "merge" and not ({"on", "left_on", "left_index"} & set(kw)):
            self.add("QL005", node, "merge without an explicit key")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self.in_labels:
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            uses_pct = any(isinstance(n, ast.Call) and _call_name(n) == "pct_change" for n in ast.walk(node.value))
            if uses_pct and any(TARGET_NAME.search(n) for n in names):
                self.add("QL006", node, "forward/target variable built from pct_change outside labels/")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, (ast.Sub, ast.Div)) and isinstance(node.right, ast.Call):
            c = node.right
            if (_call_name(c) in ("mean", "std") and not c.args and not c.keywords
                    and isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name)
                    and isinstance(node.left, ast.Name) and node.left.id == c.func.value.id):
                self.add("QL007", node, f"{node.left.id} normalised by its full-sample {_call_name(c)}()")
        self.generic_visit(node)


def _sources(path: Path) -> list[tuple[str, int]]:
    """(source, line_offset) chunks; notebooks contribute their code cells."""
    if path.suffix == ".ipynb":
        nb = json.loads(path.read_text())
        return [("".join(c.get("source", "")), 0) for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    return [(path.read_text(), 0)]


def lint_source(src: str, rel: str) -> list[LintFinding]:
    in_labels = any(f"/{d}/" in f"/{rel}" or rel.startswith(f"{d}/") for d in LABEL_DIRS)
    split_aware = any(s in rel for s in SPLIT_AWARE)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    v = _Visitor(rel, in_labels, split_aware)
    v.visit(tree)
    lines = src.splitlines()
    out = []
    for f in v.findings:
        line = lines[f.line - 1] if 0 < f.line <= len(lines) else ""
        m = ALLOW.search(line)
        if not (m and m.group(1) == f.rule):
            out.append(f)
    return out


def leaklint(paths: list[str | Path], root: str | Path | None = None) -> list[LintFinding]:
    findings: list[LintFinding] = []
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted([*p.rglob("*.py"), *p.rglob("*.ipynb")])
        for f in files:
            rel = str(f.relative_to(root)) if root else str(f)
            rel_pkg = rel.split("quantfund/", 1)[-1]
            for src, _ in _sources(f):
                for x in lint_source(src, rel_pkg):
                    findings.append(LintFinding(x.rule, rel, x.line, x.severity, x.message))
    return findings
