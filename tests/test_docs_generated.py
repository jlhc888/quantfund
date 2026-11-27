"""Generated documentation (docs/02_architecture.md §2.6, ADR-16): the codebase reference, traceability matrix,
dependency graph and knowledge graph are derived from the code and must not drift from it."""

from __future__ import annotations

from pathlib import Path

from quantfund.devtools import docgen

ROOT = Path(__file__).resolve().parents[1]


def test_generated_docs_are_up_to_date():
    """Includes AC-18.4.3: the generated data_schema.md is current."""
    stale = docgen.stale(ROOT)
    assert not stale, f"regenerate with `uv run quantfund docs`: {stale}"


def test_generation_is_deterministic():
    assert docgen.generate(ROOT) == docgen.generate(ROOT)


def test_graph_integrity_and_coverage():
    g = docgen.build_graph(ROOT)
    ids = {n["id"] for n in g["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in g["edges"])
    mods = [n for n in g["nodes"] if n["kind"] == "module"]
    in_layer = {e["source"] for e in g["edges"] if e["rel"] == "in_layer"}
    assert {m["id"] for m in mods} <= in_layer  # every module belongs to a layer
    kinds = {n["kind"] for n in g["nodes"]}
    assert {"layer", "module", "spec", "ac", "test", "cli", "store", "doc"} <= kinds
    cli = {n["label"] for n in g["nodes"] if n["kind"] == "cli"}
    assert {"quantfund docs", "quantfund congress-fetch", "quantfund run-daily"} <= cli
    assert ("test:test_spec17_congress", "ac:AC-17.5.1", "verifies") in {(e["source"], e["target"], e["rel"])
                                                                        for e in g["edges"]}


def test_ac_ids_from_test_names():
    known = {"AC-09.4.2", "AC-10.1", "AC-14.2.1", "AC-14.2.3", "AC-15.1", "AC-15.2"}
    f = docgen.ac_ids_from_name
    assert f("test_ac_09_4_2_raw_archive", known) == {"AC-09.4.2"}
    assert f("test_ac_10_1_planted_factor", known) == {"AC-10.1"}
    assert f("test_ac_14_2_1_and_3_surface", known) == {"AC-14.2.1", "AC-14.2.3"}
    assert f("test_ac_15_1_and_15_2_clean", known) == {"AC-15.1", "AC-15.2"}
    assert f("test_planted_signal", known) == set()


def test_dependency_exceptions_are_documented():
    """Every import that breaks the layer rule must be named in docs/02_architecture.md §2.2."""
    _, violations = docgen.layer_dependencies(docgen.scan_modules(ROOT / "src" / "quantfund"))
    arch = (ROOT / "docs" / "02_architecture.md").read_text()
    for v in violations:
        src, dst = v.split("`")[1], v.split("`")[3]
        short = lambda m: m.removeprefix("quantfund.")  # noqa: E731
        pkg = short(src).split(".")[0]
        assert (short(src) in arch or f"{pkg}.*" in arch) and short(dst) in arch, v
