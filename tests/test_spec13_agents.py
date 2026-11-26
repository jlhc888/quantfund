"""SPEC-13 agent layer: evidence timing, prompt cache, abstain, PIT memory, contamination enforcement,
downgrade-only flags, grounding, mandate, cost accounting, read-only PIT tools, layering."""

from __future__ import annotations

import ast
import re
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantfund.agents import AgentSpec, Budget, MockLLM, PromptCache, UsageStats, run_agent
from quantfund.agents.gate import abstention_warnings, blend, gate_v2
from quantfund.agents.grounding import check_claims, undeclared_numbers
from quantfund.agents.mandate import AgentMandate, evaluate_mandate
from quantfund.agents.memory import PredictionLedger
from quantfund.agents.schema import Abstain, AgentSignal, Claim
from quantfund.agents.snapshot import FundamentalSnapshot
from quantfund.agents.strategy import make_agent_strategy
from quantfund.agents.tools import FORBIDDEN_WORDS, TOOLS, PITTools
from quantfund.core.config import DataConfig, FundConfig
from quantfund.core.model_registry import ContaminationError, assert_uncontaminated, contamination
from quantfund.data.evidence import EvidenceItem, MemoryEvidenceStore, evidence_rejection
from quantfund.labels import forward_open_returns
from quantfund.live.governance import promotion_report
from quantfund.execution.broker import Mode
from quantfund.pipeline import load_panel
from quantfund.portfolio.overlays import RiskFlag, apply_risk_flags
from quantfund.research.ic import ic_triage
from quantfund.research.ledger import Ledger, Trial
from quantfund.research.lifecycle import CandidateSet, Lifecycle, LifecycleError, Prereg

SRC = Path(__file__).resolve().parents[1] / "src" / "quantfund"
CUT = {"mock-model": date(2018, 6, 30), "claude-opus-5-5": date(2026, 6, 30)}
DT = datetime(2024, 3, 5, 21, 15, tzinfo=UTC)


def _ev(av):
    return EvidenceItem.make("sec", "doc-1", uri="doc-1", kind="filing", published_at=av, available_at=av)


# ------------------------------------------------------------------ 13.1 evidence
def test_ac_13_1_1_evidence_one_microsecond_late_is_rejected():
    store = MemoryEvidenceStore([_ev(DT + timedelta(microseconds=1))])
    assert evidence_rejection([store._items and next(iter(store._items))], store, DT) == "EVIDENCE_AFTER_DECISION"
    ok = MemoryEvidenceStore([_ev(DT)])
    assert evidence_rejection([next(iter(ok._items))], ok, DT) is None
    assert evidence_rejection(["nope"], ok, DT) == "UNRESOLVED_EVIDENCE"


def test_ac_13_1_2_undated_evidence_backtest_vs_live():
    it = EvidenceItem.make("news", "story", uri="u")
    store = MemoryEvidenceStore([it])
    assert evidence_rejection([it.evidence_id], store, DT, "backtest") == "UNDATED_EVIDENCE_IN_BACKTEST"
    assert evidence_rejection([it.evidence_id], store, DT, "live") is None


def test_ac_13_1_3_timezone_offsets_compare_correctly():
    tokyo = timezone(timedelta(hours=9))
    same_instant = DT.astimezone(tokyo)  # 06:15 next day in Tokyo == 21:15 UTC
    store = MemoryEvidenceStore([_ev(same_instant)])
    assert evidence_rejection([next(iter(store._items))], store, DT) is None
    later = MemoryEvidenceStore([_ev((DT + timedelta(seconds=1)).astimezone(tokyo))])
    assert evidence_rejection([next(iter(later._items))], later, DT) == "EVIDENCE_AFTER_DECISION"
    with pytest.raises(ValueError):
        EvidenceItem.make("x", "y", published_at=datetime(2024, 1, 1))  # naive timestamps are refused


# ------------------------------------------------------------------ 13.2 snapshot -> prompt -> cache
SPEC = AgentSpec(agent_id="gp", model_id="mock-model", prompt_version="p1",
                 system_prompt="You rate stocks on profitability. Answer in JSON.", min_conviction=50)


def _snap(day, gp=0.4, sym="S001", ev=("e1",)):
    return FundamentalSnapshot(symbol=sym, as_of=pd.Timestamp(day), metrics={"gross_profitability": gp},
                               evidence=list(ev))


def _responder(system, user):
    gp = float(re.search(r"gross_profitability: ([-\d.e]+|n/a)", user).group(1).replace("n/a", "nan"))
    ids = [x.strip() for x in user.split("(ids): ")[1].splitlines()[0].split(",")]
    if not np.isfinite(gp):
        return {"direction": "FLAT", "conviction": 0, "horizon_days": 21, "thesis": "no data", "claims": [],
                "evidence": ids}
    d = "LONG" if gp > 0.33 else ("SHORT" if gp < 0.27 else "FLAT")
    return {"direction": d, "conviction": 80, "horizon_days": 21, "thesis": f"gross profitability {gp:.4g}",
            "claims": [{"metric": "gross_profitability", "value": gp}], "evidence": ids}


def test_ac_13_2_1_identical_snapshot_is_one_call():
    llm, cache = MockLLM(_responder), PromptCache()
    a = run_agent(SPEC, _snap("2024-01-31"), llm, cache)
    b = run_agent(SPEC, _snap("2024-02-29"), llm, cache)
    assert llm.calls == 1 and a.direction == b.direction == "LONG"
    assert _snap("2024-01-31").content_hash() == _snap("2024-02-29").content_hash()
    assert not re.search(r"\d{4}-\d{2}-\d{2}", _snap("2024-01-31").render())  # date-free prompt


def test_ac_13_2_2_system_prompt_change_is_a_new_key():
    llm, cache = MockLLM(_responder), PromptCache()
    run_agent(SPEC, _snap("2024-01-31"), llm, cache)
    run_agent(SPEC.model_copy(update={"system_prompt": SPEC.system_prompt + " Be terse."}), _snap("2024-01-31"),
              llm, cache)
    assert llm.calls == 2 and len(cache) == 2


def test_ac_13_2_3_parse_failure_stores_raw_and_abstains(tmp_path):
    llm = MockLLM(lambda s, u: "I think it's a buy!")
    cache = PromptCache(tmp_path / "cache.jsonl")
    out = run_agent(SPEC, _snap("2024-01-31"), llm, cache)
    assert isinstance(out, Abstain) and out.reason == "PARSE_ERROR" and llm.calls == 2  # exactly one retry
    rec = next(iter(cache._mem.values()))
    assert "I think it's a buy!" in rec.response and rec.parse_error and rec.attempts == 2
    again = PromptCache(tmp_path / "cache.jsonl")  # the audit record survives a restart; replay makes no call
    assert isinstance(run_agent(SPEC, _snap("2024-01-31"), llm, again), Abstain) and llm.calls == 2


def test_llm_error_and_budget_abstain():
    def boom(s, u):
        raise TimeoutError("socket timeout")

    stats = UsageStats()
    assert run_agent(SPEC, _snap("2024-01-31"), MockLLM(boom), PromptCache(), stats=stats).reason == "LLM_ERROR"
    budget, llm = Budget(max_calls=1), MockLLM(_responder)
    run_agent(SPEC, _snap("2024-01-31", gp=0.4), llm, PromptCache(), budget=budget, stats=stats)
    out = run_agent(SPEC, _snap("2024-01-31", gp=0.2), llm, PromptCache(), budget=budget, stats=stats)
    assert isinstance(out, Abstain) and out.detail == "daily budget exhausted" and llm.calls == 1
    assert stats.abstentions == {"LLM_ERROR": 2} and stats.signals == 1


# ------------------------------------------------------------------ 13.3 abstain != flat
def test_ac_13_3_1_abstain_is_nan_flat_is_zero():
    a = pd.Series({"X": 0.8})
    assert blend({"a1": a, "a2": pd.Series({"X": np.nan})})["X"] == pytest.approx(0.8)
    assert blend({"a1": a, "a2": pd.Series({"X": 0.0})})["X"] == pytest.approx(0.4)
    assert np.isnan(blend({"a1": a, "a2": pd.Series({"X": np.nan})}, k_min=2)["X"])
    assert blend({"a1": a, "a2": pd.Series({"X": 0.0})}, dispersion_max=1.0)["X"] == pytest.approx(0.4 * 0.6)


def test_ac_13_3_2_abstention_rate_warning():
    assert abstention_warnings({"a": {"abstain_rate": 0.35}, "b": {"abstain_rate": 0.1}}) == [
        "agent a: abstention rate 35% > 30%"]


# ------------------------------------------------------------------ 13.4 PIT memory
@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 150), st.integers(1, 30)), min_size=1, max_size=25), st.integers(0, 199))
def test_ac_13_4_1_memory_never_contains_unresolved_future(preds, replay_i):
    sessions = pd.bdate_range("2024-01-01", periods=200)
    opens = pd.DataFrame({"X": np.linspace(10, 20, 200), "BENCH": 100.0}, index=sessions)
    led = PredictionLedger()
    for i, h in preds:
        led.record(AgentSignal(symbol="X", as_of=sessions[i].date(), direction="LONG", conviction=70, horizon_days=h,
                               thesis="t", evidence=["e"], model_id="m", prompt_hash="k", trace_id="t",
                               agent_id="gp"), sessions)
    led.resolve(opens, benchmark="BENCH")
    d = sessions[replay_i]
    from quantfund.core.calendar import close_time_utc

    ctx = led.past_context("gp", "X", close_time_utc(d), n=1000)
    assert all(pd.Timestamp(p.horizon_end) < d for p in ctx)


# ------------------------------------------------------------------ 13.5 contamination (Phase 6 exit criterion)
def test_contamination_rule_and_names():
    name = SPEC.strategy_name
    assert name == "agent:gp@p1:mock-model"
    assert contamination(name, "2018-06-30", CUT) and contamination(name, "2018-07-02", CUT) is None
    assert contamination("agent:gp@p1:unknown-model", "2030-01-01", CUT)  # unknown cutoff = contaminated
    assert contamination("momentum_12_1", "2000-01-01", CUT) is None
    with pytest.raises(ContaminationError):
        assert_uncontaminated(name, "2017-01-01", CUT)
    assert AgentSpec(**{**SPEC.model_dump(), "memory": True}).strategy_name == "agent:gp@p1+mem:mock-model"


def _agent_ledger(tmp_path, windows):
    led = Ledger(tmp_path / "ledger.jsonl")
    pre = Prereg(family="agent:gp", hypothesis="h", mechanism="m", dev_window=["2016-01-01", "2019-12-31"],
                 holdout_window=["2020-01-01", "2021-12-31"], primary_metric="sharpe",
                 decision_rules={"min_sharpe": 0.3})
    ids = []
    for i, (v, win) in enumerate(windows):
        cfg = FundConfig(strategy=f"agent:gp@{v}:mock-model").model_dump()
        ids.append(led.record(Trial(family="agent:gp", hypothesis="h", config=cfg, metrics={"sharpe": 1.0 + i},
                                    data_hash="d", eval_window=win, evidence="dev_backtest", prereg_hash=pre.hash()),
                              returns=pd.Series(np.random.default_rng(i).normal(0.001, 0.01, 50))))
    return led, pre, ids


AGENT_CMP = frozenset({"params", "strategy"})  # prompt versions differ only in the strategy name


def test_ac_13_5_1_lock_and_holdout_refuse_pre_cutoff_windows(tmp_path):
    led, pre, ids = _agent_ledger(tmp_path, [("p1", ("2017-01-02", "2019-12-31")), ("p2", ("2018-07-02", "2019-12-31"))])
    lc = Lifecycle(tmp_path / "lc", led, code_rev=lambda: "abc", dirty=lambda: False, cutoffs=CUT)
    with pytest.raises(LifecycleError, match="contaminated agent trials"):
        lc.lock(CandidateSet.create(led, ids, pre, AGENT_CMP), pre)
    lc.lock(CandidateSet.create(led, ids[1:], pre, AGENT_CMP), pre)  # post-cutoff trial only: allowed
    late = {"mock-model": date(2020, 6, 30)}  # holdout window starts before this cutoff
    lc2 = Lifecycle(tmp_path / "lc", led, code_rev=lambda: "abc", dirty=lambda: False, cutoffs=late)
    with pytest.raises(LifecycleError, match="holdout refused"):
        lc2.run_holdout("agent:gp", lambda lk: {"sharpe": 1.0}, pre, led.get(ids[1])["config_hash"], "d")


def test_ac_13_5_1_approval_and_promotion_refuse_pre_cutoff(tmp_path):
    from quantfund.execution.broker import PaperBroker
    from quantfund.live.governance import ApprovalStore, check_approval

    cfg = FundConfig(strategy="agent:gp@p1:mock-model", state_dir=str(tmp_path))
    ok, why, _ = check_approval(ApprovalStore(tmp_path), cfg, PaperBroker(), now=datetime(2018, 1, 2, tzinfo=UTC),
                                cutoffs=CUT)
    assert not ok and "contamination" in why
    ev = [{"event": "run_completed", "payload": {"as_of": "2018-05-01", "nav_after": 1e6}}]
    rep = promotion_report(ev, Mode.SHADOW, strategy="agent:gp@p1:mock-model", cutoffs=CUT)
    assert rep["checks"]["post_cutoff"] is False and not rep["eligible"]


def test_ac_13_5_2_trial_count_per_prompt_version(tmp_path):
    led, _, _ = _agent_ledger(tmp_path, [("p1", ("2018-07-02", "2019-12-31")), ("p2", ("2018-07-02", "2019-12-31")),
                                        ("p3", ("2018-07-02", "2019-12-31"))])
    assert led.n_trials("agent:gp") == 3


@pytest.fixture(scope="module")
def syn():
    return load_panel(FundConfig(data=DataConfig(start="2015-01-01", end="2019-12-31", synthetic_assets=40,
                                                 facts="synthetic")))


def test_ac_13_5_3_agent_strategy_enforced_and_dev_study_vs_random_control(syn):
    """Enforced: every synthetic date precedes the (registered) cutoff → no scores at all. The development-only
    contamination study (enforce_cutoff=False) scores and is triaged against the random-control null."""
    llm, cache = MockLLM(_responder), PromptCache()
    prod = make_agent_strategy(SPEC, llm, cache, cutoffs={"mock-model": date(2026, 6, 30)})
    s_prod = prod(syn, {"benchmark": "BENCH"})
    assert s_prod.notna().sum().sum() == 0 and prod.last_report["rejections"]["CONTAMINATED_BEFORE_CUTOFF"] > 0
    calls_after_first = llm.calls
    dev = make_agent_strategy(SPEC, llm, cache, cutoffs={"mock-model": date(2026, 6, 30)}, enforce_cutoff=False)
    s_dev = dev(syn, {"benchmark": "BENCH"})
    assert llm.calls == calls_after_first  # same prompts: the cache answers, the model is not asked again
    assert s_dev.notna().sum().sum() > 100 and dev.last_report["usage"]["hit_rate"] == 1.0
    tri = ic_triage(s_dev, forward_open_returns(syn.field("open", adjusted=True), 21), horizon=21, n_controls=20)
    assert "null_ic_p95" in tri and tri["verdict"] in {"ALIVE", "INCONCLUSIVE", "TRAIN_ONLY", "NOISE", "REVERSED"}
    calls_per_name_year = llm.calls / (40 * 5)
    assert calls_per_name_year < 13  # ≤ one call per name per rebalance, fewer when snapshots repeat


# ------------------------------------------------------------------ 13.6 downgrade-only flags
@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(-0.2, 0.2), min_size=3, max_size=3), st.lists(st.floats(-0.2, 0.2), min_size=3, max_size=3),
       st.lists(st.tuples(st.integers(0, 2), st.sampled_from(["VETO_NEW_LONG", "VETO_NEW_SHORT", "CAP", "EXIT"]),
                          st.floats(-0.1, 0.3)), max_size=6))
def test_ac_13_6_1_flags_never_add_risk(w, prev, flags):
    idx = ["A", "B", "C"]
    w, prev = pd.Series(w, index=idx), pd.Series(prev, index=idx)
    fl = [RiskFlag(symbol=idx[i], as_of=date(2024, 1, 2), action=a, cap_abs_weight=c, evidence=["e"])
          for i, a, c in flags]
    out, _ = apply_risk_flags(w, prev, fl)
    assert (out.abs() <= w.abs() + 1e-15).all()
    assert ((np.sign(out) == np.sign(w)) | (out == 0)).all()
    assert out.abs().sum() <= w.abs().sum() + 1e-12  # freed weight goes to cash, never redistributed


def test_ac_13_6_2_flag_without_evidence_rejected():
    w = pd.Series({"A": 0.1})
    out, ev = apply_risk_flags(w, pd.Series({"A": 0.0}), [RiskFlag(symbol="A", as_of=date(2024, 1, 2),
                                                                  action="EXIT", evidence=[])])
    assert out["A"] == 0.1 and not ev[0].accepted and ev[0].reason == "INSUFFICIENT_EVIDENCE"


# ------------------------------------------------------------------ 13.7 grounding
def test_ac_13_7_1_ungrounded_number_rejected():
    facts = {"revenue_growth_yoy": 0.12}
    assert check_claims([Claim(metric="revenue_growth_yoy", value=25)], facts)
    assert not check_claims([Claim(metric="revenue_growth_yoy", value=12)], facts)  # 12 (%) for 0.12 is fine
    assert check_claims([Claim(metric="eps", value=1.0)], facts) == ["unknown metric 'eps'"]
    assert undeclared_numbers("growth of 12% and margin of 47%", facts) == ["47%"]
    item = EvidenceItem.make("sec", "d", uri="d", kind="filing", published_at=DT, available_at=DT)
    sig = AgentSignal(symbol="X", as_of=date(2024, 3, 5), direction="LONG", conviction=80, horizon_days=21,
                      thesis="revenue up 25%", evidence=[item.evidence_id], model_id="claude-opus-5-5",
                      prompt_hash="k", trace_id="t", claims=[Claim(metric="revenue_growth_yoy", value=25)])
    cut = {"claude-opus-5-5": date(2023, 12, 31)}
    sc, rej, _ = gate_v2([sig], {"X"}, DT, cut, MemoryEvidenceStore([item]), {"X": facts})
    assert sc.empty and rej[0].reason == "UNGROUNDED_NUMBER"
    good = sig.model_copy(update={"claims": [Claim(metric="revenue_growth_yoy", value=0.12)]})
    sc, rej, _ = gate_v2([good, Abstain(symbol="Y", as_of=date(2024, 3, 5), agent_id="a", reason="TIMEOUT")],
                         {"X", "Y"}, DT, cut, MemoryEvidenceStore([item]), {"X": facts})
    assert sc["X"] == pytest.approx(0.8) and np.isnan(sc["Y"]) and not rej


# ------------------------------------------------------------------ 13.8 mandate
def test_mandate_deny_pause_and_review_triggers():
    exp = datetime(2030, 1, 1, tzinfo=UTC)
    m = AgentMandate(universe={"A", "B"}, max_sleeve_gross=0.3, max_name_weight=0.1, allowed_actions={"LONG", "FLAT"},
                     expires_at=exp, approved_by="pm")
    mk = lambda s, d, c=80: AgentSignal(symbol=s, as_of=date(2024, 1, 2), direction=d, conviction=c,  # noqa: E731
                                        horizon_days=21, thesis="t", evidence=["e"], model_id="m", prompt_hash="k",
                                        trace_id="t")
    d = evaluate_mandate(m, [mk("A", "LONG"), mk("Z", "LONG"), mk("B", "SHORT")], pd.Series({"A": 0.05}))
    assert d.status == "DENY" and d.denied == ["B", "Z"]
    d = evaluate_mandate(m, [mk("A", "LONG", 60)], pd.Series({"A": 0.2, "B": -0.15}), pd.Series({"A": 0.05}))
    assert d.status == "PAUSE"
    trig = {r.trigger for r in d.review}
    assert {"LOW_CONFIDENCE", "LARGE_WEIGHT_CHANGE", "NEW_SHORT"} <= trig
    assert evaluate_mandate(m.model_copy(update={"expires_at": datetime(2020, 1, 1, tzinfo=UTC)}), [],
                            pd.Series(dtype=float)).status == "DENY"


# ------------------------------------------------------------------ 13.10 read-only PIT tools
@settings(max_examples=30, deadline=None)
@given(st.integers(0, 900), st.integers(0, 23))
def test_ac_13_10_1_tools_never_return_the_future(syn, day_i, hour):
    tools = PITTools(syn)
    t = (syn.dates[200 + day_i] + pd.Timedelta(hours=hour)).tz_localize("UTC")
    for r in tools.call("prices", symbol="S003", as_of=t, lookback=500):
        assert pd.Timestamp(r["available_at"]) <= t
    ent = syn.secmaster.resolve("ticker", "S003", syn.dates[-1])
    for r in tools.call("facts", entity=ent, as_of=t):
        assert pd.Timestamp(r["available_at"]) <= t


def test_ac_13_10_2_tool_registry_is_read_only_allowlist(syn):
    assert all(t.read_only for t in TOOLS)
    assert not any(w in t.name.lower() for t in TOOLS for w in FORBIDDEN_WORDS)
    with pytest.raises(PermissionError):
        PITTools(syn).call("submit_order", symbol="S001", qty=100)
    with pytest.raises(ValueError):
        PITTools(syn).call("prices", symbol="S001", as_of=None)


# ------------------------------------------------------------------ layering (SPEC-13 header, ADR-15)
def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
    return {m for m in out if m.startswith("quantfund")}


def test_agent_layering():
    allowed = ("quantfund.core", "quantfund.data", "quantfund.features", "quantfund.labels", "quantfund.agents")
    for f in (SRC / "agents").glob("*.py"):
        bad = [m for m in _imports(f) if not m.startswith(allowed)]
        assert not bad, f"{f.name} imports {bad}"
    for layer in ("portfolio", "risk", "execution", "live", "backtest", "research"):
        for f in (SRC / layer).rglob("*.py"):
            assert not [m for m in _imports(f) if m.startswith("quantfund.agents")], f"{layer}/{f.name} imports agents"
