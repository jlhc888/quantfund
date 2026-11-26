"""Mutation-certified validators (SPEC-09 §09.10): test the testers.

Each defect archetype a validator claims to catch (``validate.ARCHETYPES``) is planted into clean synthetic data
at several places. Each plant must be caught by an issue code that names the archetype (recall 1.0), and the
clean data must produce zero issues with those codes (no false positives). An archetype without a planter fails
the suite, so a new validator cannot merge without its archetypes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from quantfund.data import SyntheticConfig, generate_panel
from quantfund.data.facts import FactTable, append_only_issues, doc_time_issues
from quantfund.data.panel import Panel
from quantfund.data.secmaster import SecurityMaster
from quantfund.data.validate import ARCHETYPES, validate_panel

N_CASES = 5


@pytest.fixture(scope="module")
def clean():
    p = generate_panel(SyntheticConfig(n_assets=20, start="2016-01-01", end="2019-12-31", seed=11))
    return p, p.secmaster


def _facts(rng) -> FactTable:
    rows = []
    for e in range(6):
        for q in range(8):
            pe = pd.Timestamp("2018-03-31") + pd.offsets.QuarterEnd(q)
            acc = (pe + pd.Timedelta(days=int(rng.integers(25, 45)), hours=int(rng.integers(6, 20)))).tz_localize(
                "America/New_York").tz_convert("UTC")
            rows.append(dict(entity=f"E{e:03d}", field="us-gaap:Revenues", period_end=pe, value=float(rng.normal(100, 10)),
                             source="sec", doc_id=f"{e}-{q}", source_rank=0, available_at=acc, doc_time=acc))
    return FactTable(pd.DataFrame(rows))


def _codes(issues) -> set[str]:
    return {i.check if hasattr(i, "check") else i[0] for i in issues}


# ---------------------------------------------------------------- detectors (what runs in production)
def detect_panel(panel: Panel, sm: SecurityMaster) -> set[str]:
    return _codes(validate_panel(panel, secmaster=sm).issues)


# ---------------------------------------------------------------- planters: (clean panel, sm, rng) -> codes found
def _pick(panel: Panel, rng, min_index: int = 60) -> tuple[str, pd.Timestamp]:
    df = panel.frame
    df = df[(df["symbol"] != "BENCH") & (df["date"] >= panel.dates[min_index])]
    r = df.iloc[int(rng.integers(0, len(df)))]
    return r["symbol"], r["date"]


def plant_available_at_shift(panel, sm, rng, case):
    if case % 2:  # facts: knowledge time moved one day before the EDGAR acceptance
        ft = _facts(rng)
        df = ft.df.copy()
        i = int(rng.integers(0, len(df)))
        df.loc[i, "available_at"] = df.loc[i, "doc_time"] - pd.Timedelta(days=1)
        return _codes(doc_time_issues(FactTable(df)))
    s, d = _pick(panel, rng)
    df = panel.frame.copy()
    m = (df["symbol"] == s) & (df["date"] == d)
    df.loc[m, "available_at"] = df.loc[m, "available_at"] - pd.Timedelta(days=1)
    return detect_panel(Panel(df), sm)


def plant_restatement_overwrite(panel, sm, rng, case):
    v1 = _facts(rng)
    df = v1.df.copy()
    i = int(rng.integers(0, len(df)))
    if case % 2:  # overwrite in place: the original value is replaced by the restated one
        df.loc[i, "value"] = df.loc[i, "value"] * 0.9
    else:  # or the original row vanishes in favour of the amendment
        amend = df.loc[[i]].assign(doc_id="AMEND", value=df.loc[i, "value"] * 0.9,
                                   available_at=df.loc[i, "available_at"] + pd.Timedelta(days=60))
        df = pd.concat([df.drop(index=i), amend], ignore_index=True)
    return _codes(append_only_issues(v1, FactTable(df)))


def plant_unit_error_100x(panel, sm, rng, case):
    s, d = _pick(panel, rng)
    df = panel.frame.copy()
    m = (df["symbol"] == s) & (df["date"] == d)
    df.loc[m, ["open", "high", "low", "close"]] *= 100.0 if case % 2 else 0.01
    return detect_panel(Panel(df), sm)


def plant_stale_repeated_bar(panel, sm, rng, case):
    s, d = _pick(panel, rng)
    df = panel.frame.copy()
    sym = df[df["symbol"] == s].sort_values("date")
    k = sym.index[sym["date"] == d][0]
    prev = sym.index[sym.index.get_loc(k) - 1]
    df.loc[k, ["open", "high", "low", "close", "volume", "adj_factor"]] = \
        df.loc[prev, ["open", "high", "low", "close", "volume", "adj_factor"]].to_numpy()
    return detect_panel(Panel(df), sm)


def plant_survivorship(panel, sm, rng, case):
    df = panel.frame
    tick = sm.df[(sm.df["id_type"] == "ticker") & (sm.df["id_value"] != "BENCH")]
    dead = tick[tick["valid_to"].notna()]["id_value"].tolist()
    live = tick[tick["valid_to"].isna()]["id_value"].tolist()
    if case % 2 and dead:  # a delisted name dropped entirely (vendor universe = today's survivors)
        s = dead[int(rng.integers(0, len(dead)))]
        return detect_panel(Panel(df[df["symbol"] != s]), sm)
    s = live[int(rng.integers(0, len(live)))]  # or its last months cut off
    cut = panel.dates[-int(rng.integers(20, 120))]
    return detect_panel(Panel(df[~((df["symbol"] == s) & (df["date"] > cut))]), sm)


def plant_ticker_reuse(panel, sm, rng, case):
    tick = sm.df[(sm.df["id_type"] == "ticker") & (sm.df["valid_to"].isna()) & (sm.df["id_value"] != "BENCH")]
    r = tick.iloc[int(rng.integers(0, len(tick)))]
    switch = panel.dates[int(rng.integers(len(panel.dates) // 4, 3 * len(panel.dates) // 4))]
    if switch <= r["valid_from"]:
        switch = r["valid_from"] + pd.Timedelta(days=200)
    d = sm.df.copy()
    d.loc[(d["entity"] == r["entity"]) & (d["id_type"] == "ticker"), "valid_to"] = switch
    d = pd.concat([d, pd.DataFrame([{"entity": "E999", "id_type": "ticker", "id_value": r["id_value"],
                                     "valid_from": switch, "valid_to": pd.NaT, "source": "plant"}])])
    return detect_panel(panel, SecurityMaster(d))  # the vendor series is unchanged: two firms stitched together


PLANTERS: dict[str, Callable] = {
    "available_at_shift": plant_available_at_shift,
    "restatement_overwrite": plant_restatement_overwrite,
    "unit_error_100x": plant_unit_error_100x,
    "stale_repeated_bar": plant_stale_repeated_bar,
    "survivorship": plant_survivorship,
    "ticker_reuse": plant_ticker_reuse,
}


def test_every_declared_archetype_has_a_planter():
    assert set(ARCHETYPES) == set(PLANTERS)


@pytest.mark.parametrize("archetype", sorted(ARCHETYPES))
def test_recall_is_one(clean, archetype):
    panel, sm = clean
    rng = np.random.default_rng(sorted(ARCHETYPES).index(archetype) + 101)
    missed = []
    for case in range(N_CASES):
        found = PLANTERS[archetype](panel, sm, rng, case)
        if not found & set(ARCHETYPES[archetype]):
            missed.append((case, sorted(found)))
    assert not missed, f"{archetype} not caught by {ARCHETYPES[archetype]} in cases {missed}"


def test_no_false_positives_on_clean_data(clean):
    panel, sm = clean
    all_codes = {c for codes in ARCHETYPES.values() for c in codes}
    ft = _facts(np.random.default_rng(3))
    found = detect_panel(panel, sm) | _codes(doc_time_issues(ft))
    found |= _codes(append_only_issues(ft, ft.append(pd.DataFrame([{**ft.df.iloc[0].to_dict(), "doc_id": "AMEND",
                                                                    "value": 1.0}]))))
    assert not found & all_codes, found & all_codes
