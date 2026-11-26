"""SPEC-01 acceptance tests."""

import numpy as np
import pandas as pd
import pytest

from quantfund.data import Panel, SyntheticConfig, fail_closed, generate_panel, liquid_universe, validate_panel
from quantfund.data.store import ParquetStore
from quantfund.data.validate import DataQualityError


def _mini():
    d = pd.bdate_range("2021-01-04", periods=5)
    df = pd.DataFrame({
        "date": list(d) * 2, "symbol": ["A"] * 5 + ["B"] * 5,
        "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 1000.0, "adj_factor": 1.0,
    })
    df["available_at"] = (pd.to_datetime(df["date"]) + pd.Timedelta(hours=21, minutes=15)).dt.tz_localize("UTC")
    return df


def test_ac_01_1_1_rejects_duplicates_and_missing_columns():
    df = _mini()
    with pytest.raises(ValueError):
        Panel(pd.concat([df, df.iloc[:1]]))
    with pytest.raises(ValueError):
        Panel(df.drop(columns=["available_at"]))


def test_ac_01_1_2_as_of_never_returns_future(panel):
    t = pd.Timestamp("2017-06-15 20:00", tz="UTC")  # before that day's 16:15 NY availability
    v = panel.as_of(t)
    assert (v.frame["available_at"] <= t).all()
    assert v.dates[-1] == pd.Timestamp("2017-06-14")


def test_ac_01_1_3_wide_sorted(panel):
    w = panel.field("close")
    assert w.index.is_monotonic_increasing and list(w.columns) == sorted(w.columns)


@pytest.mark.parametrize("mutate,check", [
    (lambda d: d.assign(close=np.where(d.index == 2, -1.0, d["close"])), "nonpositive_price"),
    (lambda d: d.assign(high=np.where(d.index == 3, 5.0, d["high"])), "ohlc_inconsistent"),
    (lambda d: d.assign(volume=np.where(d.index == 1, -5.0, d["volume"])), "negative_volume"),
    (lambda d: d.assign(available_at=d["available_at"] - pd.Timedelta(hours=20)), "zero_lag"),
])
def test_ac_01_2_1_checks_fire(mutate, check):
    rep = validate_panel(Panel(mutate(_mini())))
    assert check in rep.by_check()
    assert not rep.ok
    with pytest.raises(DataQualityError):
        fail_closed(rep)


def test_ac_01_2_1_stale_and_outlier_warn():
    d = pd.bdate_range("2021-01-04", periods=12)
    # unchanged close but varying volume: a thinly traded name (WARN). Identical O/H/L/C AND volume would be a
    # stuck feed re-serving yesterday's bar, which is the separate ERROR ``repeated_bar`` (SPEC-09 §09.10).
    df = pd.DataFrame({"date": d, "symbol": "A", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                       "volume": 100.0 + np.arange(12), "adj_factor": 1.0})
    df.loc[11, ["open", "high", "low", "close"]] = 30.0
    df["available_at"] = (df["date"] + pd.Timedelta(hours=21)).dt.tz_localize("UTC")
    rep = validate_panel(Panel(df))
    assert {"stale_price", "return_outlier"} <= set(rep.by_check())
    assert rep.ok  # warnings only


def test_ac_01_2_1_clean_synthetic_has_no_errors(panel):
    assert validate_panel(panel).ok


def test_ac_01_3_1_store_roundtrip_and_versions(tmp_path):
    st = ParquetStore(tmp_path)
    df = _mini()
    assert st.write("prices", df) == 1
    assert st.write("prices", df) == 2
    back = st.read("prices")
    pd.testing.assert_frame_equal(back.reset_index(drop=True), df.reset_index(drop=True), check_dtype=False)
    assert st.meta("prices")["rows"] == len(df)
    assert st.query("select count(*) as n from prices")["n"].iloc[0] == len(df)


def test_ac_01_4_1_universe_no_lookahead(panel):
    elig = liquid_universe(panel, min_history=252)
    first_bar = panel.field("close").notna().idxmax()
    for s in elig.columns:
        on = elig[s][elig[s]]
        if len(on):
            assert on.index[0] >= first_bar[s] + pd.tseries.offsets.BDay(200)


def test_ac_01_5_determinism_validity_clustering():
    cfg = SyntheticConfig(n_assets=10, start="2016-01-01", end="2018-12-31", seed=5)
    a, b = generate_panel(cfg), generate_panel(cfg)
    pd.testing.assert_frame_equal(a.frame, b.frame)
    assert validate_panel(a).ok
    adj = a.field("close", adjusted=True)
    r2 = (np.log(adj / adj.shift(1)) ** 2)
    assert r2.apply(lambda s: s.autocorr(1)).mean() > 0.05


def test_splits_are_neutral_in_adjusted_prices(panel):
    raw = panel.field("close")
    adj = panel.field("close", adjusted=True)
    raw_jump = (raw / raw.shift(1)).abs()
    adj_jump = (adj / adj.shift(1)).abs()
    big = raw_jump < 0.45  # 2:1 or 3:1 split days
    assert big.to_numpy().sum() > 0
    assert (adj_jump.to_numpy()[big.to_numpy()] > 0.7).all()  # adjusted series has no split jump
