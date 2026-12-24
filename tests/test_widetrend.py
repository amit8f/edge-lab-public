"""WIDETREND1 on made-up prices (no network)."""
import numpy as np
import pandas as pd
import pytest

from tracks.main.longterm import screen_widetrend as W

DAYS = pd.bdate_range("2000-01-03", "2004-12-31")
CL = {"stocks": ["a", "b"], "bonds": ["c"]}


def noise(seed, drift=0.0, sd=0.01):
    return pd.Series(np.random.default_rng(seed).normal(drift, sd, len(DAYS)), index=DAYS)


def frame():
    return pd.DataFrame({"a": noise(1, 0.002), "b": noise(2, -0.002), "c": noise(3, 0.002, 0.005)})


def test_bond_at_a_steady_yield_earns_its_yield():
    r = W.par_bond(pd.Series(5.0, index=DAYS), DAYS, 10)
    assert (1 + r).prod() ** (365 / (DAYS[-1] - DAYS[0]).days) - 1 == pytest.approx(0.0513, abs=0.0005)
    y = pd.Series(np.where(DAYS < DAYS[50], 5.0, 5.1), index=DAYS)
    assert W.par_bond(y, DAYS, 20).iloc[49] < W.par_bond(y, DAYS, 5).iloc[49] < 0


def test_a_gap_is_never_filled():
    y = pd.Series(5.0, index=DAYS)
    y["2001-01-01":"2002-06-30"] = np.nan                  # FRED has no 20-year yield from 1987 to 1993
    assert W.after_holes(y).index[0] == pd.Timestamp("2002-07-01")
    assert W.after_holes(pd.Series(5.0, index=DAYS)).index[0] == DAYS[0]


def test_currency_direction_and_carry():
    rate = pd.Series(2.52, index=pd.date_range("1999-12-01", "2004-12-01", freq="MS"))
    rf = pd.Series(0.0, index=DAYS)
    spot = pd.Series(100.0, index=DAYS)
    spot[DAYS[10]:] = 101.0                              # yen per dollar up: the yen falls
    r = W.currency(spot, True, rate, rf, DAYS)
    assert r[DAYS[10]] == pytest.approx(100 / 101 - 1 + 0.0001)
    assert r[DAYS[20]] == pytest.approx(0.0001)
    assert W.currency(spot, False, rate, rf, DAYS)[DAYS[10]] == pytest.approx(0.0101)


def test_a_short_rate_is_used_from_the_next_month():
    rate = pd.Series([0.0, 25.2], index=pd.to_datetime(["2000-01-01", "2000-02-01"]))
    r = W.currency(pd.Series(1.0, index=DAYS), False, rate, pd.Series(0.0, index=DAYS), DAYS)
    assert r["2000-02-29"] == 0 and r["2000-03-01"] == pytest.approx(0.001)


def test_weights_follow_the_trend_and_use_only_the_past():
    x = frame()
    w = W.weights(x, CL)
    m = pd.Period("2003-06", "M")
    assert min(w) == pd.Period("2001-02", "M")            # January 2000 has no close before it to start from
    assert w[m]["a"] > 0 > w[m]["b"] and w[m]["c"] > 0
    assert w[m]["c"] == pytest.approx(0.10 / (0.005 * 252 ** 0.5) / 2 * 2, rel=0.3)
    y = x.copy()
    y.loc["2003-06-01":] = -0.05
    assert W.weights(y, CL)[m].equals(w[m])


def test_a_late_market_waits_twelve_months():
    x = frame()
    x.loc[:"2002-03-15", "b"] = np.nan
    w = W.weights(x, CL)
    assert w[pd.Period("2003-03", "M")]["b"] == 0 and w[pd.Period("2003-04", "M")]["b"] != 0


def test_sleeve_trades_a_day_late_and_pays():
    x = frame()
    w = W.weights(x, CL)
    d = W.sleeve(x, w, cost=0.0, fee=0.0)
    day = x.index[x.index.to_period("M") == pd.Period("2003-06", "M")]
    may, june = w[pd.Period("2003-05", "M")], w[pd.Period("2003-06", "M")]
    assert d[day[0]] == pytest.approx((may * x.loc[day[0]]).sum())
    assert d[day[1]] == pytest.approx((june * x.loc[day[1]]).sum())
    paid = W.sleeve(x, w, cost=0.001, fee=0.0)
    assert (d - paid)[day[1]] == pytest.approx(0.001 * (june - may).abs().sum())


def test_random_directions_lose_to_a_real_trend():
    x = frame()
    w = W.weights(x, CL)
    assert W.random_signs(x, w, float(W.by_month(W.sleeve(x, w)).mean()))["p"] < 0.01
    assert W.random_signs(x, w, -0.0007)["p"] > 0.2


def test_mix_of_equal_parts():
    r = pd.Series(0.001, index=DAYS)
    e = W.with_stocks(r, r, pd.Series(0.0, index=DAYS))
    assert e.iloc[-1] == pytest.approx(1.001 ** len(DAYS), rel=1e-3)


def test_judge():
    rng = np.random.default_rng(0)
    good, bad = {"sharpe": 1, "largest_fall": 0.2}, {"sharpe": 0.5, "largest_fall": 0.5}
    m = pd.Series(rng.normal(0.01, 0.02, 300))
    al = {"alpha": 0.01, "t": 4.0}
    assert W.judge(m, m[200:], al, 0.0, {"all": (good, bad)})["verdict"] == "PASS"
    assert W.judge(m, m[200:], al, 0.5, {"all": (good, bad)})["verdict"].startswith("NEAR")
    assert W.judge(m, m[200:], al, 0.0, {"all": (bad, good)})["verdict"] == "FAILED"
    assert W.judge(-m, -m[200:], al, 0.0, {"all": (good, bad)})["verdict"] == "FAILED"


def test_whole_run_on_made_up_markets(tmp_path, monkeypatch):
    days = pd.bdate_range("2001-01-01", "2025-09-30")
    rng = np.random.default_rng(5)
    x = pd.DataFrame(rng.normal(0.0002, 0.008, (len(days), 13)), index=days, columns=[c for v in W.CLASSES.values() for c in v])
    rf = pd.Series(0.0001, index=days)
    months = pd.period_range("2001-01", "2025-09", freq="M")
    ff5 = pd.DataFrame(rng.normal(0, 0.03, (len(months), 6)), index=months, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    umd = pd.DataFrame({"Mom": rng.normal(0, 0.03, len(months))}, index=months)
    monkeypatch.setattr(W, "load", lambda: (x, rf, {}, {}))
    monkeypatch.setattr(W.stats, "fetch_french", lambda n: ((umd if "Mom" in n else ff5), "sha"))
    monkeypatch.setattr(W, "etf_returns", lambda s: x[{v: k for k, v in W.FUNDS.items()}.get(s, "us")]["2016-01-04":])
    monkeypatch.setattr(W, "DRAWS", 50)
    W.run(tmp_path)
    import json
    res = json.loads((tmp_path / "WIDETREND1_result.json").read_text())
    assert res["verdict"] and res["months"] > 270 and set(res["reported"]["real_funds"]) == set(W.REAL)
    x.loc[days[100], "jpy"] = np.nan
    W.run(tmp_path)
    assert "stopped" in json.loads((tmp_path / "WIDETREND1_result.json").read_text())
