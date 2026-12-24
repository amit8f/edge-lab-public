"""SLOWMIX1: timing of signals, positions, costs and the pass rule, on made-up prices."""
import numpy as np
import pandas as pd

from tracks.main.longterm import screen_slowmix as S


def _world(n=700, seed=0):
    days = pd.bdate_range("2000-01-03", periods=n)
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.normal(0.0003, 0.01, (n, 3)), index=days, columns=["stock", "dev", "bond"])
    return r, pd.Series(0.0001, index=days)


def test_trend_uses_only_the_twelve_months_before():
    r, rf = _world()
    on = S.trend_on(r, rf)
    first = min(on)
    assert str(first) == "2001-02"                              # Jan 2000's end to Jan 2001's end, held in Feb 2001
    e = S.month_ends(r.index)
    a, b = e[pd.Period("2000-01")], e[pd.Period("2001-01")]
    want = (1 + r.iloc[a + 1:b + 1]).prod() > (1 + rf.iloc[a + 1:b + 1]).prod()
    assert (on[first] == want.to_numpy().astype(float)).all()
    r2 = r.copy()
    r2.iloc[b + 1:] = 0.05                                      # the future changes nothing
    assert (S.trend_on(r2, rf)[first] == on[first]).all()


def test_schedule_waits_a_close_then_switches_for_the_last_five_sessions():
    r, rf = _world()
    s, start, end = S.schedule(r, rf, "book")
    m = pd.Period("2001-02")
    e = S.month_ends(r.index)
    first, last = e[m - 1] + 1, e[m]
    assert start == first and s[first].sum() == 0 and first + 1 in s
    assert (s[first + 1] == S.trend_on(r, rf)[m] / 3).all()
    switch = last - 4                                           # returns of the last five sessions
    assert switch in s and s[switch].sum() == 1 and s[switch][1] == 0          # never foreign stocks
    assert max(s) <= end


def test_simulate_drift_costs_and_cash():
    days = pd.bdate_range("2001-01-01", periods=3)
    r = pd.DataFrame({"stock": [0.10, 0.10, 0.0], "bond": [0.0, 0.0, 0.0]}, index=days)
    rf = pd.Series(0.01, index=days)
    eq, orders = S.simulate(r, rf, {0: np.array([0.5, 0.0]), 2: np.array([0.0, 0.0])}, 0, 2, cost=0.01)
    v0 = 1 - 0.01 * 0.5
    pos, cash = v0 / 2 * 1.1 * 1.1, v0 / 2 * 1.01 ** 2
    assert np.isclose(eq.iloc[1], pos + cash) and orders == 2
    assert np.isclose(eq.iloc[2], (pos + cash - 0.01 * pos) * 1.01)


def test_hold_is_the_stock_market_and_monthly_adds_up():
    r, rf = _world()
    s, a, b = S.schedule(r, rf, "hold")
    eq, orders = S.simulate(r, rf, s, a, b, cost=0.0)
    assert orders == 1 and np.isclose(eq.iloc[-1], (1 + r["stock"].iloc[a:b + 1]).prod())
    assert np.isclose((1 + S.monthly(eq)).prod(), eq.iloc[-1])


def test_alpha_finds_a_planted_edge_and_not_a_static_mix():
    r, rf = _world(3000)
    mix = pd.Series(np.cumprod(1 + 0.5 * r["stock"] + 0.5 * r["bond"]), index=r.index)
    plus = pd.Series(np.cumprod(1 + 0.5 * r["stock"] + 0.5 * r["bond"] + 0.0005), index=r.index)
    assert abs(S.alpha(mix, r, rf)["alpha"]) < 0.001
    a = S.alpha(plus, r, rf)
    assert 0.008 < a["alpha"] < 0.013 and a["t"] > 5


def test_on_days_keeps_every_return():
    r = pd.Series([0.01, 0.02, 0.03], index=pd.to_datetime(["2001-01-02", "2001-01-03", "2001-01-04"]))
    got = S.on_days(pd.concat([pd.Series([0.0], index=pd.to_datetime(["2001-01-01"])), r]), pd.to_datetime(["2001-01-01", "2001-01-02", "2001-01-04"]))
    assert np.isnan(got.iloc[0]) and np.isclose(got.iloc[2], 1.02 * 1.03 - 1)


def test_after_tax():
    days = pd.to_datetime(["2001-12-31", "2002-12-31", "2003-12-31"])
    eq = pd.Series([1.2, 0.9, 1.2], index=days)
    v = 1.2 - 0.05                                              # 25% of the first year's 0.2
    loss = v * (0.9 / 1.2 - 1)
    gain = (v + loss) * (1.2 / 0.9 - 1)
    want = v + loss + gain - 0.25 * max(gain + loss, 0)
    m = len(S.monthly(eq)) / 12
    assert np.isclose(S.after_tax(eq, True), want ** (1 / m) - 1)
    assert np.isclose(S.after_tax(eq, False), 1.15 ** (1 / m) - 1)


def test_verdict():
    d = lambda g, f, s: {"growth_a_year": g, "largest_fall": f, "sharpe": s}
    long = {"all": {"book": d(.12, .2, 1.), "hold": d(.1, .5, .5), "notrend": d(.12, .3, .9)}, "alpha": {"alpha": .003, "t": 3.2}}
    funds = {"all": {"book": d(.08, .2, .6)}, "alpha": {"alpha": .001}}
    assert S.verdict(long, funds, .02)[1] == "PASS"
    long["alpha"]["t"] = 2.0
    assert S.verdict(long, funds, .02)[1].startswith("NEAR")
    long["all"]["notrend"]["sharpe"] = 1.1
    assert S.verdict(long, funds, .02)[1] == "FAILED"


def test_study_runs_end_to_end():
    r, rf = _world(1500)
    res, eqs = S.study(r, rf)
    assert res["months"] == len(S.monthly(eqs["hold"])) and set(res["all"]) == {"book", "trend", "monthend", "hold", "basket", "notrend"}
    assert all(len(e) == len(eqs["book"]) for e in eqs.values())
