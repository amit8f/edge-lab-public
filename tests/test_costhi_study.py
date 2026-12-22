import numpy as np
import pandas as pd

from adaptive import costs as AC
from tracks.news import costhi_study as K


def frame(n_days=300, seed=0):
    """Ten candidates a day (5 long, 5 short, longs first as NX3 orders them); the first two of each side are dear."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-06-01", periods=n_days)
    d = np.repeat(days, 10)
    side = np.tile([1] * 5 + [-1] * 5, n_days)
    dear = np.tile([True, True, False, False, False] * 2, n_days)
    gross = 0.012 + rng.normal(0, 0.01, len(d))
    hs = np.where(dear, 0.02, 0.0005)
    return pd.DataFrame({"symbol": "S", "d": d, "side": side, "year": d.year, "gross": gross, "net_m": gross - 2 * hs,
                         "hs_in": hs, "cost_in": 2 * hs, "move": 0.012 + rng.uniform(0, 0.001, len(d))})


def test_entry_cost_swaps_the_flat_spread_for_twice_the_quote():
    c = K.entry_cost([0.006, 0.009, 0.006], [20.0, 3.0, 20.0], [0.001, 0.002, np.nan])
    assert np.isclose(c[0], 0.006 - AC.SPREAD_ROUND_TRIP["main"] + 0.002)
    assert np.isclose(c[1], 0.009 - AC.SPREAD_ROUND_TRIP["penny"] + 0.004)
    assert np.isnan(c[2])


def test_a_skipped_candidate_frees_its_slot():
    p = pd.DataFrame({"d": pd.Timestamp("2024-01-02"), "side": [1, 1, 1, 1, 1, -1]})
    assert list(K.slots(p, [True] * 6)) == [True, True, True, False, False, True]
    assert list(K.slots(p, [False, True, True, False, True, False])) == [False, True, True, False, True, False]


def test_days_without_a_trade_count_as_zero():
    p = frame(3)
    days = pd.DatetimeIndex(sorted(p["d"].unique()))
    m = (p["d"] == days[0]).to_numpy()
    x = K.daily(p, m, days)
    assert x[0] != 0 and list(x[1:]) == [0.0, 0.0]


def test_random_control_takes_as_many_per_side_from_the_pool():
    p = frame(4).assign(net_m=lambda f: np.where(f["side"] == 1, 0.01, -0.02))
    days = pd.DatetimeIndex(sorted(p["d"].unique()))
    m = K.slots(p, p["side"] == 1)
    x = K.random_daily(p, m, np.ones(len(p), bool), days, np.random.default_rng(1), draws=5)
    assert np.allclose(x, 3 * 0.01 * K.UNIT)


def factors(days):
    m = pd.PeriodIndex(sorted(set(days.dt.to_period("M"))), freq="M")
    r = np.random.default_rng(3).normal(0, 0.02, (len(m), 6))
    return pd.DataFrame(r[:, :5], index=m, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA"]), pd.DataFrame(r[:, 5:], index=m, columns=["Mom"])


def test_filter_passes_when_dear_trades_lose_and_fails_without_an_edge():
    p = frame()
    rep = K.run(p, factors(p["d"]))
    assert rep["verdict"] == "passed" and rep["COST_HI"]["trades"] == 1800
    assert np.isclose(rep["skipped_share"], 0.4)
    q = p.assign(gross=p["gross"] - 0.012, net_m=p["net_m"] - 0.012)
    rep = K.run(q, factors(q["d"]))
    assert rep["verdict"] == "failed" and not rep["checks"]["own_net"]


def test_a_candidate_without_a_quote_is_skipped():
    p = frame()
    p.loc[p.index % 10 == 2, ["hs_in", "cost_in"]] = np.nan
    assert K.run(p, factors(p["d"]))["COST_HI"]["trades"] == 300 * 5
