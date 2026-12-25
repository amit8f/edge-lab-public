"""THRESH1 on synthetic prices (no network)."""
import numpy as np
import pandas as pd

from tracks.main.longterm import screen_thresh1 as T


def frame(n=9000, seed=0, start="1990-01-02"):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"stock": rng.normal(0.0003, 0.011, n), "bond": rng.normal(0.0002, 0.004, n)}, index=days)


def test_funds_drift_with_the_market_and_go_back_at_their_band():
    days = pd.bdate_range("2020-01-01", periods=2)
    d = T.fund_drift(pd.Series([-0.05, 0.0], days), pd.Series([0.0, 0.0], days), np.array([0.0, 0.02]))
    w = 0.6 * 0.95 / (0.6 * 0.95 + 0.4)
    assert abs(d.iloc[0] - (w - 0.6)) < 1e-12                    # both funds off by the same amount
    assert abs(d.iloc[1] - (w - 0.6) / 2) < 1e-12                # 1.2 points off: only the zero-band fund traded back


def test_the_signal_uses_no_future():
    r = frame()
    cut = 6000
    r2 = r.copy()
    r2.iloc[cut + 1:] = 0.02
    a, b = (T.extreme(T.fund_drift(x["stock"], x["bond"])) for x in (r, r2))
    assert (a.iloc[:cut + 1] == b.iloc[:cut + 1]).all() and not a.iloc[:T.MIN_HISTORY - 1].any()
    h = T.holding(a)
    assert (h.iloc[2:].to_numpy() == a.iloc[:-2].astype(float).to_numpy()).all()


def test_month_end_days_are_the_last_five_and_never_held():
    r = frame()
    skip = pd.Series(T.month_end_days(r.index), index=r.index)
    m = skip[skip.index.to_period("M") == pd.Period("2001-03")]
    assert m.sum() == 5 and m.iloc[-5:].all()
    assert T.holding(T.extreme(T.fund_drift(r["stock"], r["bond"])), skip=skip)[skip].sum() == 0


def test_a_run_pays_one_round_trip():
    days = pd.bdate_range("2020-01-01", periods=6)
    h, x = pd.Series([0, 1, 1, 0, 1, 0.0], days), pd.Series(0.0, days)
    z, base = T.value_added(h, x, pd.Series(False, index=days))
    assert base == 0 and abs(z.sum() + 4 * T.COST) < 1e-15


def study(r, span=("1998-01-01", "2024-01-01")):
    skip = pd.Series(T.month_end_days(r.index), index=r.index)
    h = T.holding(T.extreme(T.fund_drift(r["stock"], r["bond"])), skip=skip)
    return T.test(h, r["stock"], skip, span, np.random.default_rng(1))[0]


def test_a_planted_effect_is_found_and_noise_is_not():
    r = frame()
    skip = pd.Series(T.month_end_days(r.index), index=r.index)
    h = T.holding(T.extreme(T.fund_drift(r["stock"], r["bond"])), skip=skip)
    planted = r["stock"] + 0.0025 * h
    got = T.test(h, planted, skip, ("1998-01-01", "2024-01-01"), np.random.default_rng(1))[0]
    assert got["nw_t"] > 3 and got["shift_p"] < 0.01
    ts = [study(frame(seed=s))["nw_t"] for s in range(1, 13)]
    assert abs(np.mean(ts)) < 0.8 and max(ts) < 3


def test_verdict_needs_the_early_years_to_be_empty():
    good = {"added_a_day_held": 0.001, "nw_t": 3.5, "shift_p": 0.001, "own_net_a_day_held": 0.001}
    al = {"alpha": 0.001, "t": 2.5}
    assert T.verdict(good, {"nw_t": 0.3}, 0.001, al)[1] == "PASS"
    assert T.verdict(good, {"nw_t": 2.4}, 0.001, al)[1] == "FAILED"
    assert T.verdict({**good, "nw_t": 2.0}, {"nw_t": 0.3}, 0.001, al)[1] == "NEAR-MISS (rule 19)"
