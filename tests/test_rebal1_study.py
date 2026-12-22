"""REBAL1 on synthetic prices (no network)."""
import numpy as np
import pandas as pd

from tracks.main import rebal1_study as S


def frame(seed=0, start="2000-01-03", end="2020-12-31", bump=0.0):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.normal(0.0002, 0.008, (len(days), 2)), index=days, columns=["stock", "bond"])
    if bump:                                       # push the lagging asset up over the last five sessions
        for e in S.events(r).itertuples():
            r.iloc[e.b + 1:e.b + 6, r.columns.get_loc(e.asset)] += bump
    return r


def test_window_is_the_last_five_sessions_and_the_signal_comes_first():
    r = frame()
    ev = S.events(r)
    per = r.index.to_period("M")
    for e in ev.itertuples():
        ix = np.flatnonzero(per == pd.Period(e.month))
        assert e.sell == r.index[ix[-1]] and e.b == ix[-1] - 5 and e.signal < e.buy
    short = frame(start="2021-01-01", end="2021-03-31")
    short = short.drop(short.index[(short.index.month == 2)][3:5])        # an 18-session February
    e = S.events(short).iloc[0]
    assert e["month"] == "2021-02" and e["signal"] < e["buy"]


def test_lagging_asset_is_chosen_from_the_signal_days_only():
    r = frame()
    ev = S.events(r)
    r2 = r.copy()
    for e in ev.itertuples():                      # anything after the signal must not change the choice
        r2.loc[(r2.index > e.signal) & (r2.index <= e.sell), "stock"] = 0.03
    assert (S.events(r2)["asset"] == ev["asset"]).all()
    e = ev.iloc[7]
    m = r[(r.index.to_period("M") == pd.Period(e["month"])) & (r.index <= e["signal"])]
    assert e["asset"] == np.log1p(m).sum().idxmin()


def test_net_is_the_five_day_return_less_cost():
    r = frame()
    ev = S.events(r)
    df, _ = S.measure(r, ev)
    e = df.iloc[3]
    want = (1 + r[e["asset"]].iloc[e["b"] + 1:e["b"] + 6]).prod() - 1 - S.COST
    assert abs(e["net"] - want) < 1e-12


def test_planted_effect_is_found_and_noise_is_not():
    good = frame(bump=0.003)
    df, p = S.measure(good, S.events(good), np.random.default_rng(1))
    s = {**S.summarize(df), "placebo_p": p, "ci95": S.year_ci(df, np.random.default_rng(1))}
    assert s["nw_t"] > 3 and p < 0.01 and s["ci95"][0] > 0
    assert S.verdict({**s, "n": 383}, 0.001) == "PASS"
    assert S.verdict({**s, "n": 383}, -0.001) != "PASS" and S.verdict({**s, "nw_t": 1.0}, 0.001) == "FAIL"
    noise = frame(seed=5)
    df, p = S.measure(noise, S.events(noise), np.random.default_rng(1))
    assert abs(S.summarize(df)["nw_t"]) < 3 and p > 0.01


def test_bond_return_signs_carry_and_holidays():
    days = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])
    y = pd.Series([4.0, 4.1, 4.0, 4.0], index=days[[0, 1, 2, 4]])         # no yield on Friday the 5th
    r = S.bond_returns(y, days)
    assert -0.0140 < r.iloc[0] < -0.0125 and r.iloc[1] > 0.0125           # +/-0.1 point on a 20-year bond
    assert abs(r.iloc[2] - 0.04 / 365) < 1e-9 and abs(r.iloc[3] - 0.04 * 3 / 365) < 1e-9
