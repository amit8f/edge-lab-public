"""BONDFADE1 on synthetic prices (no network)."""
import numpy as np
import pandas as pd

from tracks.main import flows as F
from tracks.main import rebal1_study as R1
from tracks.main.longterm import screen_bondfade1 as B


def frame(seed=0, start="1993-10-04", end="2015-12-31"):
    days = pd.bdate_range(start, end)
    return pd.DataFrame(np.random.default_rng(seed).normal(0.0002, 0.008, (len(days), 2)), index=days, columns=["stock", "bond"])


def test_opens_at_the_last_close_of_months_stocks_won_and_holds_five_sessions():
    r = frame()
    ev, old = B.events(r), R1.events(r).set_index("month")
    assert set(ev["month"]) <= set(old.index[old["asset"] == "bond"]) and len(ev) > 100
    for e in ev.itertuples():
        m = r.index[r.index.to_period("M") == pd.Period(e.month)]
        assert e.open == m[-1] == r.index[e.b] and e.close == r.index[e.b + 5] and e.signal < e.open
        s = np.log1p(r.loc[m[:15]]).sum()
        assert s["stock"] > s["bond"]
    assert ev["close"].max() <= r.index[-1]


def test_later_prices_cannot_change_which_months_trade():
    r = frame()
    ev = B.events(r)
    r2 = r.copy()
    for e in ev.itertuples():
        r2.loc[(r2.index > e.signal) & (r2.index <= e.open), "bond"] = 0.02
    assert list(B.events(r2)["month"]) == list(ev["month"])


def test_a_short_earns_minus_the_bonds_return_less_cost():
    r = frame()
    df, _ = B.measure_short(r, B.events(r))
    e = df.iloc[9]
    bond = (1 + r["bond"].iloc[e["b"] + 1:e["b"] + 6]).prod() - 1
    assert abs(e["net"] - (-bond - B.COST)) < 1e-12
    w = -F.windows(r, 0.0)["bond"] - B.COST
    assert abs(e["excess"] - (e["net"] - w[r.index.year == e["year"]].mean())) < 1e-12


def test_planted_fall_is_found_and_noise_or_a_rise_is_not():
    for bump, found in ((-0.004, True), (0.0, False), (0.004, False)):
        r = frame(3)
        ev = B.events(r)
        for b in ev["b"]:
            r.iloc[b + 1:b + 6, 1] += bump
        ev = B.events(r)
        df, p = B.measure_short(r, ev, np.random.default_rng(1))
        s = {**F.summarize(df), "placebo_p": p, "ci95": F.year_ci(df, np.random.default_rng(1))}
        assert (p < 0.01) == found
        assert (F.verdict(s, 0.001, 100) == "PASS") == found


def test_the_years_the_source_never_saw_must_agree():
    good = {"n": 220, "mean_excess": 0.005, "own_mean_net": 0.004, "nw_t": 3.5, "placebo_p": 0.001, "ci95": [0.001, 0.009]}
    assert B.judge(good, good, 0.002) == "PASS"
    assert B.judge(good, {**good, "mean_excess": -0.001}, 0.002) == "FAILED"
    assert B.judge(good, {**good, "own_mean_net": -0.001}, 0.002) == "FAILED"
    assert B.judge({**good, "nw_t": 2.0}, good, 0.002).startswith("NEAR-MISS")
