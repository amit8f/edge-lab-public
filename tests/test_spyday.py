"""SPYDAY1's rule on synthetic minutes."""
import numpy as np
import pandas as pd
import pytest

from tracks.main.shortterm import screen_spyday as S


def flat(px=100.0, n=390):
    return {"o": np.full(n, px), "c": np.full(n, px), "v": np.ones(n), "vw": np.full(n, px)}


def moved(path):
    c = np.asarray(path, float)
    return {"o": np.r_[100.0, c[:-1]], "c": c, "v": np.ones(len(c)), "vw": c}


SIG = np.full(390, 0.005)


def test_rising_day_is_bought_a_minute_late_and_sold_at_the_close():
    d = moved(100 + np.arange(390) * 0.02)          # 10:00 price 100.58, above 100.5
    (side, a, b, at), = S.day_trades(d, 100.0, SIG)
    assert (side, at) == (1, 30)
    assert a == pytest.approx(d["o"][31]) and b == d["c"][-1]
    assert S.day_trades(d, 100.0, SIG, delay=0)[0][1] == pytest.approx(d["o"][30])


def test_falling_day_mirrors_it():
    (side, a, b, _), = S.day_trades(moved(100 - np.arange(390) * 0.02), 100.0, SIG)
    assert side == -1 and b < a


def test_quiet_day_has_no_trade_and_gap_widens_the_range():
    assert S.day_trades(flat(), 100.0, SIG) == []
    d = moved(100 + np.minimum(np.arange(390) * 0.02, 0.8))
    assert S.day_trades(d, 101.0, SIG) == []        # the upper line starts from yesterday's 101


def test_stop_at_the_line_then_the_other_side():
    up, down = 100 + np.arange(45) * 0.03, np.full(345, 98.0)
    t = S.day_trades(moved(np.r_[up, down]), 100.0, SIG)
    assert [x[0] for x in t] == [1, -1] and t[0][2] == t[1][1] == 98.0 and t[1][3] == 60


def test_no_check_after_1530_or_in_the_last_half_hour_of_a_short_day():
    late = np.r_[np.full(361, 100.0), np.full(29, 103.0)]
    assert S.day_trades(moved(late), 100.0, SIG) == []
    short = np.r_[np.full(181, 100.0), np.full(29, 103.0)]
    assert S.day_trades(moved(short), 100.0, SIG) == []


def make(n=20, seed=0):
    rng, idx = np.random.default_rng(seed), pd.bdate_range("2024-01-02", periods=n)
    return {d: moved(100 * np.exp(np.cumsum(rng.normal(0, 5e-4, 390)))) for d in idx}


def test_range_uses_only_earlier_sessions():
    days = make()
    a, sc = S.trades(days)
    keys = list(days)
    assert list(sc) == keys[S.LOOK:]
    days[keys[-1]] = flat(200.0)                    # changing the last day can't change the ones before
    b, _ = S.trades(days)
    pd.testing.assert_frame_equal(a[a["date"] < keys[-1]], b[b["date"] < keys[-1]])


def test_daily_net_costs_and_random_side():
    d = pd.bdate_range("2024-01-02", periods=2)
    tr = pd.DataFrame({"date": [d[0]], "side": [1], "entry": [100.0], "exit": [101.0], "minute": [30], "open": [100.0]})
    r = S.daily(tr, d)
    assert r.iloc[0] == pytest.approx(0.01 - 0.0001 * 2.01) and r.iloc[1] == 0
    assert S.daily(tr, d, 0.0, 0.0045).iloc[0] == pytest.approx(0.01 - 0.00009)
    assert abs(S.random_side(tr, d).iloc[0]) < 0.003


def test_grid_fills_gaps_and_drops_thin_days():
    d = pd.Timestamp("2024-01-02")
    m = [i for i in range(210) if i != 5]
    b = pd.DataFrame({"date": d, "m": m, "o": 1.0 * np.array(m), "c": np.array(m) + 0.5, "v": 1, "vw": 1.0})
    g = S.grid(b, [(d, "13:00")])[d]
    assert len(g["c"]) == 210 and g["c"][5] == 4.5 and g["o"][5] == 4.5 and g["v"][5] == 0
    assert S.grid(b[b["m"] < 100], [(d, "13:00")]) == {}


def test_tax():
    r = pd.Series([0.1, -0.1], index=pd.to_datetime(["2023-06-01", "2024-06-03"]))
    assert (1 + S.after_tax(r, True)) ** (2 / 252) == pytest.approx(1.075 * 0.9)
    assert (1 + S.after_tax(r[:1], False)) ** (1 / 252) == pytest.approx(1.075)


def noise(rng, n, k=0.0):
    """Random days whose first hour carries on by k a minute (0 = nothing to find)."""
    days = {}
    for d in pd.bdate_range("2019-01-02", periods=n):
        e = rng.normal(0, 5e-4, 390)
        e[60:] += k * np.sign(e[:60].sum())
        days[d] = moved(100 * np.exp(np.cumsum(e)))
    return S.trades(days)


def test_a_planted_trend_passes():
    rng = np.random.default_rng(1)
    f = pd.DataFrame(rng.normal(0, 0.02, (90, 6)), index=pd.period_range("2018-12", periods=90, freq="M"),
                     columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"])
    res = S.primary(*noise(rng, 1500, 2e-5), f.drop(columns="Mom"), f[["Mom"]])
    assert res["verdict"] == "PASS"


def test_random_prices_earn_nothing_before_costs():
    t = [S.nw(S.daily(*noise(np.random.default_rng(s), 300), 0.0))["t"] for s in range(100, 125)]
    assert abs(np.mean(t)) < 0.6                    # three standard errors of the mean of 25 t values
