import numpy as np
import pandas as pd

from tracks.news import nx3_exit_study as E


def bars(day, prices):
    t0 = pd.Timestamp(day) + pd.Timedelta(hours=9, minutes=30)
    return pd.DataFrame({"t": [t0 + pd.Timedelta(minutes=i) for i in range(len(prices))],
                         "o": prices, "h": [p * 1.01 for p in prices], "l": [p * 0.99 for p in prices], "c": prices})


def test_exit_prices_reads_each_exit_from_the_right_bar():
    b0 = bars("2024-03-01", [10.0 + 0.01 * i for i in range(390)])
    b1 = bars("2024-03-04", [12.0] * 389 + [13.0])
    px = E.exit_prices(b0, b1, pd.Timestamp("2024-03-01 09:31"))
    assert px["entry"] == 10.01
    assert abs(px["t15"] - (10.0 + 0.01 * 15)) < 1e-9       # last bar before 9:31 + 15 min is 9:45
    assert abs(px["close"] - (10.0 + 0.01 * 389)) < 1e-9
    assert px["next_open"] == 12.0 and px["next_close"] == 13.0


def test_exit_prices_drops_late_entries_and_splits():
    b0 = bars("2024-03-01", [10.0] * 390)
    assert E.exit_prices(b0, bars("2024-03-04", [10.0] * 390), pd.Timestamp("2024-03-01 18:00")) is None
    assert E.exit_prices(b0, bars("2024-03-04", [2.0] * 390), pd.Timestamp("2024-03-01 09:30")) is None


def test_same_day_exits_pay_no_overnight_borrow():
    px = {"entry": 10.0, "t15": 10.0, "t30": 10.0, "t60": 10.0, "close": 10.0, "next_open": 10.0, "next_close": 10.0}
    n = E.nets(px, -1, 10.0)
    assert n["t15"] == n["close"] and n["next_open"] == n["next_close"] and n["next_close"] < n["close"]


def test_holm_needs_both_gain_and_lower_bound():
    rng = np.random.default_rng(0)
    res = {"good": (0.002, rng.normal(0.002, 0.0005, 2000)), "tiny": (0.0003, rng.normal(0.0003, 0.0001, 2000)),
           "bad": (-0.001, rng.normal(-0.001, 0.0005, 2000))}
    h = E.holm(res)
    assert h["good"]["passes"] and not h["tiny"]["passes"] and not h["bad"]["passes"]
    assert h["good"]["level"] == E.ALPHA / 3


def test_boot_days_resamples_whole_days():
    d = np.repeat(np.arange(50), 3)
    x = np.where(d % 2 == 0, 1.0, -1.0)
    draws = E.boot_days(x, d, n=500)
    assert abs(draws.mean()) < 0.2 and draws.std() > 0
