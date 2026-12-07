import numpy as np
import pandas as pd

from tracks.main import boomscan_study as BS


def _path(prices, start="2024-03-05 09:30"):
    t = pd.date_range(start, periods=len(prices), freq="1min").to_numpy("datetime64[ns]")
    c = np.array(prices, float)
    return t, c.copy(), c * 1.001, c * 0.999, c


def test_path_inputs_use_only_bars_before_the_checkpoint():
    t, o, h, l, c = _path([10.0] * 10 + [11.0] + [50.0] * 20)
    x = BS.path_inputs(t, o, h, l, c, 10.0, 9.0, pd.Timestamp("2024-03-05 09:41"), pd.Timestamp("2024-03-05 09:30"))
    assert abs(x["r_open"] - 0.1) < 1e-12 and abs(x["gap"] - (10 / 9 - 1)) < 1e-12 and x["mins"] == 11
    assert x["up_touched"] == 1.0 and x["dn_touched"] == 0.0           # high 11.011 >= 10.8, the 50s never seen
    assert BS.path_inputs(t, o, h, l, c, 10.0, 9.0, pd.Timestamp("2024-03-05 09:33"),
                          pd.Timestamp("2024-03-05 09:30")) is None    # fewer than 5 bars


def test_short_exit_barriers_and_ambiguous():
    t, o, h, l, c = _path([10.0, 10.0, 9.0, 9.1])
    h[3] = 9.1
    e, x = BS.short_exit(o, h, l, c, 1)
    assert e == 10.0 and abs(x - 9.2) < 1e-12                             # -8% target touched at bar 2 (low 8.991)
    o2, h2, l2, c2 = (np.array([10.0, 10.0]),) * 4
    h2, l2 = np.array([11.0, 11.0]), np.array([9.0, 9.0])
    assert np.isnan(BS.short_exit(o2, h2, l2, c2, 0)[1])


def test_rule_picks_time_order_cap_and_once_per_stock():
    day = pd.DataFrame({"symbol": ["A", "B", "A", "C", "D", "E"],
                        "c_t": pd.to_datetime(["2024-03-05 09:40"] * 2 + ["2024-03-05 09:50"] * 4),
                        "pred": [0.5, 0.1, 0.9, 0.3, 0.4, 0.2]})
    p = BS.rule_picks(day, cut=0.15)
    assert list(p["symbol"]) == ["A", "D", "C"]                          # A at 9:40, then 9:50 by prediction, A once
    assert BS.control_picks(day, 2, np.random.default_rng(0))["symbol"].nunique() == 2
