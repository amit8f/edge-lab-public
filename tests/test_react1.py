import numpy as np
import pandas as pd

from tracks.main import react1_study as R


def _daily(n=40):
    d = pd.bdate_range("2019-01-02", periods=n)
    c = np.full(n, 10.0)
    h, l = c * 1.01, c * 0.99
    h[30] = 11.0                         # +10% high vs prev close 10 -> event
    return pd.DataFrame({"symbol": "A", "date": d, "o": c, "h": h, "l": l, "c": c, "ac": c, "dv20": 1e7, "seg": 0})


def test_daily_events_finds_touch_and_skips_adjustment_days():
    u = _daily()
    e = R.daily_events(u)
    assert list(e["date"]) == [u["date"][30]] and e["main"].iloc[0] == 1
    u.loc[30, "ac"] = 5.0                # adjustment factor changes that day -> dropped
    assert R.daily_events(u).empty


def test_event_row_entry_after_delay_and_close():
    t0 = pd.Timestamp("2024-03-01 14:30", tz="UTC")          # 9:30 ET
    t = [t0 + pd.Timedelta(minutes=i) for i in range(390)]
    b = pd.DataFrame({"t": t, "o": 10.0, "h": 10.1, "l": 9.9, "c": 10.0, "v": 100.0})
    b.loc[60, "h"] = 10.9                # touch at 10:30 ET
    b.loc[66, "o"] = 10.7                # entry: bar starting 6 minutes after the touch bar
    b.loc[389, "c"] = 11.0               # 15:59 close
    spy = pd.DataFrame({"t": t, "c": 401.0})
    ev = {"symbol": "A", "date": pd.Timestamp("2024-03-01"), "prev_c": 10.0, "prev_dv": 1e7, "prev_ret": 0.01,
          "vol20": 0.02, "main": 1}
    r = R.event_row(b, ev, spy, 400.0)
    assert r["s"] == 1 and r["entry"] == 10.7 and r["close"] == 11.0 and abs(r["min_touch"] - 60) < 1e-9
    assert abs(r["spy_s"] - 0.0025) < 1e-12
    b.loc[60, "h"] = 10.0
    b.loc[340, "h"] = 10.9               # 15:10 touch -> too late
    assert R.event_row(b, ev, spy, 400.0) is None


def test_trade_rule_choice_and_control():
    f = pd.DataFrame({"date": pd.to_datetime(["2023-01-03"] * 4), "touch_t": range(4), "gross": [0.05, -0.05, 0.0, 0.01],
                      "cost_cont": 0.01, "cost_fade": 0.01})
    f["net_cont"], f["net_fade"] = f["gross"] - 0.01, -f["gross"] - 0.01
    t = R.trades(f, np.array([0.05, -0.05, 0.0, 0.0]), 0.0)
    assert list(t["side"]) == ["continue", "fade"] and np.allclose(t["net"], [0.04, 0.04])
    cut, rows = R.choose_cut(f, np.array([0.05, -0.05, 0.0, 0.0]), cuts=[0.0, 0.03], min_trades=2)
    assert cut == 0.03 and rows[1]["trades"] == 2
    d = R.daily_with_control(t, f)
    assert d["n"].iloc[0] == 2 and abs(d["net"].iloc[0] - 0.04) < 1e-12
