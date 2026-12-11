import numpy as np
import pandas as pd

from tracks.news import nx1_study as N
from tracks.news import nx3early_study as E


def _ses():
    cal = pd.DataFrame({"date": pd.to_datetime(["2024-03-04", "2024-03-05", "2024-03-06"]),
                        "open": ["09:30"] * 3, "close": ["16:00"] * 3})
    return E.S.sessions(cal)


def _rows(items):
    base = {"lm_neg": 0, "lm_pos": 1, "fb_pos": 0.5, "fb_neg": 0.1, "fb_neu": 0.4, "head_len": 10.0}
    return pd.DataFrame([dict(base, id=i, symbol=s, t=pd.Timestamp(t), **{f"f_{k}": 0 for k in N.FLAGS})
                         for i, (s, t) in enumerate(items)])


def test_early_events_tau_and_headlines_up_to_tau():
    rows = _rows([("A", "2024-03-04 18:00"), ("A", "2024-03-05 03:00"), ("A", "2024-03-05 07:00"),
                  ("B", "2024-03-05 08:10"), ("B", "2024-03-05 08:10:30"), ("B", "2024-03-05 09:00"),
                  ("C", "2024-03-05 09:27"), ("D", "2024-03-05 10:00")])
    e = E.early_events(rows, _ses()).set_index("symbol")
    assert set(e.index) == {"A", "B"}                       # C first at 9:27 (after 9:25), D in session
    assert e.loc["A", "tau"] == pd.Timestamp("2024-03-05 04:01") and e.loc["A", "n_articles"] == 2
    assert e.loc["B", "tau"] == pd.Timestamp("2024-03-05 08:11") and e.loc["B", "n_articles"] == 2
    assert (e["time_bucket"] == 0).all()


def test_early_events_night_floor_moves_tau_back_to_the_evening():
    rows = _rows([("A", "2024-03-04 22:30"), ("B", "2024-03-05 03:00"), ("C", "2024-03-04 18:00")])
    day = pd.Timedelta(hours=-3)                                # 21:00 ET the evening before
    e = E.early_events(rows, _ses(), day).set_index("symbol")
    assert e.loc["A", "tau"] == pd.Timestamp("2024-03-04 22:31") and e.loc["B", "tau"] == pd.Timestamp("2024-03-05 03:01")
    assert e.loc["C", "tau"] == pd.Timestamp("2024-03-04 21:01")  # a pre-night headline waits for the night open
    d = E.early_events(rows, _ses()).set_index("symbol")        # the registered rule is unchanged
    assert d.loc["A", "tau"] == pd.Timestamp("2024-03-05 04:01")


def test_px_at_take_and_first_tight():
    b = pd.DataFrame({"t": pd.to_datetime(["2024-03-05 08:00", "2024-03-05 08:05"]), "c": [10.0, 11.0]})
    assert E.px_at(b, pd.Timestamp("2024-03-05 08:06")) == 11.0 and E.px_at(b, pd.Timestamp("2024-03-05 08:05")) == 10.0
    assert np.isnan(E.px_at(b, pd.Timestamp("2024-03-05 08:00")))
    day = pd.DataFrame({"symbol": list("ABCDEFG"), "t": pd.to_datetime(["2024-03-05 08:00"] * 7),
                        "e": [2.0, 1.5, 1.2, 1.1, 0.5, -3.0, -0.2]})
    p = E.take(day, cut=1.0)
    assert list(p["symbol"]) == ["A", "B", "C", "F"] and list(p["side"]) == [1, 1, 1, -1]
    q = [{"t": "x", "bp": 9.0, "ap": 10.0}, {"t": "y", "bp": 9.99, "ap": 10.01}]
    assert E.first_tight(q, 1) == ("y", 10.01, (10.01 - 9.99) / 2 / 10.0)
    assert E.first_tight(q, -1)[1] == 9.99 and E.first_tight(q[:1], 1) is None


def test_report_diff_counts_no_trade_days():
    days = pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=10))
    m = pd.DataFrame({"book": ["early"] * 5 + ["nx3"] * 5, "symbol": list("ABCDE") * 2,
                      "d": list(days[:5]) * 2, "side": 1, "net": [0.02] * 5 + [0.01] * 5,
                      "mins_before_open": 60.0})
    r = E.report(m, days)
    assert r["early"]["trades"] == 5 and abs(r["early_minus_nx3"]["mean"] - 500 * 0.01 * 5 / 10 / 5000) < 1e-12
    assert r["early_minus_nx3"]["days"] == 10 and r["share_early_picks_also_nx3"] == 1.0
