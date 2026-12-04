import json

import numpy as np
import pandas as pd

from tracks.main import boom_all as BA
from tracks.main import boomall_study as S


def _day(d, n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"d": pd.Timestamp(d), "symbol": [f"S{i:03d}" for i in range(n)], "score": rng.random(n),
                         "boom": rng.integers(0, 2, n)})


def test_choose_line_needs_ten_a_day_and_prefers_hit_rate():
    p = []
    for i, d in enumerate(pd.bdate_range("2020-01-01", periods=5)):
        g = _day(d, 600, i)
        t = S.top_share(g, 0.03)
        t = t.assign(q=t["score"].rank(ascending=False, method="first") / len(g))
        t["boom"] = (t["q"] <= 0.01).astype(int)        # only the top 1% move
        p.append(t)
    p = pd.concat(p, ignore_index=True)
    line, tab = S.choose_line(p)
    assert tab[0.01]["per_day"] == 6.0 and tab[0.01]["hit"] == 1.0
    # top 1% of 600 is 6 a day (< 10), so 1% is not allowed; 2% (12 a day) has the higher hit rate of the rest
    assert line == 0.02


def test_rank_sides_and_control():
    df = pd.DataFrame({"d": [pd.Timestamp("2021-01-04")] * 8, "symbol": list("ABCDEFGH"),
                       "d6": [-0.5, -0.4, -0.1, 0.0, 0.1, 0.2, 0.3, 0.6]})
    s = S.rank_sides(df, 3)
    assert list(s) == [-1, -1, -1, 0, 0, 1, 1, 1]
    s2 = S.rank_sides(df, 2)
    c = S.control_sides(df, s2)
    assert (c[s2 != 0] == 0).all() and (c == -1).sum() == 2 and (c == 1).sum() == 2


def test_boom_all_pick_line_and_choose():
    u = pd.DataFrame({"symbol": [f"S{i:03d}" for i in range(300)], "score": np.linspace(0, 1, 300)})
    p = BA.pick_line(u, 0.02)
    assert len(p) == 6 and p["symbol"].iloc[0] == "S299"
    assert BA.pick_line(u.head(50), 0.02).empty
    picks = pd.DataFrame({"symbol": list("ABCDEFGHIJ"), "d6": [-0.5, -0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4, 0.5]})
    sh, lg, cs, cl, blocked = BA.choose(picks, 3, 3, short_ok=set("BCDEFGHIJ"), seed=1)
    assert sh == ["B", "C", "D"] and blocked == ["A"]
    assert lg == ["J", "I", "H"]
    assert len(cs) == 3 and set(cs) <= {"E", "F", "G"} and cl == ["A"]


def test_boom_all_decide_waits_for_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(BA, "load_choice", lambda: None)      # the real choice file exists on main since 2026-12-04
    ses = {"date": pd.Timestamp("2026-12-07"), "open_t": pd.Timestamp("2026-12-07 09:30")}
    assert BA.decide(tmp_path, None, ses, pd.DataFrame(), {}, None, lambda: ses["date"], choice=None) is None


def test_boom_all_settle_both_sides(tmp_path):
    from core.ledger import Ledger
    led = Ledger(tmp_path / "ledger")
    rec = {"status": "decided", "picks": [{"symbol": s, "prev_c": 10.0, "dv20": 1e7} for s in "ABCD"],
           "shorts": ["A"], "longs": ["B"], "ctl_short": ["C"], "ctl_long": ["D"]}
    led.write_json("boomall_day", "2026-12-07", "days/2026-12-07.json", rec)

    def bars(sym, path):
        t = pd.date_range("2026-12-07 09:30", periods=len(path), freq="min")
        return pd.DataFrame({"t": t, "o": path, "h": path, "l": path, "c": path, "v": 1000.0})

    class Api:
        def minutes(self, names, start, end):
            up = [10, 10.2, 10.5, 10.4]
            return {s: bars(s, up) for s in names}

    cal = pd.DataFrame({"date": pd.to_datetime(["2026-12-04", "2026-12-07", "2026-12-08"]),
                        "open": ["09:30"] * 3, "close": ["16:00"] * 3})
    BA.settle(tmp_path, Api(), cal, now=pd.Timestamp("2026-12-08 12:00"))
    out = json.loads((tmp_path / "ledger" / "settle" / "2026-12-07.json").read_text())
    assert out["longs_mean"] > 0 > out["shorts_mean"]
    rep = BA.report(tmp_path)
    assert rep["longs"]["closed_trades"] == 1 and rep["shorts"]["closed_trades"] == 1


def test_d7_pm_move_and_market_row():
    from tracks.main import boomd7_study as D
    day = pd.Timestamp("2021-03-01")
    b = pd.DataFrame({"t": pd.to_datetime(["2021-03-01 08:00", "2021-03-01 09:10", "2021-03-01 09:20"]),
                      "c": [10.5, 11.0, 12.0]})
    assert np.isclose(D.pm_move(b, 10.0, day), 0.10)              # the 9:20 bar is after 9:14
    assert np.isnan(D.pm_move(None, 10.0, day)) and np.isnan(D.pm_move(b, np.nan, day))
    r = D.market_row("A", ["A", "B", "C", "D"], {"SPY": 0.01, "B": 0.02, "C": np.nan, "D": 0.04, "A": 0.5})
    assert r["spy_pm"] == 0.01 and np.isnan(r["qqq_pm"]) and np.isclose(r["rel_pm"], 0.03) and r["rel_n"] == 2
    assert set(D.MKT) <= set(D.d7_cols())
