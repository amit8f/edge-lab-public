import numpy as np
import pandas as pd

from tracks.news import enshi_study as S


def _eff():
    d = pd.Timestamp("2024-03-01")
    t = pd.date_range("2024-03-01 09:31", periods=8, freq="min")
    return pd.DataFrame({"symbol": list("ABCDEFGH"), "d": d, "t": t,
                         "ret": [0.02, -0.01, 0.03, 0.01, -0.02, 0.0, 0.01, -0.01], "price": 20.0, "days": 1,
                         "e_ENS": [1.6, 1.2, 2.0, -1.7, -0.5, 0.2, 1.9, 1.55],
                         "e_XGB": [0.5, 1.6, 1.6, -2.0, -1.6, 0.0, 0.0, 0.0]})


def test_bar_keeps_only_confident_fired_events_in_time_order():
    days, picks = S.book(_eff(), "e_ENS", 1)
    # fired: A B C D G H; bar 1.5 drops B; longs in time order A C G (H is the 4th, over the cap); short D
    assert sorted(picks["symbol"]) == ["A", "C", "D", "G"]
    assert days["n"].tolist() == [4] and np.isfinite(days["pmc"]).all()


def test_verdict_needs_own_net_positive():
    days = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=30), "pmc": np.r_[np.full(29, 0.01), 0.02]})
    lose = pd.DataFrame({"net": [-0.001, -0.002]})
    win = pd.DataFrame({"net": [0.003, 0.001]})
    assert not S.verdict(days, lose)["passes"]
    assert S.verdict(days, win)["passes"]


def test_report_drops_holdout_and_compares():
    e = _eff()
    late = e.assign(d=pd.Timestamp("2025-10-02"), t=e["t"] + pd.Timedelta(days=580))
    rep = S.report(pd.concat([e, late], ignore_index=True))
    assert rep["last_day"] == "2024-03-01"
    assert rep["reported"]["share_of_ens_hi_picks_also_nx3_hi"] is not None
