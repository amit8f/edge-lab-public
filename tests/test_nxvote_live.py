import json

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.news import nx3_study as S
from tracks.news import nxvote_live as VL


class Fixed:
    """Effect read from the first input column, scaled per voter."""

    def __init__(self, scale, cut=2.0):
        self.scale, self.cut = scale, cut

    def effect(self, X):
        return X[:, 0] * self.scale * self.cut


def dec(sym, x0, minute, etb=True):
    inputs = {k: 0.0 for k in S.INPUTS}
    inputs[S.INPUTS[0]] = x0
    return {"symbol": sym, "t": f"2026-11-25 10:{minute:02d}:00", "status": "decided", "etb": etb, "inputs": inputs,
            "prev_c": 20.0, "dv20": 1e7}


def test_only_unanimous_events_trade(tmp_path, monkeypatch):
    models = {"LGBM": Fixed(1.0), "MLP": Fixed(1.0), "ENS": Fixed(1.0), "RFR": Fixed(0.5)}
    monkeypatch.setattr(VL.M, "shas", lambda: {})
    decisions = [dec("AAA", 2.5, 1), dec("BBB", 1.5, 2), dec("CCC", -3.0, 3), dec("DDD", -3.0, 4, etb=False),
                 dec("EEE", 0.0, 5), dec("FFF", 0.1, 6)]
    VL.close_day(tmp_path, decisions, pd.Timestamp("2026-11-25"), 1, models=models)
    rec = json.loads((tmp_path / "nxvote/days/2026-11-25.json").read_text())
    got = {(p["symbol"], p["side"]) for p in rec["picks"]}
    assert got == {("AAA", 1), ("CCC", -1)}          # BBB: RFR at 0.75 does not fire; DDD: hard to borrow
    a = [p for p in rec["picks"] if p["symbol"] == "AAA"][0]
    assert np.isclose(a["conf"], (2.5 * 3 + 1.25) / 4)
    assert len(rec["control"]) == 2
    assert VL.close_day(tmp_path, decisions, pd.Timestamp("2026-11-25"), 1, models=models) is None


def test_before_first_day(tmp_path):
    assert VL.close_day(tmp_path, [], pd.Timestamp("2026-11-24"), 1, models={}) is None


def test_enshi_takes_only_high_confidence_ensemble_events(tmp_path, monkeypatch):
    from tracks.news import enshi_live as EH
    monkeypatch.setattr(EH.M, "shas", lambda: {})
    models = {"ENS": Fixed(1.0)}                   # ENS effect / ENS cut = first input
    decisions = [dec("AAA", 1.6, 1), dec("BBB", 1.2, 2), dec("CCC", -2.0, 3), dec("DDD", -2.0, 4, etb=False),
                 dec("EEE", 1.5, 5), dec("FFF", 3.0, 6), dec("GGG", 2.0, 7)]
    EH.close_day(tmp_path, decisions, pd.Timestamp("2026-12-02"), 1, models=models)
    rec = json.loads((tmp_path / "enshi/days/2026-12-02.json").read_text())
    got = [(p["symbol"], p["side"]) for p in rec["picks"]]
    assert got == [("AAA", 1), ("CCC", -1), ("EEE", 1), ("FFF", 1)]   # BBB < 1.5; DDD hard to borrow; GGG: 4th long
    assert len(rec["control"]) == 4
    assert EH.close_day(tmp_path, decisions, pd.Timestamp("2026-12-02"), 1, models=models) is None
    assert EH.close_day(tmp_path, decisions, pd.Timestamp("2026-12-01"), 1, models=models) is None


def test_longens5_takes_first_five_longs_and_books(tmp_path, monkeypatch):
    from tracks.news import longens5_live as LE
    monkeypatch.setattr(LE.M, "shas", lambda: {})
    models = {"ENS": Fixed(1.0)}                   # fires at effect >= cut, i.e. first input >= 1
    decisions = [dec(f"L{i}", 1.0 + i, i) for i in range(7)] + [dec("SSS", -3.0, 30), dec("WWW", 0.5, 31)]
    LE.close_day(tmp_path, decisions, pd.Timestamp("2026-12-04"), 1, models=models)
    rec = json.loads((tmp_path / "longens5/days/2026-12-04.json").read_text())
    assert [p["symbol"] for p in rec["picks"]] == ["L0", "L1", "L2", "L3", "L4"]
    assert all(p["side"] == 1 for p in rec["picks"] + rec["control"]) and len(rec["control"]) == 5
    assert LE.close_day(tmp_path, decisions, pd.Timestamp("2026-12-04"), 1, models=models) is None
    assert LE.close_day(tmp_path, decisions, pd.Timestamp("2026-12-03"), 1, models=models) is None
    t = pd.DataFrame({"symbol": ["L0", "L1", "L2", "L3", "L4", "X"], "role": ["picks"] * 5 + ["control"],
                      "side": 1, "ret": 0.02, "price": 20.0, "days": 1})
    b = LE.book_pnls(t, ["L0", "L1", "L2"])
    one500 = 500 * LE.net_at(t.head(1), 500).iloc[0]
    assert np.isclose(b["A"], 3 * one500) and np.isclose(b["C"], 5 * one500)
    assert b["B"] < b["C"] and b["control_B"] > 0
