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


def test_longens5_candidates_filter_and_books(tmp_path, monkeypatch):
    from tracks.news import longens5_live as LE
    monkeypatch.setattr(LE.M, "shas", lambda: {})
    models = {"ENS": Fixed(1.0)}                   # fires at effect >= cut, i.e. first input >= 1
    decisions = [dec(f"L{i}", 1.0 + i, i) for i in range(12)] + [dec("SSS", -3.0, 40), dec("WWW", 0.5, 41)]
    LE.close_day(tmp_path, decisions, pd.Timestamp("2026-12-04"), 1, models=models)
    rec = json.loads((tmp_path / "longens5/days/2026-12-04.json").read_text())
    assert [p["symbol"] for p in rec["picks"]] == [f"L{i}" for i in range(10)]
    assert len(rec["control"]) == 10 and len({c["symbol"] for c in rec["control"]}) == 10
    assert LE.close_day(tmp_path, decisions, pd.Timestamp("2026-12-04"), 1, models=models) is None
    assert LE.close_day(tmp_path, decisions, pd.Timestamp("2026-12-03"), 1, models=models) is None
    picks = [f"L{i}" for i in range(10)]
    hs = {s: 0.002 for s in picks} | {"L0": 0.01, "L2": 0.008}          # L0 and L2 too wide
    assert LE.chosen(picks, hs, 3) == ["L1", "L3", "L4"]
    t = pd.DataFrame({"symbol": picks + ["X", "Y"], "role": ["picks"] * 10 + ["control"] * 2,
                      "side": 1, "ret": 0.02, "price": 20.0, "days": 1})
    b = LE.book_pnls(t, picks, ["X", "Y"], hs | {"X": 0.001, "Y": 0.02})
    assert b["chosen_B"] == ["L1", "L3", "L4", "L5", "L6"] and b["chosen_control"] == ["X"]
    assert b["C"] > b["B"] > 0 and np.isclose(b["A"], b["C"] * 3 / 5)


def test_longens5_funnel_and_audit(tmp_path):
    from core.ledger import Ledger
    from tracks.news import longens5_live as LE
    rec = {"picks": [{"symbol": s, "e": 1.0, "rank": i} for i, s in enumerate(["A", "B", "C", "D"])],
           "control": [{"symbol": "X", "rank": 0}]}
    t = pd.DataFrame({"symbol": ["A", "B", "C", "X"], "role": ["picks"] * 3 + ["control"]})
    qd = {"A": {"hs": 0.01, "age_s": 1.0}, "B": {"hs": 0.002, "age_s": 3.0}, "X": {"hs": 0.001, "age_s": 0.5}}
    pnl = {"A": 12.0, "chosen_A": ["B", "C"], "chosen_B": ["B", "C"], "chosen_control": ["X"]}
    f = LE.funnel(rec, t, qd, pnl)
    by = {(r["role"], r["symbol"]): r for r in f}
    assert not by[("picks", "A")]["eligible"] and by[("picks", "C")]["eligible"]      # A too wide; C no quote = eligible
    assert not by[("picks", "D")]["settled"] and by[("picks", "B")]["rank"] == 1
    assert by[("picks", "B")]["chosen_A"] and by[("control", "X")]["chosen_B"]
    led = Ledger(tmp_path)
    for day, usd in (("2026-12-04", 12.0), ("2026-12-07", 0.0), ("2026-12-08", -4.0)):
        led.write_json("longens5_settle", day, f"longens5/settled/{day}.json",
                       {"day": day, "pnl": dict(pnl, A=usd), "funnel": f, "trades": []})
    a = LE.audit(tmp_path)
    assert a["days"] == 3 and np.isclose(a["quote_coverage"], 2 / 3) and np.isclose(a["skipped_share"], 0.5)
    assert a["chosen_A_ranks"] == {"1": 3, "2": 3} and np.isclose(a["A_usd"], 8.0)
    assert a["A_day_t_all_days"] is not None and a["history"]["own_t"] == 1.85
