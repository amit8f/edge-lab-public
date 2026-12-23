"""BOOM-SURPRISE forward list (tracks/main/boom_surp.py, BOOMSURP.md Amendment 1): synthetic data, no network."""
import json

import numpy as np
import pandas as pd
import pytest

from dashboard import build as DB
from tests import test_boom_short as TB
from tracks.main import boom1_study as B
from tracks.main import boom_short as BS
from tracks.main import boom_surp as SU
from tracks.main import boomsurp_study as S

CAL = pd.DataFrame({"date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28"]), "open": "09:30",
                    "close": ["16:00", "13:00", "16:00"]})
MAN = {"sha256": {"surprise.cbm": "x"}}


class _M:
    """Scores the calmest stocks highest."""
    def predict_proba(self, X):
        s = -X[:, B.INPUTS.index("atr14")]
        return np.column_stack([1 - s, s])


def _u(n=120):
    u = pd.DataFrame({c: np.random.default_rng(1).random(n) for c in B.INPUTS})
    return u.assign(symbol=[f"S{i:03d}" for i in range(n)], score=np.arange(n) / n, atr14=np.linspace(0.02, 0.10, n),
                    pre_news=0.0, pre_lm_net=np.nan)


def _ses(day="2026-12-24"):
    d = pd.Timestamp(day)
    return {"date": d, "open_t": d + pd.Timedelta(hours=9, minutes=30)}


def test_lists_break_ties_by_symbol_and_random_is_seeded():
    u = _u()
    a = SU.lists(u, np.zeros(len(u)), 7)
    assert a["surprise"] == [f"S{i:03d}" for i in range(20)] and a["boom1"][0] == "S119"
    assert a["random"] == SU.lists(u.iloc[::-1], np.zeros(len(u)), 7)["random"] and len(set(a["random"])) == 20


def test_list_matches_the_study_rule_on_the_same_day():
    u = _u()
    s = np.random.default_rng(3).random(len(u)).round(1)
    study = S.top_picks(u.assign(d=pd.Timestamp("2025-01-02")), s)
    assert SU.lists(u, s, 1)["surprise"] == list(study["symbol"])


def test_late_or_small_day_is_not_a_list(tmp_path):
    ses = _ses()
    r = SU.decide(tmp_path, ses, _u(), lambda: ses["date"] + pd.Timedelta(hours=9, minutes=36), (MAN, _M()))
    assert r["status"] == "missed"
    ses = _ses("2026-12-28")
    assert SU.decide(tmp_path, ses, _u(99), lambda: ses["open_t"], (MAN, _M()))["status"] == "too few stocks"


class _Bars:
    def __init__(self, first_empty=False):
        self.empty = first_empty

    def daily(self, symbols, first, last):
        assert first == last
        if self.empty:
            return pd.DataFrame({"symbol": [], "date": pd.to_datetime([]), "o": [], "h": [], "l": [], "c": [], "v": []})
        # every stock trades 10% above its open; the first one listed has no trades that day
        return pd.DataFrame({"symbol": symbols, "date": last, "o": 10.0, "h": 11.0, "l": 9.9, "c": 10.5,
                             "v": [0.0] + [100.0] * (len(symbols) - 1)})


def test_settle_needs_a_move_twice_the_usual_range_and_waits_for_bars(tmp_path):
    ses = _ses()
    rec = SU.decide(tmp_path, ses, _u(), lambda: ses["open_t"], (MAN, _M()))
    late = ses["date"] + pd.Timedelta(hours=14)
    f = tmp_path / "ledger" / "settle" / "2026-12-24.json"
    SU.settle(tmp_path, _Bars(), CAL, now=ses["date"] + pd.Timedelta(hours=13, minutes=10))
    SU.settle(tmp_path, _Bars(first_empty=True), CAL, now=late)
    assert not f.exists()
    SU.settle(tmp_path, _Bars(), CAL, now=late)
    out = json.loads(f.read_text())
    assert out["no_bar"] == [sorted(rec["stocks"])[0]]
    for s, m in out["moves"].items():
        assert m["boom"] and m["surprise"] == (m["up"] >= 2 * rec["stocks"][s]["atr14"])
    # the model lists the calmest stocks (range under 5%: 10% is a surprise), the fake BOOM1 the wildest (it isn't)
    assert out["rate"]["surprise"] == 1.0 and out["rate"]["boom1"] == 0.0
    rep = SU.report(tmp_path)
    assert rep["days"] == 1 and rep["rate"]["surprise"] == 1.0
    SU.settle(tmp_path, _Bars(), CAL, now=late)                       # settled once


def _morning(tmp_path, monkeypatch, frozen):
    syms = [f"S{i:03d}" for i in range(120)]
    daily = pd.concat([TB._daily(s, n=330, seed=i) for i, s in enumerate(syms)] + [TB._daily("SPY", n=330, seed=999, px=400)],
                      ignore_index=True)
    today = pd.bdate_range("2025-01-02", periods=330)[-1] + pd.offsets.BDay(1)
    monkeypatch.setattr(BS, "load_frozen", lambda: ({"cut": -0.2, "sha256": {}}, TB._M1(), TB._M2(), syms))
    monkeypatch.setattr(SU, "load_frozen", frozen)
    BS.run(tmp_path, api=TB._Api(daily), clock=lambda: today + pd.Timedelta(hours=9, minutes=28), sleep=lambda s: None)
    return f"{today:%Y-%m-%d}.json"


def test_the_morning_job_logs_the_list_beside_boom_short(tmp_path, monkeypatch):
    f = _morning(tmp_path, monkeypatch, lambda: (MAN, _M()))
    rec = json.loads((tmp_path / "boomsurp" / "ledger" / "days" / f).read_text())
    bs = json.loads((tmp_path / "boomshort" / "ledger" / "days" / f).read_text())
    assert rec["status"] == "decided" and len(rec["lists"]["surprise"]) == 20
    assert sorted(rec["lists"]["boom1"]) == sorted(p["symbol"] for p in bs["picks"])


@pytest.mark.parametrize("err", [ValueError, SystemExit])
def test_a_broken_list_never_stops_the_other_books(tmp_path, monkeypatch, err):
    def boom():
        raise err("no model")
    f = _morning(tmp_path, monkeypatch, boom)
    assert json.loads((tmp_path / "boomshort" / "ledger" / "days" / f).read_text())["status"] == "decided"
    assert not (tmp_path / "boomsurp" / "ledger" / "days" / f).exists()


def test_boom_tab_shows_the_list(tmp_path):
    root = tmp_path / "state-boomshort" / "boomsurp"
    ses = _ses()
    SU.decide(root, ses, _u(), lambda: ses["open_t"], (MAN, _M()))
    t = DB.boomsurp_tab(tmp_path)
    assert t["settled"] == 0 and t["rate"]["surprise"] is None and len(t["days"][0]["picks"]) == 20
    SU.settle(root, _Bars(), CAL, now=ses["date"] + pd.Timedelta(hours=14))
    t = DB.boomsurp_tab(tmp_path)
    assert t["settled"] == 1 and t["rate"]["surprise"] == 1.0 and t["days"][0]["picks"][1]["move"]["surprise"]
