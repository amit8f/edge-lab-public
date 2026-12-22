"""REBAL1's paper book on synthetic prices and clocks (no network)."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from core import kick
from core.ledger import Ledger
from dashboard import build as DB
from tracks.main import rebal1_live as L
from tracks.main import rebal1_study as S

XMAS = {date(2026, 12, 25), date(2026, 11, 26), date(2027, 1, 1), date(2027, 1, 18)}


def prices(end="2027-02-26"):
    days = [d for d in pd.bdate_range("2025-10-01", end) if d.date() not in XMAS]
    rng = np.random.default_rng(3)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, (len(days), 2)), axis=0))
    return pd.DataFrame(px, index=pd.DatetimeIndex(days), columns=["SPY", "TLT"])


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def go(tmp, now, px=None):
    L.run(tmp, now=now, get=lambda n: prices() if px is None else px, closed=XMAS)
    return json.loads((tmp / "rebal1" / "summary.json").read_text())


def test_december_2026_dates():
    pl = L.plan("2026-12", kick.holidays())
    assert [str(pl[k].date()) for k in ("signal", "buy", "sell")] == ["2026-12-21", "2026-12-23", "2026-12-31"]


def test_a_day_counts_only_after_its_close():
    px = prices()
    assert L.finished(px, utc(2026, 12, 21, 21, 30)).index[-1] == pd.Timestamp("2026-12-18")     # 4:30pm ET
    assert L.finished(px, utc(2026, 12, 21, 22, 10)).index[-1] == pd.Timestamp("2026-12-21")     # 5:10pm ET


def test_same_choice_and_net_as_the_study():
    px = prices()
    r = px.pct_change().dropna().rename(columns={"SPY": "stock", "TLT": "bond"})
    ev = S.measure(r, S.events(r))[0].set_index("month")
    for m in ("2026-03", "2026-12", "2027-01"):
        pl = L.plan(m, XMAS)
        a = L.pick(px, pd.Period(m), pl)["asset"]
        assert {"SPY": "stock", "TLT": "bond"}[a] == ev.loc[m, "asset"]
        assert abs(L.settle(px, a, pl)["net"] - ev.loc[m, "net"]) < 1e-9


def test_pick_then_hold_then_settle_once(tmp_path):
    assert "next" not in go(tmp_path, utc(2026, 12, 21, 20, 0))                  # signal day not closed yet
    s = go(tmp_path, utc(2026, 12, 22, 23, 0))
    assert s["next"]["status"] == "picked" and s["open"] == 0 and s["closed"] == 0
    s = go(tmp_path, utc(2026, 12, 28, 23, 0))
    assert s["open"] == 1 and s["unrealized"] != 0
    s = go(tmp_path, utc(2026, 12, 31, 23, 0))
    assert s["closed"] == 1 and s["open"] == 0 and abs(s["realized"] - 5000 * s["mean_net"]) < 1e-9
    s2 = go(tmp_path, utc(2027, 1, 4, 23, 0))
    assert s2["closed"] == 1 and len(Ledger(tmp_path / "rebal1" / "ledger").entries()) == 2


def test_a_late_pick_is_missed_not_traded(tmp_path):
    s = go(tmp_path, utc(2026, 12, 23, 21, 1))                                   # one minute after the buy close
    assert s["next"]["status"] == "missed" and s["open"] == 0
    s = go(tmp_path, utc(2027, 1, 4, 23, 0))
    assert s["closed"] == 0 and s["missed"] == 1 and s["realized"] == 0


def test_an_unscheduled_closure_in_the_hold_is_missed(tmp_path):
    go(tmp_path, utc(2026, 12, 22, 23, 0))
    s = go(tmp_path, utc(2027, 1, 4, 23, 0), prices().drop(pd.Timestamp("2026-12-29")))
    assert s["closed"] == 0 and s["missed"] == 1


def test_stop_and_dashboard(tmp_path):
    assert L.stopped({"a": {"pnl_usd": 600.0}, "b": {"pnl_usd": -1001.0}}) and not L.stopped({"a": {"pnl_usd": -900.0}, "b": {}})
    assert DB.rebal1_book(tmp_path) == []
    st = tmp_path / "state-rebal1"
    go(st, utc(2026, 12, 22, 23, 0))
    b = DB.rebal1_book(tmp_path)[0]
    assert b["closed"] == 0 and b["target"] == 48 and "buys" in b["note"] and "2026-12-23" in b["note"]
    go(st, utc(2027, 1, 4, 23, 0))
    assert "Average trade" in DB.rebal1_book(tmp_path)[0]["note"]


def test_starter_runs_it_after_the_close():
    assert "rebal1-live.yml" in kick.due(utc(2026, 12, 22, 22, 10), {}, XMAS)
    assert "rebal1-live.yml" not in kick.due(utc(2026, 12, 25, 22, 10), {}, XMAS)
