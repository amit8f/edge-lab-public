"""FEDTLT1's paper book on synthetic prices and clocks (no network)."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core import kick
from core.ledger import Ledger
from dashboard import build as DB
from tracks.main import fedtlt_live as L
from tracks.main import flows as F
from tracks.main.longterm import screen_fedtlt1 as S

CLOSED = kick.holidays() | {date(2025, 12, 25), date(2025, 11, 27)}


def prices(end="2027-05-28"):
    days = [d for d in pd.bdate_range("2025-11-03", end) if d.date() not in CLOSED]
    return pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.008, len(days)))), index=pd.DatetimeIndex(days))


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def go(tmp, now, px=None, dates=None):
    L.run(tmp, now=now, get=lambda n: prices() if px is None else px, closed=CLOSED, dates=dates)
    return json.loads((tmp / "fedtlt" / "summary.json").read_text())


def every_evening(tmp, end, px=None):
    for d in pd.bdate_range("2027-01-04", end):
        s = go(tmp, utc(d.year, d.month, d.day, 23, 0), px)
    return s


def test_listed_meetings_are_sessions_and_the_first_trade_is_right():
    m = L.meetings()
    assert m == sorted(set(m)) and sum(d.year == 2027 for d in m) == 8
    plans = [L.plan(d, kick.holidays()) for d in m]
    assert [str(plans[0][k].date()) for k in ("log", "buy", "sell")] == ["2027-01-20", "2027-01-25", "2027-01-28"]
    assert all(len(p["held"]) == 4 for p in plans)


def test_same_trades_as_the_history_code(tmp_path):
    px = prices()
    s = every_evening(tmp_path, "2027-05-28")
    r = px.pct_change().fillna(0.0).rename("bond").to_frame()
    ev = S.events(pd.DatetimeIndex(L.meetings()), r.index)
    df, _ = F.measure(r, ev, S.COST, hold=S.HOLD)
    assert s["closed"] == len(df) == 3 and s["missed"] == 0
    assert [t["net"] for t in s["trades"]] == pytest.approx(list(df["net"]), abs=1e-12)
    assert [t["buy"] for t in s["trades"]] == [str(d.date()) for d in df["buy"]]
    w = F.windows(r, S.COST, S.HOLD)["bond"].shift(S.HOLD)                          # the control: windows ending in the 252 sessions to the buy
    b = px.index.get_loc(pd.Timestamp("2027-04-26"))
    assert s["trades"][2]["control"] == pytest.approx(w.iloc[b - 252 + S.HOLD:b + 1].mean(), abs=1e-12)


def test_plan_hold_settle_once(tmp_path):
    s = go(tmp_path, utc(2027, 1, 19, 23, 0))
    assert s["next"] == {"meeting": "2027-01-27", "status": "waiting"}
    assert go(tmp_path, utc(2027, 1, 20, 23, 0))["next"]["status"] == "planned"
    s = go(tmp_path, utc(2027, 1, 26, 23, 0))
    assert s["open"] == 1 and s["unrealized"] != 0 and s["closed"] == 0
    s = go(tmp_path, utc(2027, 1, 28, 23, 0))
    assert s["open"] == 0 and s["closed"] == 1 and s["next"]["meeting"] == "2027-03-17"
    led = Ledger(tmp_path / "fedtlt" / "ledger")
    go(tmp_path, utc(2027, 1, 28, 23, 30))
    assert len(led.entries()) == 2 and not led.verify()


def test_late_plan_or_missing_close_is_missed(tmp_path):
    s = go(tmp_path / "late", utc(2027, 1, 25, 21, 1))                             # a minute after the buying close
    assert s["next"]["status"] == "missed" and s["open"] == 0
    assert "Missed" in note(tmp_path / "late")
    assert go(tmp_path / "late", utc(2027, 1, 28, 23, 0))["missed"] == 1
    px = prices().drop(pd.Timestamp("2027-01-26"))
    go(tmp_path / "gap", utc(2027, 1, 22, 23, 0), px)
    s = go(tmp_path / "gap", utc(2027, 1, 28, 23, 0), px)
    assert s["closed"] == 0 and s["missed"] == 1


def test_stops_20_percent_below_its_peak(tmp_path):
    px = prices()
    px["2027-01-27":] *= 0.7
    s = every_evening(tmp_path, "2027-03-31", px)
    assert s["stopped"] and s["closed"] == 1 and "Stopped" in note(tmp_path)


def test_asks_for_new_dates_after_saving_the_day(tmp_path):
    with pytest.raises(RuntimeError, match="fed_meetings.txt"):
        go(tmp_path, utc(2027, 1, 20, 23, 0), dates=[pd.Timestamp("2027-01-27")])
    assert json.loads((tmp_path / "fedtlt" / "summary.json").read_text())["next"]["status"] == "planned"


def note(tmp):
    st = tmp / "st"
    st.mkdir(exist_ok=True)
    if not (st / "state-rebal1").exists():
        (st / "state-rebal1").symlink_to(tmp)
    return DB.fedtlt_book(st)[0]["note"]


def test_dashboard(tmp_path):
    assert DB.fedtlt_book(tmp_path) == []
    go(tmp_path, utc(2027, 1, 5, 23, 0))
    assert "Waiting" in note(tmp_path)
    go(tmp_path, utc(2027, 1, 22, 23, 0))
    assert "Buys TLT" in note(tmp_path)
    go(tmp_path, utc(2027, 1, 26, 23, 0))
    assert "Holding TLT" in note(tmp_path)
    go(tmp_path, utc(2027, 1, 28, 23, 0))
    b = DB.fedtlt_book(tmp_path / "st")[0]
    assert b["closed"] == 1 and b["target"] == 48 and "any three days" in b["note"]
