"""STACK1's paper book on synthetic prices and clocks (no network)."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core import kick
from core.ledger import Ledger
from dashboard import build as DB
from tracks.main import stack1_live as L
from tracks.main.longterm import screen_stack1 as S
from tracks.main.longterm.screen_slowmix import simulate

CLOSED = kick.holidays() | {date(2025, 12, 25)}


def prices(end="2027-04-30", seed=5):
    days = [d for d in pd.bdate_range("2026-11-20", end) if d.date() not in CLOSED]
    rng = np.random.default_rng(seed)
    spy, tlt, bil = rng.normal(4e-4, 0.008, len(days)), rng.normal(0, 0.007, len(days)), np.full(len(days), 1.5e-4)
    return pd.DataFrame(100 * np.cumprod(1 + np.c_[2 * spy - bil, spy, tlt, bil], axis=0), index=pd.DatetimeIndex(days), columns=L.COLS + [L.CASH])


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def go(tmp, now, px=None):
    L.run(tmp, now=now, get=lambda n: prices() if px is None else px, closed=CLOSED)
    return json.loads((tmp / "stack1" / "summary.json").read_text())


def every_evening(tmp, end, px=None, begin="2026-12-29"):
    for d in pd.bdate_range(begin, end):
        s = go(tmp, utc(d.year, d.month, d.day, 23, 0), px)
    return s


def test_starts_at_the_first_close_still_ahead():
    day = lambda *a: str(L.start_day(utc(*a), CLOSED).date())
    assert day(2026, 12, 25, 12) == day(2027, 1, 4, 20, 59) == "2027-01-04"
    assert day(2027, 1, 4, 21, 1) == "2027-01-05"
    assert day(2027, 1, 15, 21, 1) == "2027-01-19"                               # over a weekend and a holiday


def test_first_days_value(tmp_path):
    s = go(tmp_path, utc(2026, 12, 30, 23, 0))
    assert s["start"] == "2027-01-04" and s["value"] == 5000 and "as_of" not in s
    s = go(tmp_path, utc(2027, 1, 4, 23, 0))
    assert s["value"] == s["hold_value"] == 5000 and s["as_of"] == "2027-01-04"
    px, s = prices(), go(tmp_path, utc(2027, 1, 5, 23, 0))
    r = px.loc["2027-01-05"] / px.loc["2027-01-04"] - 1
    assert s["value"] == pytest.approx(5000 * (1 - 0.0001) * (1 + 0.5 * r["SSO"] + 0.5 * r["BIL"]))
    assert s["hold_value"] == pytest.approx(5000 * (1 + r["SPY"]))


@pytest.mark.parametrize("seed", [5, 9])
def test_same_value_as_the_history_code(tmp_path, seed):
    px = prices(seed=seed)
    s = every_evening(tmp_path, "2027-04-30", px)
    r = px.pct_change().fillna(0.0).rename(columns={"SSO": "lev", "SPY": "stock", "TLT": "bond"})
    sched, _, b = S.schedule(r)
    i = px.index.get_loc(pd.Timestamp("2027-01-04")) + 1
    eq, _ = simulate(r[S.COLS], r["BIL"], {k: v for k, v in sched.items() if k > i} | {i: L.BASE}, i, b)
    assert b == len(px) - 1 and s["months"] == 4
    assert s["value"] == pytest.approx(5000 * eq.iloc[-1], rel=1e-9) and s["value"] == pytest.approx(s["settled_value"])


def test_choices_are_logged_once(tmp_path):
    every_evening(tmp_path, "2027-02-10")
    led = Ledger(tmp_path / "stack1" / "ledger")
    n = len(led.entries())
    assert n == 3                                                                # the start, one pick, one month
    go(tmp_path, utc(2027, 2, 10, 23, 30))
    assert len(led.entries()) == n and not led.verify()


def test_a_late_pick_leaves_the_half_in_tbills(tmp_path):
    every_evening(tmp_path, "2027-01-15")
    s = go(tmp_path, utc(2027, 1, 29, 23, 0))
    assert s["pick"]["status"] == "missed" and s["months"] == 1
    r = prices().pct_change().fillna(0.0)
    i, b = (r.index.get_loc(pd.Timestamp(d)) for d in ("2027-01-05", "2027-01-29"))
    assert s["value"] == pytest.approx(5000 * simulate(r[L.COLS], r["BIL"], {i: L.BASE}, i, b)[0].iloc[-1])


def test_starting_after_a_months_buy_day_skips_that_month(tmp_path):
    s = every_evening(tmp_path, "2027-02-26", begin="2027-01-25")
    months = Ledger(tmp_path / "stack1" / "ledger").entries()
    assert s["start"] == "2027-01-26" and s["months"] == 2 and s["pick"]["month"] == "2027-02"
    assert [json.loads((tmp_path / "stack1" / "ledger" / e["file"]).read_text())["status"] for e in months if e["kind"] == "stack_pick"] == ["missed", "picked"]


def test_stops_15_percent_behind_the_sp500(tmp_path):
    px = prices()
    px.loc["2027-01-11":, "SSO"] *= 0.5
    s = every_evening(tmp_path, "2027-02-26", px)
    assert s["stopped"] and s["months"] == 1 and s["pick"]["month"] == "2027-01"
    assert s["value"] == pytest.approx(s["settled_value"], rel=0.005) and "Stopped" in note(tmp_path)      # sold, in T-bills


def note(tmp):
    st = tmp / "st"
    st.mkdir(exist_ok=True)
    if not (st / "state-rebal1").exists():
        (st / "state-rebal1").symlink_to(tmp)
    return DB.stack1_book(st)[0]["note"]


def test_dashboard(tmp_path):
    assert DB.stack1_book(tmp_path) == []
    go(tmp_path, utc(2026, 12, 30, 23, 0))
    assert "Starts" in note(tmp_path)
    every_evening(tmp_path, "2027-01-29")
    b = DB.stack1_book(tmp_path / "st")[0]
    assert b["closed"] == 1 and b["target"] == 48 and "month-end pick" in b["note"] and "Just holding" in b["note"]
