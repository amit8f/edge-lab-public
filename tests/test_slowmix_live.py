"""SLOWMIX1's paper book on synthetic prices and clocks (no network)."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core import kick
from core.ledger import Ledger
from dashboard import build as DB
from tracks.main import slowmix_live as L
from tracks.main.longterm import screen_slowmix as S

CLOSED = kick.holidays() | {date(2025, 12, 25), date(2026, 1, 1)}


def prices(end="2027-04-30", seed=3):
    days = [d for d in pd.bdate_range("2025-12-01", end) if d.date() not in CLOSED]
    rng = np.random.default_rng(seed)
    x = np.c_[rng.normal(3e-4, 0.008, (len(days), 4)), np.full(len(days), 1.5e-4)]
    return pd.DataFrame(100 * np.exp(np.cumsum(x, axis=0)), index=pd.DatetimeIndex(days), columns=L.ASSETS + [L.CASH])


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def go(tmp, now, px=None):
    L.run(tmp, now=now, get=lambda n: prices() if px is None else px, closed=CLOSED)
    return json.loads((tmp / "slowmix" / "summary.json").read_text())


def every_evening(tmp, end, px=None):
    for d in pd.bdate_range("2026-12-29", end):
        s = go(tmp, utc(d.year, d.month, d.day, 23, 0), px)
    return s


def test_starts_with_january_and_buys_at_its_first_close(tmp_path):
    assert "trend" not in go(tmp_path, utc(2026, 12, 30, 23, 0))
    s = go(tmp_path, utc(2026, 12, 31, 23, 0))
    assert s["trend"]["month"] == "2027-01" and s["trend"]["status"] == "picked" and s["trend"]["buy"] == "2027-01-04"
    assert s["value"] == 5000 and "as_of" not in s
    px = prices()
    s = go(tmp_path, utc(2027, 1, 4, 23, 0))                                     # first session: T-bills only
    d = px.index.get_loc(pd.Timestamp("2027-01-04"))
    assert s["value"] == pytest.approx(5000 * px["BIL"].iloc[d] / px["BIL"].iloc[d - 1])


@pytest.mark.parametrize("seed", [3, 7])
def test_same_value_as_the_history_code(tmp_path, seed):
    px = prices(seed=seed)
    s = every_evening(tmp_path, "2027-04-30", px)
    r = px.pct_change().dropna().rename(columns={v: k for k, v in S.FUNDS.items()})
    sched, a, b = S.schedule(r[list(S.FUNDS)], r["BIL"], "book")
    eq, _ = S.simulate(r[list(S.FUNDS)], r["BIL"], sched, a, b)
    assert str(eq.index[0].date()) == "2027-01-04" and s["months"] == 4
    assert s["value"] == pytest.approx(5000 * eq.iloc[-1], rel=1e-9)
    assert s["value"] == pytest.approx(s["settled_value"])


def test_choices_are_logged_once_and_never_change(tmp_path):
    every_evening(tmp_path, "2027-02-10")
    led = Ledger(tmp_path / "slowmix" / "ledger")
    n = len(led.entries())
    assert n == 4                                                                # two trends, one month end, one month
    go(tmp_path, utc(2027, 2, 10, 23, 30))
    assert len(led.entries()) == n and not led.verify()


def test_late_choices_are_missed_and_sit_in_tbills(tmp_path):
    s = go(tmp_path, utc(2027, 1, 4, 21, 1))                                     # a minute after the first close
    assert s["trend"]["status"] == "missed"
    s = go(tmp_path, utc(2027, 1, 29, 23, 0))
    assert s["month_end"]["status"] == "missed" and s["months"] == 1
    px = prices()
    a, b = px["BIL"][:"2026-12-31"].iloc[-1], px["BIL"][:"2027-01-29"].iloc[-1]
    assert s["value"] == pytest.approx(5000 * b / a)


def test_stops_after_a_30_percent_fall(tmp_path):
    px = prices()
    px.loc["2027-01-06":, L.ASSETS] *= 0.2
    s = every_evening(tmp_path, "2027-02-26", px)
    assert s["stopped"] and s["months"] == 1 and s["trend"]["month"] == "2027-01"      # no February
    assert s["value"] == pytest.approx(s["settled_value"], rel=0.01)                              # sold, in T-bills
    assert "Stopped" in DB_note(tmp_path)


def DB_note(tmp):
    st = tmp / "st"
    st.mkdir(exist_ok=True)
    if not (st / "state-rebal1").exists():
        (st / "state-rebal1").symlink_to(tmp)
    return DB.slowmix_book(st)[0]["note"]


def test_dashboard(tmp_path):
    assert DB.slowmix_book(tmp_path) == []
    go(tmp_path, utc(2026, 12, 30, 23, 0))
    assert "Starts" in DB_note(tmp_path)
    every_evening(tmp_path, "2027-01-29")
    b = DB.slowmix_book(tmp_path / "st")[0]
    assert b["closed"] == 1 and b["target"] == 36 and b["unit"] == "months" and "Just holding the S&P 500" in b["note"]
