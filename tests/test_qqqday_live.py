"""QQQDAY1's paper book on synthetic minutes and clocks (no network)."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core import kick
from core.ledger import Ledger
from dashboard import build as DB
from tracks.main import qqqday_live as L
from tracks.main.shortterm import screen_spyday as S

CLOSED = kick.holidays() | {date(2026, 12, 25)}
DAYS = [d for d in pd.bdate_range("2026-11-30", "2027-02-12") if d.date() not in CLOSED]


def minutes(seed=5):
    rng, px, out = np.random.default_rng(seed), 500.0, []
    for d in DAYS:
        c = px * np.exp(np.cumsum(rng.normal(0, 7e-4, 390)))
        out.append(pd.DataFrame({"date": d, "m": range(390), "o": np.r_[px, c[:-1]], "c": c, "v": 1000, "vw": c}))
        px = c[-1]
    return pd.concat(out, ignore_index=True)


ALL = minutes()


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def go(tmp, now, m=ALL):
    seen = lambda start, n: ([(d, "16:00") for d in DAYS if start <= d <= pd.Timestamp(n.date())],
                             m[(m["date"] >= start) & (m["date"] <= pd.Timestamp(n.date()))])
    px = pd.DataFrame({"QQQ": np.linspace(100, 110, len(DAYS)), "BIL": np.linspace(100, 101, len(DAYS))}, index=DAYS)
    L.run(tmp, now=now, get=seen, get_daily=lambda n: px)
    return json.loads((tmp / "qqqday" / "summary.json").read_text())


def test_starts_on_january_4_after_the_close(tmp_path):
    assert go(tmp_path, utc(2026, 12, 31, 23, 0))["sessions"] == 0
    assert go(tmp_path, utc(2027, 1, 4, 21, 30))["sessions"] == 0                # 4:30pm ET
    s = go(tmp_path, utc(2027, 1, 4, 22, 10))
    assert s["sessions"] == 1 and s["last"]["date"] == "2027-01-04"


def test_nightly_runs_match_the_study_on_the_whole_stretch(tmp_path):
    for d in [d for d in DAYS if d >= L.FIRST_DAY]:
        s = go(tmp_path, utc(d.year, d.month, d.day, 23, 0))
    tr, sc = S.trades(S.grid(ALL, [(d, "16:00") for d in DAYS]))
    r = S.daily(tr, sc)
    r = r[r.index >= L.FIRST_DAY]
    assert s["sessions"] == len(r) and s["trades"] == (tr["date"] >= L.FIRST_DAY).sum() > 5
    assert s["value"] == pytest.approx(5000 * (1 + r).prod())
    led = Ledger(tmp_path / "qqqday" / "ledger")
    go(tmp_path, utc(2027, 2, 12, 23, 30))
    assert len(led.entries()) == len(r) and not led.verify()


def test_a_skipped_night_is_caught_up(tmp_path):
    go(tmp_path, utc(2027, 1, 4, 23, 0))
    assert go(tmp_path, utc(2027, 1, 15, 23, 0))["sessions"] == 10


def test_missing_bars_wait_then_count_as_missed(tmp_path):
    hole = ALL[ALL["date"] != pd.Timestamp("2027-01-05")]
    assert go(tmp_path, utc(2027, 1, 7, 23, 0), hole)["sessions"] == 1
    s = go(tmp_path, utc(2027, 1, 12, 23, 0), hole)
    assert s["sessions"] == 7 and s["missed"] == 1


def test_stops():
    r = lambda x, n: [{"net": x}] * n
    assert L.stopped([]) is None and L.stopped(r(0.0001, 600)) is None
    assert "20%" in L.stopped(r(-0.03, 8)) and L.stopped(r(-0.03, 7)) is None
    assert "500" in L.stopped(r(-0.0001, 500)) and L.stopped(r(-0.0001, 499)) is None


def test_dashboard(tmp_path):
    assert DB.qqqday_book(tmp_path) == []
    st = tmp_path / "state-rebal1"
    go(st, utc(2026, 12, 31, 23, 0))
    assert "First session" in DB.qqqday_book(tmp_path)[0]["note"]
    go(st, utc(2027, 1, 6, 23, 0))
    b = DB.qqqday_book(tmp_path)[0]
    assert b["closed"] == 3 and b["unit"] == "sessions" and "Just holding QQQ" in b["note"]
