"""Morning starter (core/kick.py): which workflows are due, on synthetic clocks (no network)."""
from datetime import date, datetime, timezone

from core import kick


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def test_due_starts_each_job_once_inside_its_window():
    mon = utc(2026, 10, 26, 13, 25)                      # 9:25am ET
    assert kick.due(mon, {}, set()) == ["listen.yml", "nx3-live.yml", "chr-live.yml", "day1-live.yml", "watch.yml", "scouts.yml", "dashboard.yml"]
    runs = {"listen.yml": [utc(2026, 10, 26, 8, 0)], "nx3-live.yml": [utc(2026, 10, 26, 13, 16)],
            "watch.yml": [utc(2026, 10, 23, 13, 20)], "scouts.yml": [utc(2026, 10, 26, 7, 0)]}
    assert kick.due(mon, runs, set()) == ["chr-live.yml", "day1-live.yml", "watch.yml", "scouts.yml", "dashboard.yml"]   # Friday's and pre-start runs don't count
    assert kick.due(utc(2026, 10, 26, 7, 54), {}, set()) == []          # 3:54am ET, before listen's start
    assert kick.due(utc(2026, 10, 26, 7, 56), {}, set()) == ["listen.yml"]
    assert kick.due(utc(2026, 10, 26, 20, 0), {}, set()) == ["listen.yml", "dashboard.yml"]   # 4pm ET: only listen's window left
    assert kick.due(utc(2026, 10, 27, 0, 0), {}, set()) == []           # 8pm ET


def test_no_starts_on_weekends_or_closures():
    assert kick.due(utc(2026, 10, 24, 14, 0), {}, set()) == []          # Saturday
    assert kick.due(utc(2026, 11, 26, 15, 0), {}, {date(2026, 11, 26)}) == []
    assert date(2026, 11, 26) in kick.holidays()                       # Thanksgiving is in the NYSE file


def test_dashboard_every_ten_minutes_in_market_hours_and_once_early_each_morning():
    mon = utc(2026, 10, 26, 15, 0)                       # 11am ET
    assert "dashboard.yml" not in kick.due(mon, {"dashboard.yml": [utc(2026, 10, 26, 14, 52)]}, set())
    assert "dashboard.yml" in kick.due(mon, {"dashboard.yml": [utc(2026, 10, 26, 14, 49)]}, set())
    assert "dashboard.yml" not in kick.due(utc(2026, 10, 26, 20, 46), {}, set())     # 4:46pm ET, settle is in
    assert kick.due(utc(2026, 10, 24, 9, 10), {}, set()) == ["dashboard.yml"]         # Saturday 5:10am ET
    assert kick.due(utc(2026, 10, 24, 14, 0), {}, set()) == []                        # Saturday market hours


def test_boom_short_and_n1_screen_are_started():
    from datetime import datetime as _dt
    from core import kick as K
    et = K.ET
    m = K.due(_dt(2026, 11, 10, 8, 45, tzinfo=et), {}, set())
    assert "boom-short.yml" in m
    e = K.due(_dt(2026, 11, 10, 17, 0, tzinfo=et), {"boom-short.yml": [_dt(2026, 11, 10, 8, 45, tzinfo=et)]}, set())
    assert "boom-short.yml" in e
    s = K.due(_dt(2026, 11, 14, 3, 20, tzinfo=et), {}, set())       # a Saturday
    assert "n1-screen.yml" in s and "boom-short.yml" not in s


def test_nightly_jobs_started_on_trading_nights_only():
    mon_night = utc(2026, 12, 1, 4, 52)                  # Mon 11:52pm ET (EST)
    assert kick.due(mon_night, {}, set()) == ["leads.yml", "registers.yml"]
    assert kick.due(utc(2026, 12, 1, 3, 40), {}, set()) == ["nx1-nightly.yml", "m4-daily.yml"]      # 10:40pm ET
    ran = {"nx1-nightly.yml": [utc(2026, 12, 1, 3, 21)]}
    assert kick.due(utc(2026, 12, 1, 3, 40), ran, set()) == ["m4-daily.yml"]
    assert kick.due(utc(2026, 12, 1, 3, 25), {}, set()) == ["nx1-nightly.yml"]     # 10:25pm ET
    assert kick.due(utc(2026, 12, 6, 4, 52), {}, set()) == []                        # Saturday night


def test_once_makes_one_pass_and_skips(monkeypatch):
    calls = []

    def fake_gh(*args):
        calls.append(args)
        return "[]"

    monkeypatch.setattr(kick, "gh", fake_gh)
    monkeypatch.setattr(kick, "due", lambda now, runs, closed: [wf for wf in runs])
    monkeypatch.setattr(kick.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("slept")))
    kick.main(["--repo", "o/r", "--once", "--skip", "dashboard.yml"])
    started = [c[2] for c in calls if c[:2] == ("workflow", "run")]
    assert "dashboard.yml" not in started and "boom-short.yml" in started and "nx3-live.yml" in started
    assert not any(c[:2] == ("run", "list") and "dashboard.yml" in c for c in calls)


def test_borrow_log_before_the_open_and_lab_at_night():
    pre = utc(2026, 12, 23, 13, 20)                      # Wed 8:20am ET
    assert "borrow-log.yml" in kick.due(pre, {}, set())
    assert "borrow-log.yml" not in kick.due(pre, {"borrow-log.yml": [utc(2026, 12, 23, 13, 16)]}, set())
    late = {"borrow-log.yml": [utc(2026, 12, 22, 21, 40)]}   # yesterday's late cron run doesn't count
    assert "borrow-log.yml" in kick.due(pre, late, set())
    assert "borrow-log.yml" not in kick.due(utc(2026, 12, 23, 14, 30), {}, set())     # the market is open
    assert "lab.yml" in kick.due(utc(2026, 12, 24, 4, 5), {}, set())                  # Wed 11:05pm ET
    assert "lab.yml" not in kick.due(utc(2026, 12, 27, 4, 5), {}, set())              # Saturday night
