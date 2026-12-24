"""QQQDAY1 paper book (research/prereg/QQQDAY1.md): SPYDAY1's day-trading rule on QQQ, replayed after each close from
one-minute bars with the study's own code. $5,000 start, compounded. Ledger only: nothing is sent anywhere.

    python -m tracks.main.qqqday_live --state state
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca
from core.bars import fetch_daily_bars, to_frames
from core.env import alpaca_headers
from core.ledger import Ledger
from tracks.main.rebal1_live import finished
from tracks.main.shortterm import screen_spyday as S

SYM, CASH = "QQQ", "BIL"
START_USD, FIRST_DAY, VERDICT_AT, STOP_FALL, CHECK_AT = 5000.0, pd.Timestamp("2027-01-04"), 1000, 0.20, 500
WARMUP_DAYS, GIVE_UP_DAYS = 35, 5       # calendar days: 14 sessions of range plus holidays; how long to wait for bars


def sessions(days):
    """{date: record} for every session in `days` that has its 14 earlier sessions."""
    tr, scored = S.trades(days)
    net = S.daily(tr, scored)
    gross = S.daily(tr, scored, cost=0.0)
    out = {}
    for d in scored:
        t = tr[tr["date"] == d]
        out[d] = {"date": str(d.date()), "status": "done", "net": float(net[d]), "gross": float(gross[d]),
                  "trades": [{"side": int(x.side), "minute": int(x.minute), "entry": float(x.entry), "exit": float(x.exit)}
                             for x in t.itertuples()]}
    return out


def stopped(recs):
    """Why the book has stopped, or None. recs: logged records in date order."""
    v = np.r_[1.0, np.cumprod([1 + r["net"] for r in recs])]
    if (1 - v / np.maximum.accumulate(v)).max() > STOP_FALL:
        return "more than 20% below its peak"
    if len(recs) >= CHECK_AT and np.mean([r["net"] for r in recs[:CHECK_AT]]) <= 0:
        return f"no profit after {CHECK_AT} sessions"
    return None


def summary(recs, px):
    """What the dashboard shows. px: total-return closes of QQQ and BIL."""
    v = np.r_[1.0, np.cumprod([1 + r["net"] for r in recs])]
    out = {"first_day": str(FIRST_DAY.date()), "verdict_at": VERDICT_AT, "sessions": len(recs), "start_usd": START_USD,
           "value": START_USD * float(v[-1]), "largest_fall": float((1 - v / np.maximum.accumulate(v)).max()),
           "trades": sum(len(r["trades"]) for r in recs), "missed": sum(r["status"] == "missed" for r in recs),
           "stopped": stopped(recs), "last": recs[-1] if recs else None}
    if recs:
        a, b = px[px.index < FIRST_DAY], px[px.index <= recs[-1]["date"]]
        out |= {"hold": float(b[SYM].iloc[-1] / a[SYM].iloc[-1] - 1), "tbills": float(b[CASH].iloc[-1] / a[CASH].iloc[-1] - 1)}
    return out


# ---------- job ----------

def fetch(start, now):
    """(exchange calendar, regular-session minutes of QQQ) from `start` to now."""
    end = now.astimezone(timezone.utc).date()
    cal = alpaca.trading_calendar(start.date(), end)
    m = S.bars(SYM, alpaca_headers(), "1Min", "raw", f"{start.date()}T05:00:00Z", alpaca.sip_end(end, pd.Timestamp(now)))
    return list(zip(cal["date"], cal["close"])), m


def fetch_daily(now):
    f = to_frames(fetch_daily_bars([SYM, CASH], "2026-12-01", (now - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                   "all", alpaca_headers()))
    return pd.concat([f[s]["c"].rename(s) for s in (SYM, CASH)], axis=1).dropna()


def run(state, now=None, get=fetch, get_daily=fetch_daily):
    now = now or datetime.now(timezone.utc)
    root = Path(state) / "qqqday"
    led = Ledger(root / "ledger")
    recs = {pd.Timestamp(e["date"]): json.loads((led.root / e["file"]).read_text()) for e in led.entries() if e["kind"] == "qqqday_day"}
    in_order = lambda: [recs[d] for d in sorted(recs)]
    since = max(recs) if recs else FIRST_DAY
    cal, minutes = get(since - pd.Timedelta(days=WARMUP_DAYS), now)
    over = set(finished(pd.DataFrame(index=pd.DatetimeIndex([d for d, _ in cal])), now).index)
    cal = [(d, c) for d, c in cal if d in over]
    done = sessions(S.grid(minutes, cal)) if len(cal) > S.LOOK else {}
    for d, _ in cal:
        if d < FIRST_DAY or d in recs or stopped(in_order()):
            continue
        rec = done.get(d)
        if rec is None:
            if (pd.Timestamp(now).tz_localize(None) - d).days <= GIVE_UP_DAYS:
                print(f"[qqqday] {d.date()}: no bars yet")
                break                               # keep the log in date order; the next run tries again
            rec = {"date": str(d.date()), "status": "missed", "net": 0.0, "gross": 0.0, "trades": []}
        led.write_json("qqqday_day", rec["date"], f"days/{rec['date']}.json", rec)
        recs[d] = rec
        print(f"[qqqday] {rec['date']}: {rec['status']}, {len(rec['trades'])} trades, net {100 * rec['net']:+.3f}%")
    probs = led.verify()
    if probs:
        raise RuntimeError(f"ledger problems: {probs[:3]}")
    out = summary(in_order(), get_daily(now))
    tmp = root / "summary.tmp"
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(root / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    run(ap.parse_args().state)


if __name__ == "__main__":
    main()
