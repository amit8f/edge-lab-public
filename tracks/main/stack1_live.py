"""STACK1 paper book (research/prereg/STACK1.md, Amendment 1): half in SSO (twice the S&P 500's daily move), half in T-bills,
and REBAL1's month-end pick on the T-bill half, against just holding SPY. $5,000 start, compounded, valued by the history
study's own code. Ledger only: nothing is sent anywhere.

    python -m tracks.main.stack1_live --state state
"""
import argparse
import json
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.bars import fetch_daily_bars, to_frames
from core.env import alpaca_headers
from core.kick import holidays
from core.ledger import Ledger
from tracks.main.longterm.screen_slowmix import simulate
from tracks.main.rebal1_live import ET, finished, pick as laggard, plan
from tracks.main.slowmix_live import START_USD, fall

COLS, CASH = ["SSO", "SPY", "TLT"], "BIL"
FIRST_DAY, VERDICT_AT, STOP_BEHIND, HISTORY = "2027-01-04", 48, 0.85, "2026-11-20"
BASE = np.array([0.5, 0.0, 0.0])


# ---------- pure helpers (tested) ----------

def start_day(now, closed):
    """The first session from FIRST_DAY on whose close is still ahead."""
    et = now.astimezone(ET)
    day = max(pd.Timestamp(et.date()) + pd.Timedelta(days=int(et.time() >= dtime(16, 0))), pd.Timestamp(FIRST_DAY))
    return next(d for d in pd.bdate_range(day, periods=10) if d.date() not in closed)


def schedule(px, start, picks, months, closed):
    """{row: weights held from the close before it}. A month whose pick was missed keeps the T-bill half; a stopped book is all T-bills."""
    at = {d: i for i, d in enumerate(px.index)}
    out = {at[start] + 1: BASE}
    for m in sorted(picks):
        p, pl = picks[m], plan(m, closed)
        if p["status"] == "picked" and pl["buy"] in at:
            out[at[pl["buy"]] + 1] = np.array([0.5] + [0.5 * (p["asset"] == s) for s in COLS[1:]])
        if pl["sell"] in at and pl["sell"] > start:
            out[at[pl["sell"]] + 1] = BASE * (not months.get(m, {}).get("stopped", False))
    return out


def value(px, start, picks, months, closed):
    """(book, just holding SPY): dollar value after each close from the start close on."""
    if start not in px.index:
        return None, None
    r, i = px.pct_change().fillna(0.0), px.index.get_loc(start)
    one = pd.Series([1.0], index=[start])
    eq = one
    if i + 1 < len(px):
        eq = pd.concat([one, simulate(r[COLS], r[CASH], schedule(px, start, picks, months, closed), i + 1, len(px) - 1)[0]])
    return START_USD * eq, START_USD * px["SPY"].iloc[i:] / px["SPY"].iloc[i]


def summary(start, picks, months, book, hold):
    out = {"start": start, "months": len(months), "verdict_at": VERDICT_AT, "start_usd": START_USD, "value": START_USD, "hold_value": START_USD,
           "largest_fall": 0.0, "hold_largest_fall": 0.0, "settled_value": months[max(months)]["value"] if months else START_USD,
           "stopped": any(m["stopped"] for m in months.values())}
    if book is not None:
        out |= {"value": float(book.iloc[-1]), "hold_value": float(hold.iloc[-1]), "largest_fall": fall(book), "hold_largest_fall": fall(hold),
                "as_of": str(book.index[-1].date())}
    if picks:
        out["pick"] = picks[max(picks)]
    return out


# ---------- job ----------

def fetch(now):
    f = to_frames(fetch_daily_bars(COLS + [CASH], HISTORY, (now - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ"), "all", alpaca_headers()))
    return pd.concat([f[s]["c"].rename(s) for s in COLS + [CASH]], axis=1).dropna()


def run(state, now=None, get=fetch, closed=None):
    now = now or datetime.now(timezone.utc)
    closed = holidays() if closed is None else closed
    root = Path(state) / "stack1"
    led = Ledger(root / "ledger")
    load = lambda kind: {e["date"]: json.loads((led.root / e["file"]).read_text()) for e in led.entries() if e["kind"] == kind}
    starts, picks, months = load("stack_start"), load("stack_pick"), load("stack_month")
    if not starts:
        d = str(start_day(now, closed).date())
        starts[d] = {"start": d, "size_usd": START_USD, "holds": "half SSO, half BIL"}
        led.write_json("stack_start", d, "start.json", starts[d])
        print(f"[stack1] starts at the close of {d}")
    start = pd.Timestamp(min(starts))
    px = finished(get(now), now)
    last = px.index[-1]
    for p in pd.period_range(start, pd.Period(now.astimezone(ET).strftime("%Y-%m"), "M"), freq="M"):
        m, pl = str(p), plan(p, closed)
        if any(x["stopped"] for x in months.values()):
            break
        if m not in picks and last >= pl["signal"]:
            got = laggard(px[["SPY", "TLT"]], m, pl)
            ok = got and pl["buy"] > start and now < datetime.combine(pl["buy"].date(), dtime(16, 0), ET)
            picks[m] = {"month": m, "status": "picked" if ok else "missed", "buy": str(pl["buy"].date()), "sell": str(pl["sell"].date()), **(got or {})}
            led.write_json("stack_pick", m, f"picks/{m}.json", picks[m])
            print(f"[stack1] {m}: {picks[m]['status']} {picks[m].get('asset')}")
        if m not in months and last >= pl["sell"] > start:
            book, hold = (float(x[x.index <= pl["sell"]].iloc[-1]) for x in value(px, start, picks, months, closed))
            months[m] = {"month": m, "value": book, "hold_value": hold, "stopped": book < STOP_BEHIND * hold}
            led.write_json("stack_month", m, f"months/{m}.json", months[m])
            print(f"[stack1] {m}: ${book:.2f}, holding SPY ${hold:.2f}")
    probs = led.verify()
    if probs:
        raise RuntimeError(f"ledger problems: {probs[:3]}")
    tmp = root / "summary.tmp"
    tmp.write_text(json.dumps(summary(str(start.date()), picks, months, *value(px, start, picks, months, closed)), indent=1))
    tmp.replace(root / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    run(ap.parse_args().state)


if __name__ == "__main__":
    main()
