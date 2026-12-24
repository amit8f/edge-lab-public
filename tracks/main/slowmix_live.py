"""SLOWMIX1 paper book (research/prereg/SLOWMIX1.md, Amendment 1): SPY, EFA, TLT and GLD in quarters, each only while its
last 12 months beat T-bills, and the whole book in REBAL1's pick over each month's last five sessions. $5,000 start,
compounded, valued by the history study's own code. Ledger only: nothing is sent anywhere.

    python -m tracks.main.slowmix_live --state state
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
from tracks.main.longterm.screen_slowmix import FUNDS, simulate
from tracks.main.rebal1_live import ET, finished, pick as laggard, plan

ASSETS, CASH = list(FUNDS.values()), "BIL"
START_USD, FIRST_MONTH, VERDICT_AT, STOP_FALL = 5000.0, "2027-01", 36, 0.30
HISTORY = "2025-12-01"                  # 12 full months before the first signal


# ---------- pure helpers (tested) ----------

def trend(px, month):
    """{fund: 0 or 1}: did its 12 calendar months up to the month's start beat T-bills? None if a month is missing."""
    per, m = px.index.to_period("M"), pd.Period(month, "M")
    a, b = px[per == m - 13], px[per == m - 1]
    if a.empty or b.empty:
        return None
    r = b.iloc[-1] / a.iloc[-1] - 1
    return {s: int(r[s] > r[CASH]) for s in ASSETS}


def schedule(px, trends, ends, closed):
    """{row: weights held from the close before it} from the logged choices. A part whose choice was missed holds T-bills."""
    out, at = {}, {d: i for i, d in enumerate(px.index)}
    for m in sorted(trends):
        pl = plan(m, closed)
        first, buy = at.get(pl["sessions"][0]), at.get(pl["buy"])
        if first is None:
            continue
        t, e = trends[m], ends.get(m)
        out[first] = np.zeros(len(ASSETS))
        if t["status"] == "picked":
            out[first + 1] = np.array([t["on"][s] for s in ASSETS]) / len(ASSETS)
        if buy is not None:
            one = e and e["status"] == "picked"
            out[buy + 1] = np.array([float(one and s == e["asset"]) for s in ASSETS])
        if pl["sell"] in at:
            out[at[pl["sell"]] + 1] = np.zeros(len(ASSETS))
    return out


def value(px, trends, ends, closed):
    """(book, just holding SPY): dollar value after each close since the start, from the first month's first session."""
    r = px.pct_change().fillna(0.0)
    first = int(np.searchsorted(px.index, plan(FIRST_MONTH, closed)["sessions"][0]))
    if first >= len(px):
        return None, None
    eq, _ = simulate(r[ASSETS], r[CASH], schedule(px, trends, ends, closed), first, len(px) - 1)
    return START_USD * eq, START_USD * (1 + r["SPY"].iloc[first:]).cumprod()


def fall(eq):
    v = np.r_[START_USD, np.asarray(eq, float)]
    return float((1 - v / np.maximum.accumulate(v)).max())


def summary(trends, ends, months, book, hold):
    out = {"first_month": FIRST_MONTH, "months": len(months), "verdict_at": VERDICT_AT, "start_usd": START_USD, "value": START_USD,
           "hold_value": START_USD, "largest_fall": 0.0, "hold_largest_fall": 0.0, "settled_value": START_USD,
           "stopped": any(m["stopped"] for m in months.values())}
    if months:
        out["settled_value"] = months[max(months)]["value"]
    if book is not None:
        out |= {"value": float(book.iloc[-1]), "hold_value": float(hold.iloc[-1]), "largest_fall": fall(book),
                "hold_largest_fall": fall(hold), "as_of": str(book.index[-1].date())}
    if trends:
        out["trend"] = trends[max(trends)]
    if ends:
        out["month_end"] = ends[max(ends)]
    return out


# ---------- job ----------

def fetch(now):
    f = to_frames(fetch_daily_bars(ASSETS + [CASH], HISTORY, (now - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                   "all", alpaca_headers()))
    return pd.concat([f[s]["c"].rename(s) for s in ASSETS + [CASH]], axis=1).dropna()


def run(state, now=None, get=fetch, closed=None):
    now = now or datetime.now(timezone.utc)
    closed = holidays() if closed is None else closed
    root = Path(state) / "slowmix"
    led = Ledger(root / "ledger")
    load = lambda kind: {e["date"]: json.loads((led.root / e["file"]).read_text()) for e in led.entries() if e["kind"] == kind}
    trends, ends, months = load("slowmix_trend"), load("slowmix_end"), load("slowmix_month")
    px = finished(get(now), now)
    last = px.index[-1]
    in_time = lambda day: now < datetime.combine(day.date(), dtime(16, 0), ET)
    # a month's trend choice is known at the close before it starts, so look one month ahead
    for p in pd.period_range(FIRST_MONTH, pd.Period(now.astimezone(ET).strftime("%Y-%m"), "M") + 1, freq="M"):
        m, pl, before = str(p), plan(p, closed), plan(p - 1, closed)["sessions"][-1]
        if any(x["stopped"] for x in months.values()):
            break
        if m not in trends and last >= before:
            on = trend(px, m) if before in px.index else None
            ok = on is not None and in_time(pl["sessions"][0])
            trends[m] = {"month": m, "status": "picked" if ok else "missed", "on": on, "buy": str(pl["sessions"][0].date())}
            led.write_json("slowmix_trend", m, f"trend/{m}.json", trends[m])
            print(f"[slowmix] {m}: trend {trends[m]['status']} {on}")
        if m not in ends and last >= pl["signal"]:
            got = laggard(px[["SPY", "TLT"]], m, pl)
            ends[m] = {"month": m, "status": "picked" if got and in_time(pl["buy"]) else "missed", "buy": str(pl["buy"].date()),
                       "sell": str(pl["sell"].date()), **(got or {})}
            led.write_json("slowmix_end", m, f"end/{m}.json", ends[m])
            print(f"[slowmix] {m}: month end {ends[m]['status']} {ends[m].get('asset')}")
        if m not in months and last >= pl["sell"]:
            book, hold = (x[x.index <= pl["sell"]] for x in value(px, trends, ends, closed))
            months[m] = {"month": m, "value": float(book.iloc[-1]), "hold_value": float(hold.iloc[-1]),
                         "assets": {s: float(px[s][px.index <= pl["sell"]].iloc[-1] / px[s][px.index <= before].iloc[-1] - 1)
                                    for s in ASSETS + [CASH]},
                         "stopped": fall(book) > STOP_FALL}
            led.write_json("slowmix_month", m, f"months/{m}.json", months[m])
            print(f"[slowmix] {m}: ${months[m]['value']:.2f}, holding SPY ${months[m]['hold_value']:.2f}")
    probs = led.verify()
    if probs:
        raise RuntimeError(f"ledger problems: {probs[:3]}")
    book, hold = value(px, trends, ends, closed)
    tmp = root / "summary.tmp"
    tmp.write_text(json.dumps(summary(trends, ends, months, book, hold), indent=1))
    tmp.replace(root / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    run(ap.parse_args().state)


if __name__ == "__main__":
    main()
