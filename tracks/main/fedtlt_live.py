"""FEDTLT1 paper book (research/prereg/FEDTLT1.md, Amendment 2): TLT bought at the close two sessions before each scheduled
Fed meeting's last day and sold at the close one session after it. $5,000 a trade. Ledger only: nothing is sent anywhere.

    python -m tracks.main.fedtlt_live --state state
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
from tracks.main.longterm.screen_fedtlt1 import BEFORE, COST, HOLD
from tracks.main.rebal1_live import ET, finished, stopped

FUND, DATES = "TLT", Path(__file__).with_name("fed_meetings.txt")
SIZE_USD, VERDICT_AT, CONTROL_DAYS, LOG_EARLY, MIN_DAYS_AHEAD = 5000.0, 48, 252, 3, 60


# ---------- pure helpers (tested) ----------

def meetings(path=DATES):
    return [pd.Timestamp(x.strip()) for x in Path(path).read_text().splitlines() if x.strip() and not x.startswith("#")]


def plan(meeting, closed):
    """First day the trade may be logged, the buy and the sell, from the exchange calendar."""
    days = [d for d in pd.bdate_range(meeting - pd.Timedelta(days=20), meeting + pd.Timedelta(days=10)) if d.date() not in closed]
    i = days.index(meeting)                                 # ValueError if the listed day isn't a session
    b = i - BEFORE
    return {"log": days[b - LOG_EARLY], "buy": days[b], "sell": days[b + HOLD], "held": days[b:b + HOLD + 1]}


def settle(c, pl):
    """Net of the trade and of its control; None if a close of the hold is missing."""
    if any(d not in c.index for d in pl["held"]):
        return None
    past = c[c.index <= pl["buy"]].iloc[-(CONTROL_DAYS + 1):]
    net = float(c[pl["sell"]] / c[pl["buy"]] - 1 - COST)
    return {"net": net, "control": float((past / past.shift(HOLD) - 1).mean() - COST), "pnl_usd": SIZE_USD * net}


def summary(plans, settles, c, dates):
    """What the dashboard shows. plans / settles: logged records by meeting day."""
    done = [settles[m] for m in sorted(settles) if settles[m]["status"] == "traded"]
    out = {"closed": len(done), "verdict_at": VERDICT_AT, "open": 0, "unrealized": 0.0, "realized": sum(s["pnl_usd"] for s in done),
           "missed": sum(s["status"] == "missed" for s in settles.values()), "stopped": stopped(settles),
           "mean_net": float(np.mean([s["net"] for s in done])) if done else None,
           "mean_control": float(np.mean([s["control"] for s in done])) if done else None, "trades": [settles[m] for m in sorted(settles)]}
    ahead = [d for d in dates if str(d.date()) not in settles]
    if ahead:
        m = str(ahead[0].date())
        out["next"] = plans.get(m) or {"meeting": m, "status": "waiting"}
        p = out["next"]
        if p["status"] == "planned" and pd.Timestamp(p["buy"]) in c.index:
            out["open"] = 1
            out["unrealized"] = SIZE_USD * float(c.iloc[-1] / c[pd.Timestamp(p["buy"])] - 1 - COST)
    return out


# ---------- job ----------

def fetch(now):
    f = to_frames(fetch_daily_bars([FUND], (now - timedelta(days=430)).date().isoformat(), (now - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                   "all", alpaca_headers()))
    return f[FUND]["c"].dropna()


def run(state, now=None, get=fetch, closed=None, dates=None):
    now = now or datetime.now(timezone.utc)
    closed = holidays() if closed is None else closed
    dates = meetings() if dates is None else dates
    root = Path(state) / "fedtlt"
    led = Ledger(root / "ledger")
    load = lambda kind: {e["date"]: json.loads((led.root / e["file"]).read_text()) for e in led.entries() if e["kind"] == kind}
    plans, settles = load("fed_plan"), load("fed_settle")
    c = finished(get(now), now)
    last = c.index[-1]
    for d in dates:
        m, pl = str(d.date()), plan(d, closed)
        days = {k: str(pl[k].date()) for k in ("buy", "sell")}
        if m not in plans:
            if last < pl["log"] or stopped(settles):
                break
            ok = now < datetime.combine(pl["buy"].date(), dtime(16, 0), ET)
            plans[m] = {"meeting": m, "status": "planned" if ok else "missed", "size_usd": SIZE_USD, **days}
            led.write_json("fed_plan", m, f"plans/{m}.json", plans[m])
            print(f"[fedtlt] {m}: {plans[m]['status']} buy {days['buy']} sell {days['sell']}")
        if m not in settles and last >= pl["sell"]:
            got = settle(c, pl) if plans[m]["status"] == "planned" else None
            settles[m] = {"meeting": m, "status": "traded" if got else "missed", **days, **(got or {})}
            led.write_json("fed_settle", m, f"settled/{m}.json", settles[m])
            print(f"[fedtlt] {m}: {settles[m]['status']} net {settles[m].get('net')}")
    probs = led.verify()
    if probs:
        raise RuntimeError(f"ledger problems: {probs[:3]}")
    tmp = root / "summary.tmp"
    tmp.write_text(json.dumps(summary(plans, settles, c, dates), indent=1))
    tmp.replace(root / "summary.json")
    if (dates[-1].date() - now.date()).days < MIN_DAYS_AHEAD and not stopped(settles):
        raise RuntimeError(f"the last meeting in {DATES.name} is {dates[-1].date()}: add the next ones from the Fed's calendar page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    run(ap.parse_args().state)


if __name__ == "__main__":
    main()
