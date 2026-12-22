"""REBAL1 paper book (research/prereg/REBAL1.md, Amendment 1): each month, SPY or TLT, whichever did worse up to the
signal day, bought at the close five sessions before month end and sold at the month's last close. $5,000 a trade.
Ledger only: nothing is sent anywhere.

    python -m tracks.main.rebal1_live --state state
"""
import argparse
import json
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from core.bars import fetch_daily_bars, to_frames
from core.env import alpaca_headers
from core.kick import holidays
from core.ledger import Ledger
from tracks.main.rebal1_study import COST, HOLD, SIGNAL_DAYS

ET = ZoneInfo("America/New_York")
SYMS = ["SPY", "TLT"]
SIZE_USD, FIRST_MONTH, VERDICT_AT, STOP_USD, CONTROL_DAYS = 5000.0, "2026-12", 48, 1000.0, 252


# ---------- pure helpers (tested) ----------

def plan(month, closed):
    """The month's signal, buy and sell days from the exchange calendar."""
    p = pd.Period(month, "M")
    days = [d for d in pd.bdate_range(p.start_time.normalize(), p.end_time.normalize()) if d.date() not in closed]
    n = len(days)
    return {"signal": days[min(SIGNAL_DAYS, n - HOLD - 1) - 1], "buy": days[n - HOLD - 1], "sell": days[-1],
            "sessions": days}


def finished(px, now):
    """Only days whose close is final: before today, or today from 5pm ET."""
    et = now.astimezone(ET)
    last = pd.Timestamp(et.date()) - pd.Timedelta(days=0 if et.time() >= dtime(17, 0) else 1)
    return px[px.index <= last]


def pick(px, month, pl):
    """The laggard from the previous month's last close to the signal close; None if a session is missing."""
    prev = px[px.index < pd.Period(month, "M").start_time]
    need = [d for d in pl["sessions"] if d <= pl["signal"]]
    if prev.empty or any(d not in px.index for d in need):
        return None
    r = px.loc[pl["signal"]] / prev.iloc[-1] - 1
    return {"asset": "SPY" if r["SPY"] < r["TLT"] else "TLT", "ret_spy": float(r["SPY"]), "ret_tlt": float(r["TLT"])}


def settle(px, asset, pl):
    """Net of the trade and of its control; None if a session of the hold is missing."""
    held = [d for d in pl["sessions"] if pl["buy"] <= d <= pl["sell"]]
    if any(d not in px.index for d in held):
        return None
    c = px[asset]
    past = c[c.index <= pl["buy"]].iloc[-(CONTROL_DAYS + 1):]
    ctl = (past / past.shift(HOLD) - 1).dropna()
    net = float(c[pl["sell"]] / c[pl["buy"]] - 1 - COST)
    return {"net": net, "control": float(ctl.mean() - COST), "pnl_usd": SIZE_USD * net}


def summary(picks, settles, px):
    """What the dashboard shows. picks / settles: logged records by month."""
    done = [settles[m] for m in sorted(settles) if settles[m]["status"] == "traded"]
    out = {"first_month": FIRST_MONTH, "closed": len(done), "verdict_at": VERDICT_AT, "open": 0, "unrealized": 0.0,
           "realized": sum(s["pnl_usd"] for s in done), "missed": sum(s["status"] == "missed" for s in settles.values()),
           "mean_net": float(np.mean([s["net"] for s in done])) if done else None,
           "mean_control": float(np.mean([s["control"] for s in done])) if done else None,
           "stopped": stopped(settles), "trades": [settles[m] for m in sorted(settles)]}
    live = [m for m in sorted(picks) if m not in settles]
    if live:
        p = picks[live[-1]]
        out["next"] = p
        buy = pd.Timestamp(p["buy"])
        if p["status"] == "picked" and buy in px.index:
            out["open"] = 1
            out["unrealized"] = SIZE_USD * float(px[p["asset"]].iloc[-1] / px[p["asset"]][buy] - 1 - COST)
    return out


def stopped(settles):
    """True once the book has been more than STOP_USD below its peak."""
    eq = peak = 0.0
    for m in sorted(settles):
        eq += settles[m].get("pnl_usd", 0.0)
        peak = max(peak, eq)
        if peak - eq > STOP_USD:
            return True
    return False


# ---------- job ----------

def fetch(now):
    raw = fetch_daily_bars(SYMS, (now - timedelta(days=430)).date().isoformat(),
                           (now - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ"), "all", alpaca_headers())
    f = to_frames(raw)
    return pd.concat([f[s]["c"].rename(s) for s in SYMS], axis=1).dropna()


def run(state, now=None, get=fetch, closed=None):
    now = now or datetime.now(timezone.utc)
    closed = holidays() if closed is None else closed
    root = Path(state) / "rebal1"
    led = Ledger(root / "ledger")
    load = lambda kind: {e["date"]: json.loads((led.root / e["file"]).read_text()) for e in led.entries() if e["kind"] == kind}
    picks, settles = load("rebal1_pick"), load("rebal1_settle")
    px = finished(get(now), now)
    last = px.index[-1]
    this = pd.Period(now.astimezone(ET).strftime("%Y-%m"), "M")
    for p in pd.period_range(FIRST_MONTH, this, freq="M"):
        m, pl = str(p), plan(p, closed)
        dates = {k: str(pl[k].date()) for k in ("signal", "buy", "sell")}
        if m not in picks:
            if last < pl["signal"] or stopped(settles):
                continue
            got = pick(px, p, pl)
            deadline = datetime.combine(pl["buy"].date(), dtime(16, 0), ET)
            status = "picked" if got and now < deadline else "missed"
            rec = {"month": m, "status": status, "size_usd": SIZE_USD, **dates, **(got or {})}
            led.write_json("rebal1_pick", m, f"picks/{m}.json", rec)
            picks[m] = rec
            print(f"[rebal1] {m}: {status} {rec.get('asset', '')} buy {dates['buy']} sell {dates['sell']}")
        if m not in settles and last >= pl["sell"]:
            got = settle(px, picks[m]["asset"], pl) if picks[m]["status"] == "picked" else None
            rec = {"month": m, "status": "traded" if got else "missed", "asset": picks[m].get("asset"), **dates, **(got or {})}
            led.write_json("rebal1_settle", m, f"settled/{m}.json", rec)
            settles[m] = rec
            print(f"[rebal1] {m}: {rec['status']} net {rec.get('net')}")
    probs = led.verify()
    if probs:
        raise RuntimeError(f"ledger problems: {probs[:3]}")
    tmp = root / "summary.tmp"
    tmp.write_text(json.dumps(summary(picks, settles, px), indent=1))
    tmp.replace(root / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    run(ap.parse_args().state)


if __name__ == "__main__":
    main()
