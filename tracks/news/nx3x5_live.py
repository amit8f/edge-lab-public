"""NX3-5X5 shadow book (research/prereg/CAP1.md: the NX3 arm passed with 5 longs + 5 shorts), from 2026-11-30.
Ledger only: no orders.

After the close, from NX3's own decided events: the first 5 fired longs and the first 5 fired shorts in time order
(a short only where easy to borrow at decision time), $500 a trade like NX3. Control: as many of the day's decided
events at random (default_rng(SEED + yyyymmdd + 300)) with the picks' sides. Kinds nx3x5_day and nx3x5_settle,
settled like NX3. Forward rule (CAP1.md): at 4 weeks and 30 trades, NX3-5X5 minus NX3 daily book > 0 with NW t >= 1.5.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.news import nx1_study as N

FIRST_DAY = "2026-11-30"
LAST_DAY = "2026-12-31"         # failed its forward test, stopped by Amit 2027-01-01
LONGS, SHORTS = 5, 5
SEED_ADD = 300
SLIM = ["symbol", "t", "side", "e", "prev_c", "dv20"]


def book(decided, seed, longs=LONGS, shorts=SHORTS):
    """The day's picks and paired control from NX3's decided events."""
    dec = sorted(decided, key=lambda x: (pd.Timestamp(x["t"]), x["symbol"]))
    picks, taken = [], []
    for x in dec:
        e = x.get("e")
        if e is None or not x.get("fired"):
            continue
        side = 1 if e > 0 else -1
        if taken.count(side) >= (longs if side > 0 else shorts) or (side < 0 and not x.get("etb")):
            continue
        taken.append(side)
        picks.append(dict(x, side=side))
    ctrl = []
    if picks and len(dec) >= len(picks):
        k = np.random.default_rng(seed).choice(len(dec), size=len(picks), replace=False)
        ctrl = [dict(dec[i], side=p["side"]) for i, p in zip(k, picks)]
    return picks, ctrl


def close_day(root, decisions, d, seed, cut):
    """After the close: the day's book (kind nx3x5_day). None outside FIRST_DAY..LAST_DAY or if already logged."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    led = Ledger(root)
    if not FIRST_DAY <= day_s <= LAST_DAY or led.has("nx3x5_day", day_s):
        return None
    dec = [x for x in decisions if x["status"] == "decided"]
    picks, ctrl = book(dec, seed + SEED_ADD)
    rec = {"day": day_s, "fire_cut": cut, "longs": LONGS, "shorts": SHORTS, "decided": len(dec),
           "fired": sum(bool(x.get("fired")) for x in dec),
           "picks": [{k: p.get(k) for k in SLIM} for p in picks], "control": [{k: c.get(k) for k in SLIM} for c in ctrl]}
    return led.write_json("nx3x5_day", day_s, f"nx3x5/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, api, cal, today):
    """Settles every nx3x5_day whose exit session has closed (kind nx3x5_settle)."""
    led = Ledger(root)
    caldates = pd.DatetimeIndex(cal["date"])
    out = []
    for e in [x for x in led.entries() if x["kind"] == "nx3x5_day"]:
        if led.has("nx3x5_settle", e["date"]):
            continue
        d = pd.Timestamp(e["date"])
        k = caldates.searchsorted(d)
        if k + 1 >= len(caldates) or caldates[k + 1] > today:
            continue
        rec = json.loads((Path(root) / e["file"]).read_text())
        rows = [dict(p, role=role) for role in ("picks", "control") for p in rec[role]]
        res = {"day": e["date"], "trades": [], "pick_minus_control": None}
        if rows:
            ev = pd.DataFrame(rows).assign(d=d, next=caldates[k + 1])
            ev["t"] = pd.to_datetime(ev["t"])
            t = api.settle_trades(ev, cal)
            if len(t):
                t["net"] = N.net(t)
                p, c = t[t["role"] == "picks"], t[t["role"] == "control"]
                if len(p) and len(c):
                    res["pick_minus_control"] = float(p["net"].mean() - c["net"].mean())
                res["book_pnl"] = float((p["net"] * N.NOTIONAL).sum())
                cols = ["symbol", "role", "side", "t", "entry", "exit_ac", "ret", "net"]
                res["trades"] = t[[x for x in cols if x in t]].to_dict("records")
        out.append(led.write_json("nx3x5_settle", e["date"], f"nx3x5/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    return out
