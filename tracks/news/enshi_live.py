"""ENS-HI forward book (research/prereg/ENSHI.md "If it passes"; history passed 2026-12-01,
research/results/ENSHI/ENSHI_result.json). Ledger only: no orders.

After the close, from NX3's decided events and the inputs its scorer logged at decision time: NXM's version 1
ensemble (nxm_live's ENS) gives each event its confidence c = ENS effect / ENS fire cut; an event takes one of the
3 long / 3 short slots, in time order, only when |c| >= 1.5 (NX3-HI's bar), a short only where easy to borrow.
$500 a trade, same-day random control (NXM's book rule). Kinds enshi_day and enshi_settle.
Forward test at 100 closed trades: book minus control NW t (5 lags) >= 2 and own net per trade > 0.
"""
import json
from pathlib import Path

import pandas as pd

from core.ledger import Ledger
from tracks.news import nx1_study as N
from tracks.news import nxm_live as M

FIRST_DAY = "2026-12-02"
BAR = 1.5
SEED_ADD = 400


class HiEns:
    """ENS confidence (effect over ENS's fire cut) with NX3-HI's bar as the cut."""
    cut = BAR

    def __init__(self, ens):
        self.ens = ens

    def effect(self, X):
        return self.ens.effect(X) / self.ens.cut


def close_day(root, decisions, d, seed, models=None):
    """After the close: the day's ENS-HI book (kind enshi_day). None before FIRST_DAY or if already logged."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    led = Ledger(root)
    if day_s < FIRST_DAY or led.has("enshi_day", day_s):
        return None
    models = models or M.load()
    dec = [x for x in decisions if x["status"] == "decided"]
    p, c = M.book(dec, HiEns(models["ENS"]), seed + SEED_ADD)
    rec = {"day": day_s, "bar": BAR, "ens_cut": models["ENS"].cut, "models_sha256": {"ENS": M.shas().get("ENS")},
           "decided": len(dec), "picks": [{k: x.get(k) for k in M.SLIM} for x in p],
           "control": [{k: x.get(k) for k in M.SLIM} for x in c]}
    return led.write_json("enshi_day", day_s, f"enshi/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, api, cal, today, name="enshi"):
    """Settles every <name>_day whose exit session has closed (kind <name>_settle), with NX3's settlement code.
    MERGE1 (merge1_live) settles through this too."""
    led = Ledger(root)
    caldates = pd.DatetimeIndex(cal["date"])
    out = []
    for e in [x for x in led.entries() if x["kind"] == f"{name}_day"]:
        if led.has(f"{name}_settle", e["date"]):
            continue
        d = pd.Timestamp(e["date"])
        k = caldates.searchsorted(d)
        if k + 1 >= len(caldates) or caldates[k + 1] > today:
            continue
        rec = json.loads((Path(root) / e["file"]).read_text())
        rows = [dict(p, role=role) for role in ("picks", "control") for p in rec[role]]
        res = {"day": e["date"], "trades": [], "pick_minus_control": None, "book_pnl": 0.0}
        if rows:
            ev = pd.DataFrame(rows).assign(d=d, next=caldates[k + 1])
            ev["t"] = pd.to_datetime(ev["t"])
            t = api.settle_trades(ev, cal)
            if len(t):
                t["net"] = N.net(t)
                p, c = t[t["role"] == "picks"], t[t["role"] == "control"]
                res["pick_minus_control"] = float(p["net"].mean() - c["net"].mean()) if len(p) and len(c) else None
                res["book_pnl"] = float((p["net"] * N.NOTIONAL).sum())
                cols = ["symbol", "role", "side", "t", "entry", "exit_ac", "ret", "spy_ret", "net"]
                res["trades"] = t[[x for x in cols if x in t]].to_dict("records")
        out.append(led.write_json(f"{name}_settle", e["date"], f"{name}/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    return out
