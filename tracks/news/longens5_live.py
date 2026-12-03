"""LONG-ENS5 forward books (research/prereg/LONGENS5.md). Ledger only: no orders.

After the close, from NX3's decided events and the inputs its scorer logged at decision time: NXM's ENS model gives
each event its effect; the first 5 events with effect >= ENS's fire cut, in time order, are the day's longs (no
shorts). Book A = the first 3 at $500, B = all 5 at $300 (primary), C = all 5 at $500. Control: as many of the day's
decided events at random, as longs. Kinds longens5_day and longens5_settle.
Verdict at 60 trading days and 100 closed B trades: B's own net per trade > 0 and B minus control NW t >= 2.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.news import nx1_study as N
from tracks.news import nx3_study as S
from tracks.news import nxm_live as M

FIRST_DAY = "2026-12-04"
CAP, CAP_A = 5, 3
SIZES = {"A": 500.0, "B": 300.0, "C": 500.0}
SEED_ADD = 500


def longs(decided, model, seed, cap=CAP):
    """The day's first `cap` longs (effect >= the model's cut, time order) and as many random decided events as longs."""
    dec = sorted(decided, key=lambda x: (pd.Timestamp(x["t"]), x["symbol"]))
    if not dec:
        return [], []
    X = np.array([[x["inputs"][k] if x["inputs"][k] is not None else np.nan for k in S.INPUTS] for x in dec], float)
    e = model.effect(X)
    picks = [dict(x, side=1, e=float(ei)) for x, ei in zip(dec, e) if ei >= model.cut and ei > 0][:cap]
    ctrl = []
    if picks and len(dec) >= len(picks):
        k = np.random.default_rng(seed).choice(len(dec), size=len(picks), replace=False)
        ctrl = [dict(dec[i], side=1) for i in k]
    return picks, ctrl


def net_at(t, notional):
    old = N.NOTIONAL
    try:
        N.NOTIONAL = float(notional)
        return N.net(t)
    finally:
        N.NOTIONAL = old


def book_pnls(t, first):
    """Dollar P&L of books A (the picks in `first`, the day's first 3 symbols), B, C and B's control."""
    p, c = t[t["role"] == "picks"], t[t["role"] == "control"]
    a = p[p["symbol"].isin(first)]
    out = {"A": float((SIZES["A"] * net_at(a, SIZES["A"])).sum()),
           "B": float((SIZES["B"] * net_at(p, SIZES["B"])).sum()),
           "C": float((SIZES["C"] * net_at(p, SIZES["C"])).sum()),
           "control_B": float((SIZES["B"] * net_at(c, SIZES["B"])).sum())}
    return out


def close_day(root, decisions, d, seed, models=None):
    """After the close: the day's LONG-ENS5 picks (kind longens5_day). None before FIRST_DAY or if already logged."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    led = Ledger(root)
    if day_s < FIRST_DAY or led.has("longens5_day", day_s):
        return None
    models = models or M.load()
    dec = [x for x in decisions if x["status"] == "decided"]
    p, c = longs(dec, models["ENS"], seed + SEED_ADD)
    rec = {"day": day_s, "ens_cut": models["ENS"].cut, "models_sha256": {"ENS": M.shas().get("ENS")},
           "decided": len(dec), "picks": [{k: x.get(k) for k in M.SLIM} for x in p],
           "control": [{k: x.get(k) for k in M.SLIM} for x in c]}
    return led.write_json("longens5_day", day_s, f"longens5/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, api, cal, today):
    """Settles every longens5_day whose exit session has closed (kind longens5_settle), with NX3's settlement code."""
    led = Ledger(root)
    caldates = pd.DatetimeIndex(cal["date"])
    out = []
    for e in [x for x in led.entries() if x["kind"] == "longens5_day"]:
        if led.has("longens5_settle", e["date"]):
            continue
        d = pd.Timestamp(e["date"])
        k = caldates.searchsorted(d)
        if k + 1 >= len(caldates) or caldates[k + 1] > today:
            continue
        rec = json.loads((Path(root) / e["file"]).read_text())
        rows = [dict(p, role=role) for role in ("picks", "control") for p in rec[role]]
        res = {"day": e["date"], "trades": [], "pnl": None}
        if rows:
            ev = pd.DataFrame(rows).assign(d=d, next=caldates[k + 1])
            ev["t"] = pd.to_datetime(ev["t"])
            t = api.settle_trades(ev, cal)
            if len(t):
                res["pnl"] = book_pnls(t, [x["symbol"] for x in rec["picks"][:CAP_A]])
                t["net_300"] = net_at(t, SIZES["B"])
                t["net"] = N.net(t)
                cols = ["symbol", "role", "side", "t", "entry", "exit_ac", "ret", "spy_ret", "net", "net_300"]
                res["trades"] = t[[x for x in cols if x in t]].to_dict("records")
        out.append(led.write_json("longens5_settle", e["date"], f"longens5/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    return out
