"""LONG-ENS5 forward books (research/prereg/LONGENS5.md, with Amendment 1). Ledger only: no orders.

After the close, from NX3's decided events and the inputs its scorer logged at decision time: NXM's ENS model gives
each event its effect; the first SCAN events with effect >= ENS's fire cut, in time order and one per symbol, are the
day's long candidates, and the first SCAN of the day's decided events in a seeded random order (one per symbol) are
the control candidates. At settlement each candidate's quoted half-spread at its entry minute is read (COST1's
quote_at); a candidate is eligible when it is <= 0.5% (no quote = eligible, COST1's rule). Book A = the first 3
eligible at $500, B = the first 5 eligible at $300 (primary), C = the first 5 eligible at $500; the control takes the
first 5 eligible control candidates at $300. Costs measured: entry half-spread, no exit spread (closing auction),
commission and fees. Kinds longens5_day and longens5_settle.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.news import cost1_study as K
from tracks.news.cost1_live import naive_et
from tracks.news import longens3q_study as Q
from tracks.news import nx1_study as N
from tracks.news import nx3_study as S
from tracks.news import nxm_live as M

FIRST_DAY = "2026-12-04"
SCAN, CAP, CAP_A = 10, 5, 3
C = 0.005
SIZES = {"A": 500.0, "B": 300.0, "C": 500.0}
SEED_ADD = 500


def _first_per_symbol(xs, n):
    seen, out = set(), []
    for x in xs:
        if x["symbol"] not in seen:
            seen.add(x["symbol"])
            out.append(x)
        if len(out) == n:
            break
    return out


def candidates(decided, model, seed, scan=SCAN):
    """The day's first `scan` longs (effect >= cut, time order, one per symbol) and `scan` random control events."""
    dec = sorted(decided, key=lambda x: (pd.Timestamp(x["t"]), x["symbol"]))
    if not dec:
        return [], []
    X = np.array([[x["inputs"][k] if x["inputs"][k] is not None else np.nan for k in S.INPUTS] for x in dec], float)
    e = model.effect(X)
    picks = _first_per_symbol([dict(x, side=1, e=float(ei)) for x, ei in zip(dec, e) if ei >= model.cut and ei > 0], scan)
    order = np.random.default_rng(seed).permutation(len(dec))
    ctrl = _first_per_symbol([dict(dec[i], side=1) for i in order], scan)
    return picks, ctrl


def chosen(symbols, hs, n, c=C):
    """The first n symbols (in candidate order) whose entry half-spread is <= c; no quote = eligible."""
    ok = K.keep_mask(np.array([hs.get(s, np.nan) for s in symbols], float), c)
    return [s for s, k in zip(symbols, ok) if k][:n]


def book_pnls(t, picks, ctrl, hs):
    """Dollar P&L (measured costs) of books A, B, C and B's control, plus B with the old flat cost for reference."""
    t = t.assign(hs_in=[hs.get(s, np.nan) for s in t["symbol"]])
    p, c = t[t["role"] == "picks"].set_index("symbol"), t[t["role"] == "control"].set_index("symbol")
    a5, a3, k5 = chosen(picks, hs, CAP), chosen(picks, hs, CAP_A), chosen(ctrl, hs, CAP)
    a5, a3, k5 = [s for s in a5 if s in p.index], [s for s in a3 if s in p.index], [s for s in k5 if s in c.index]

    def usd(frame, syms, size):
        if not syms:
            return 0.0
        return float((size * Q.measured(frame.loc[syms].reset_index(), size)).sum())

    return {"A": usd(p, a3, SIZES["A"]), "B": usd(p, a5, SIZES["B"]), "C": usd(p, a5, SIZES["C"]),
            "control_B": usd(c, k5, SIZES["B"]), "chosen_B": a5, "chosen_A": a3, "chosen_control": k5,
            "B_flat_cost": float((SIZES["B"] * N.net(p.loc[a5].reset_index())).sum()) if a5 else 0.0}


def close_day(root, decisions, d, seed, models=None):
    """After the close: the day's LONG-ENS5 candidates (kind longens5_day). None before FIRST_DAY or if already logged."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    led = Ledger(root)
    if day_s < FIRST_DAY or led.has("longens5_day", day_s):
        return None
    models = models or M.load()
    dec = [x for x in decisions if x["status"] == "decided"]
    p, c = candidates(dec, models["ENS"], seed + SEED_ADD)
    rec = {"day": day_s, "ens_cut": models["ENS"].cut, "models_sha256": {"ENS": M.shas().get("ENS")}, "c": C,
           "decided": len(dec), "picks": [{k: x.get(k) for k in M.SLIM} for x in p],
           "control": [{k: x.get(k) for k in M.SLIM} for x in c]}
    return led.write_json("longens5_day", day_s, f"longens5/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, api, cal, today, quotes=None):
    """Settles every longens5_day whose exit session has closed (kind longens5_settle): NX3's settlement code, then
    the entry quotes; quotes(symbols, t) -> {symbol: half-spread}."""
    quotes = quotes or (lambda syms, t: K.quote_at(syms, t, api.h))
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
            t = t[np.isfinite(t["ret"])].drop_duplicates(["symbol", "role"]).reset_index(drop=True) if len(t) else t
            if len(t):
                hs = {}
                t["entry_t"] = [naive_et(x) for x in t["entry_t"]]
                for et, g in t.groupby("entry_t"):
                    hs.update(quotes(sorted(set(g["symbol"])), et))
                res["pnl"] = book_pnls(t, [x["symbol"] for x in rec["picks"]], [x["symbol"] for x in rec["control"]], hs)
                t["hs_in"] = [hs.get(s, np.nan) for s in t["symbol"]]
                cols = ["symbol", "role", "side", "t", "entry", "exit_ac", "ret", "hs_in"]
                res["trades"] = t[[x for x in cols if x in t]].to_dict("records")
        out.append(led.write_json("longens5_settle", e["date"], f"longens5/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    return out
