"""MERGE1 forward book (research/prereg/MERGE1.md): one news book from the votes of eight models. Ledger only: no
orders.

After the close, from NX3's decided events and the inputs its scorer logged at decision time: m = the mean over NX3
(XGBoost), LGBM, LIN, MLP, XGBR, RFR, KRR and CAT of clip(effect / fire cut, -3, 3). An event with |m| >= 1.0 takes
one of the 3 long / 3 short slots, in time order and the highest |m| first among events with the same timestamp, a
short only where easy to borrow. $500 a trade, same-day random control. Kinds merge1_day and merge1_settle.
Read once, at 100 closed trades and 60 trading days: book minus control NW t (5 lags) >= 2 and own net > 0.
"""
import json

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.news import enshi_live as EH
from tracks.news import nx3_study as S
from tracks.news import nxm_live as M

FIRST_DAY = "2026-12-24"
BAR, CLIP = 1.0, 3.0
SEED_ADD = 600
VOTERS = ("LGBM", "LIN", "MLP", "XGBR", "RFR", "KRR", "CAT")       # and NX3 itself; ENS is an average of others


def merged(confs):
    """The merged score of each event (rows) from its voters' effect / cut (columns); NaN if a vote is missing."""
    return np.clip(np.asarray(confs, float), -CLIP, CLIP).mean(axis=1)


def picks_of(dec, m):
    """The day's trades from decided events and their merged scores."""
    order = sorted((i for i in range(len(dec)) if np.isfinite(m[i]) and abs(m[i]) >= BAR),
                   key=lambda i: (pd.Timestamp(dec[i]["t"]), -abs(m[i]), dec[i]["symbol"]))
    picks, n = [], {1: 0, -1: 0}
    for i in order:
        side = 1 if m[i] > 0 else -1
        if n[side] >= S.PICKS or (side < 0 and not dec[i].get("etb")):
            continue
        n[side] += 1
        picks.append(dict(dec[i], side=side, e=float(m[i])))
    return picks


def book(decided, models, cut, seed):
    """Picks (e = merged score) and the same-day random control from the day's decided events."""
    dec = sorted(decided, key=lambda x: (pd.Timestamp(x["t"]), x["symbol"]))
    if not dec:
        return [], []
    X = np.array([[x["inputs"][k] if x["inputs"][k] is not None else np.nan for k in S.INPUTS] for x in dec], float)
    confs = [[np.nan if x.get("e") is None else x["e"] / cut for x in dec]]
    confs += [models[a].effect(X) / models[a].cut for a in VOTERS]
    picks = picks_of(dec, merged(np.column_stack(confs)))
    ctrl = []
    if picks:
        k = np.random.default_rng(seed).choice(len(dec), size=len(picks), replace=False)
        ctrl = [dict(dec[i], side=p["side"]) for i, p in zip(k, picks)]
    return picks, ctrl


def close_day(root, decisions, d, seed, cut, models=None):
    """After the close: the day's MERGE1 book (kind merge1_day). None before FIRST_DAY or if already logged."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    led = Ledger(root)
    if day_s < FIRST_DAY or led.has("merge1_day", day_s):
        return None
    models = models or M.load()
    dec = [x for x in decisions if x["status"] == "decided"]
    p, c = book(dec, models, cut, seed + SEED_ADD)
    sh = M.shas()
    rec = {"day": day_s, "bar": BAR, "nx3_cut": cut, "models_sha256": {a: sh.get(a) for a in VOTERS}, "decided": len(dec),
           "picks": [{k: x.get(k) for k in M.SLIM} for x in p], "control": [{k: x.get(k) for k in M.SLIM} for x in c]}
    return led.write_json("merge1_day", day_s, f"merge1/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, api, cal, today):
    """Settles every merge1_day whose exit session has closed (kind merge1_settle), as ENS-HI does."""
    return EH.settle(root, api, cal, today, name="merge1")
