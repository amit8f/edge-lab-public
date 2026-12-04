"""LONG-ENS5 forward books (research/prereg/LONGENS5.md, with Amendment 1). Ledger only: no orders.

After the close, from NX3's decided events and the inputs its scorer logged at decision time: NXM's ENS model gives
each event its effect; the first SCAN events with effect >= ENS's fire cut, in time order and one per symbol, are the
day's long candidates, and the first SCAN of the day's decided events in a seeded random order (one per symbol) are
the control candidates. At settlement each candidate's quoted half-spread at its entry minute is read (COST1's
quote_at); a candidate is eligible when it is <= 0.5% (no quote = eligible, COST1's rule). Book A = the first 3
eligible at $500, B = the first 5 eligible at $300 (primary), C = the first 5 eligible at $500; the control takes the
first 5 eligible control candidates at $300. Costs measured: entry half-spread, no exit spread (closing auction),
commission and fees. Kinds longens5_day and longens5_settle.

Execution audit (Amit's "Audit only", 2026-12-04; logging and reporting only, no rule changes): each candidate's
model rank and effect are logged at the close; at settlement every candidate with a settled trade gets the quote in
force before its entry minute (bid, ask, sizes, quote time and age) and whether it was eligible and chosen; audit()
writes longens5/audit.json comparing the live record with LONG-ENS3Q's history (quote coverage, share skipped,
half-spread and quote-age spread, chosen ranks, eligible names per day, net per trade, daily t counting no-trade days).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from core import costs as CC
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


HIST = {"quote_coverage": 0.962, "skipped_share": 0.397, "net_per_trade": 0.0022, "own_t": 1.85, "top5_share": 0.47}


def quote_detail(symbols, t, headers, fetch=CC.fetch_quotes):
    """{symbol: {hs, bid, ask, bid_size, ask_size, quote_t, age_s}}: the quote in force just before t, found exactly
    as COST1's quote_at (2-second window, then 60 seconds), so hs equals quote_at's half-spread."""
    tu = pd.Timestamp(t, tz=S.ET).tz_convert("UTC")
    out, todo = {}, list(symbols)
    for w in CC.WINDOWS:
        if not todo:
            break
        got = {}
        for i in range(0, len(todo), 100):
            got.update(fetch(todo[i:i + 100], tu - w, tu, headers))
        left = []
        for s in todo:
            q = CC.as_of(got.get(s, []), tu)
            if q is None:
                left.append(s)
                continue
            qt = pd.Timestamp(q["t"])
            out[s] = {"hs": CC.half_spread(q), "bid": q.get("bp"), "ask": q.get("ap"), "bid_size": q.get("bs"),
                      "ask_size": q.get("as"), "quote_t": qt.isoformat(), "age_s": float((tu - qt).total_seconds())}
        todo = left
    return out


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
           "decided": len(dec), "picks": [{k: x.get(k) for k in M.SLIM} | {"rank": i} for i, x in enumerate(p)],
           "control": [{k: x.get(k) for k in M.SLIM} | {"rank": i} for i, x in enumerate(c)]}
    return led.write_json("longens5_day", day_s, f"longens5/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, api, cal, today, quotes=None):
    """Settles every longens5_day whose exit session has closed (kind longens5_settle): NX3's settlement code, then
    the entry quotes; quotes(symbols, t) -> {symbol: {hs, bid, ask, bid_size, ask_size, quote_t, age_s}}."""
    quotes = quotes or (lambda syms, t: quote_detail(syms, t, api.h))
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
                qd = {}
                t["entry_t"] = [naive_et(x) for x in t["entry_t"]]
                for et, g in t.groupby("entry_t"):
                    qd.update(quotes(sorted(set(g["symbol"])), et))
                hs = {s: q["hs"] for s, q in qd.items()}
                res["pnl"] = book_pnls(t, [x["symbol"] for x in rec["picks"]], [x["symbol"] for x in rec["control"]], hs)
                res["funnel"] = funnel(rec, t, qd, res["pnl"])
                t["hs_in"] = [hs.get(s, np.nan) for s in t["symbol"]]
                cols = ["symbol", "role", "side", "t", "entry", "exit_ac", "ret", "hs_in"]
                res["trades"] = t[[x for x in cols if x in t]].to_dict("records")
        out.append(led.write_json("longens5_settle", e["date"], f"longens5/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    if out:
        rep = audit(root)
        tmp = Path(root) / "longens5" / "audit.tmp"
        tmp.write_text(json.dumps(rep, indent=1, default=float))
        tmp.replace(Path(root) / "longens5" / "audit.json")
    return out


def funnel(rec, t, qd, pnl):
    """Every candidate (picks and control) with its rank, effect, quote, eligibility and whether a book chose it."""
    settled = set(zip(t["symbol"], t["role"]))
    rows = []
    for role, picked in (("picks", set(pnl["chosen_B"]) | set(pnl["chosen_A"])), ("control", set(pnl["chosen_control"]))):
        for x in rec[role]:
            s = x["symbol"]
            q = qd.get(s) if (s, role) in settled else None
            hs = q["hs"] if q else None
            rows.append({"role": role, "symbol": s, "rank": x.get("rank"), "e": x.get("e"), "settled": (s, role) in settled,
                         "quote": q, "eligible": (s, role) in settled and (hs is None or hs <= C),
                         "chosen_A": s in pnl["chosen_A"] if role == "picks" else None,
                         "chosen_B": s in pnl["chosen_B"] if role == "picks" else s in picked})
    return rows


def audit(root):
    """The live execution record against LONG-ENS3Q's history (report only)."""
    led = Ledger(root)
    recs = [json.loads((Path(root) / e["file"]).read_text()) for e in led.entries() if e["kind"] == "longens5_settle"]
    rows = [r for x in recs for r in (x.get("funnel") or []) if r["role"] == "picks" and r["settled"]]
    quoted = [r for r in rows if r["quote"]]
    hs = np.array([r["quote"]["hs"] for r in quoted], float)
    age = np.array([r["quote"]["age_s"] for r in quoted], float)
    q = lambda a: {str(p): float(np.quantile(a, p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(a) else None
    trades = [tr for x in recs for tr in x.get("trades", []) if tr.get("role") == "picks"]
    chosen_a = [r for r in rows if r.get("chosen_A")]
    usd_a = np.array([(x.get("pnl") or {}).get("A", 0.0) for x in recs], float) / 5000.0    # every settled day, 0 if none
    top = np.sort(usd_a)[::-1]
    return {"days": len(recs), "settled_candidates": len(rows),
            "quote_coverage": len(quoted) / len(rows) if rows else None,
            "skipped_share": float(np.mean(hs > C)) if len(hs) else None,
            "half_spread_quantiles": q(hs), "quote_age_s_quantiles": q(age),
            "chosen_A_ranks": {str(k): int(v) for k, v in pd.Series([r["rank"] for r in chosen_a]).value_counts().sort_index().items()},
            "eligible_per_day": float(np.mean([sum(r["eligible"] for r in (x.get("funnel") or []) if r["role"] == "picks")
                                               for x in recs])) if recs else None,
            "A_trades": len(chosen_a), "A_usd": float(usd_a.sum() * 5000),
            "A_day_t_all_days": S.tstat(usd_a) if len(usd_a) > 2 else None,
            "A_top5_share": float(top[:5].sum() / top.sum()) if len(top) and top.sum() > 0 else None,
            "trades_logged": len(trades), "history": HIST}
