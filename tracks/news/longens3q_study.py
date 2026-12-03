"""LONG-ENS3Q (research/prereg/LONGENS3Q.md): NXM-ENS longs only, the day's first 3 fired longs whose quoted entry
half-spread is <= 0.5% (COST1's c), $500 each, exit at the next closing auction. Costs measured: the entry
half-spread, no exit spread (auction), commission as adaptive/costs.py. History 2019-01..2025-09.

    python -m tracks.news.longens3q_study --stage quotes|run --cache cache/nx1 --state cache/nxvote --out research/results/LONGENS3Q

quotes: per month, the entry half-spread (as COST1's quote_at) of each day's first SCAN fired ENS longs and of the
first SCAN events of the day's random control order -> cache/nxvote/l3q/q_<month>.parquet. Resumes by month.
run: the books and the rule. Summary numbers only.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import costs as AC
from core.env import alpaca_headers
from tracks.news import cost1_study as K
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X3

HOLDOUT = pd.Timestamp("2025-10-01")
BOOK, SIZE, CAP, SCAN = 5000.0, 500.0, 3, 10
C = 0.005
T_MIN = 2.0
SEED = 20261204
SPLIT = pd.Timestamp("2024-01-01")


def qdir(state):
    return Path(state) / "l3q"


# ---------- pure helpers (tested) ----------

def candidates(eff, seed=SEED):
    """Per day: the first SCAN fired longs (e_ENS >= 1) in time order (role 'pick', rank r), and the first SCAN of the
    day's events in a seeded random order (role 'ctrl', rank r). Holdout dropped."""
    eff = eff[eff["d"] < HOLDOUT]
    rng = np.random.default_rng(seed)
    out = []
    for _, day in eff.groupby("d", sort=True):
        lo = day[day["e_ENS"] >= 1].sort_values("t", kind="stable").head(SCAN)
        out.append(lo.assign(role="pick", r=np.arange(len(lo))))
        rc = day.iloc[rng.permutation(len(day))[:SCAN]]
        out.append(rc.assign(role="ctrl", r=np.arange(len(rc))))
    return pd.concat(out, ignore_index=True) if out else eff.iloc[0:0].assign(role="", r=0)


def choose(c, cap=CAP, c_max=C):
    """Each day's first `cap` per role whose entry half-spread is <= c_max (no quote = keep, COST1's rule)."""
    ok = K.keep_mask(c["hs_in"], c_max)
    return (c[ok].sort_values(["d", "role", "r"]).groupby(["d", "role"], sort=False).head(cap)
            .assign(side=1).reset_index(drop=True))


def measured(p, size=SIZE):
    """Net per trade: return minus the entry half-spread (flat spread where no quote), no exit spread, commission."""
    price = p["price"].to_numpy(float)
    sh = np.maximum(1, (size // np.where(price > 0, price, np.nan)))
    comm = np.array([(AC.fill_cost("main", s, pr, False, 0.0) + AC.fill_cost("main", s, pr, True, 0.0)) / (s * pr)
                     if np.isfinite(pr) and pr > 0 else np.nan for pr, s in zip(price, sh)])
    flat_half = np.where(price >= 5, AC.SPREAD_ROUND_TRIP["main"], AC.SPREAD_ROUND_TRIP["penny"]) / 2
    hs = np.where(np.isfinite(p["hs_in"].to_numpy(float)), p["hs_in"].to_numpy(float), flat_half)
    return p["ret"].to_numpy(float) - hs - comm


def book(p, values):
    usd = pd.Series(SIZE * np.asarray(values, float)).groupby(p["d"].to_numpy()).sum()
    s = usd / BOOK
    yr = pd.DatetimeIndex(s.index).year
    return {"trades": int(len(p)), "days": int(len(s)), "per_trade": float(np.nanmean(values)) if len(p) else None,
            "pct_per_day": float(100 * s.mean()), "total_pct_of_5000": float(100 * s.sum()),
            "daily_sd_pct": float(100 * s.std()) if len(s) > 1 else None,
            "top5_days_share": float(usd.nlargest(5).sum() / usd.sum()) if usd.sum() > 0 else None,
            "day": X3.tstat(s.to_numpy(float)), "by_year_pct": {str(y): float(100 * g.sum()) for y, g in s.groupby(yr)}}, usd


def report(c):
    p_all = choose(c)
    p, k = p_all[p_all["role"] == "pick"], p_all[p_all["role"] == "ctrl"]
    mp, mk = measured(p), measured(k)
    bp, up = book(p, mp)
    bk, uk = book(k, mk)
    diff = (up - uk.reindex(up.index).fillna(0.0)) / BOOK
    out = {"rule": "LONG-ENS3Q passes if the first 3 NXM-ENS longs a day with entry half-spread <= 0.5% ($500 each, "
                   "measured costs, auction exit) have own daily P&L mean > 0 with NW t >= 2 AND beat the same filter "
                   "on random same-day events with NW t >= 2, 2019-01..2025-09",
           "quotes": {"candidates": int(len(c)), "with_quote": float(np.isfinite(c["hs_in"]).mean()),
                      "skipped_share_picks": float(1 - K.keep_mask(c.loc[c["role"] == "pick", "hs_in"], C).mean())},
           "book": bp, "control": bk, "minus_control": X3.tstat(diff.to_numpy(float))}
    flat = N.net(p).to_numpy(float)
    out["book_flat_cost_reported"] = book(p, flat)[0]
    for tag, m in (("2019_2023", p["d"] < SPLIT), ("2024_2025_09", p["d"] >= SPLIT)):
        out[f"book_{tag}"] = book(p[m], mp[m.to_numpy()])[0] if m.any() else None
    unf = c[(c["role"] == "pick") & (c["r"] < CAP)].assign(side=1)
    out["unfiltered_first3_measured"] = book(unf, measured(unf))[0] if len(unf) else None
    d = out["book"]["day"]
    ok = bool(d["mean"] > 0 and d["t_nw"] >= T_MIN and out["minus_control"]["t_nw"] >= T_MIN)
    out["verdict"] = {"passes": ok, "result": "passed" if ok else "failed"}
    return out


# ---------- stages ----------

def load(cache, state):
    eff = pd.concat([pd.read_parquet(f) for f in sorted(Path(state).glob("y*.parquet"))], ignore_index=True)
    ev = pd.concat([pd.read_parquet(f, columns=["symbol", "d", "t", "entry_t", "kind"])
                    for f in sorted((X3.nx3dir(cache) / X3.TRADES).glob("t_*.parquet"))], ignore_index=True)
    ev = ev[ev["kind"] == "real"].drop(columns="kind").drop_duplicates(["symbol", "d", "t"])
    return eff.merge(ev, on=["symbol", "d", "t"], how="left")


def stage_quotes(cache, state, deadline, fetch=None):
    c = candidates(load(cache, state))
    h = alpaca_headers() if fetch is None else None
    fetch = fetch or (lambda syms, t: K.quote_at(syms, t, h))
    qd = qdir(state)
    qd.mkdir(parents=True, exist_ok=True)
    for m, gm in c.groupby(c["d"].dt.to_period("M")):
        f = qd / f"q_{m}.parquet"
        if f.exists():
            continue
        if time.monotonic() > deadline:
            return False
        hs = {}
        for et, g in gm.dropna(subset=["entry_t"]).groupby("entry_t"):
            for s, v in fetch(sorted(set(g["symbol"])), et).items():
                hs[(s, et)] = v
        res = gm[["symbol", "d", "t"]].assign(hs_in=[hs.get((s, e), np.nan) for s, e in zip(gm["symbol"], gm["entry_t"])])
        X3.N.atomic_parquet(res.drop_duplicates(["symbol", "d", "t"]), f)
        print(f"[l3q quotes] {m}: {len(res)} candidates, quote {res['hs_in'].notna().mean():.0%}", flush=True)
    return True


def stage_run(cache, state, out):
    c = candidates(load(cache, state))
    qf = sorted(qdir(state).glob("q_*.parquet"))
    q = pd.concat([pd.read_parquet(f) for f in qf], ignore_index=True) if qf else pd.DataFrame(columns=["symbol", "d", "t", "hs_in"])
    months_needed = c["d"].dt.to_period("M").nunique()
    if len(qf) < months_needed:
        raise SystemExit(f"quotes for {len(qf)} of {months_needed} months; run stage quotes until done")
    c = c.merge(q, on=["symbol", "d", "t"], how="left")
    rep = report(c)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "LONGENS3Q.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(out / "LONGENS3Q_result.json")
    print(json.dumps(rep, indent=1, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["quotes", "run"], required=True)
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--state", default="cache/nxvote")
    ap.add_argument("--out", default="research/results/LONGENS3Q")
    ap.add_argument("--budget-min", type=float, default=300)
    a = ap.parse_args()
    if a.stage == "quotes":
        done = stage_quotes(a.cache, a.state, time.monotonic() + 60 * a.budget_min)
        print("quotes done" if done else "quotes stopped at the time budget; rerun the stage", flush=True)
    else:
        stage_run(a.cache, a.state, a.out)


if __name__ == "__main__":
    main()
