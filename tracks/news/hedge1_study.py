"""HEDGE1 (research/prereg/HEDGE1.md): the capped news books with every trade paired with an opposite $500 SPY
position over the same window. History 2019-01..2025-09 (holdout from 2025-10-01 untouched), can only reject.

Books, from NXM-VOTE's stored test-year effects (e / cut per event, cache/nxvote): NXM-ENS (e_ENS, fired at
|e| >= 1, 3+3 in time order; primary), ENS-HI (e_ENS, slots at |e| >= 1.5) and NX3-HI (e_XGB, slots at |e| >= 1.5).
SPY's return over each trade's window is NX3's stored spy_ret. Summary numbers only.

    python -m tracks.news.hedge1_study --cache cache/nx1 --state cache/nxvote --out research/results/HEDGE1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.news import nx1_study as N
from tracks.news import nx3_study as X3

HOLDOUT = pd.Timestamp("2025-10-01")
CAP, T_MIN, YEARS_MIN = 3, 2.0, 5
SPY_COST, SPY_COST_STRESS = 0.0004, 0.002
BOOKS = {"NXM-ENS": ("e_ENS", 1.0), "ENS-HI": ("e_ENS", 1.5), "NX3-HI": ("e_XGB", 1.5)}
PRIMARY = "NXM-ENS"
# Descriptive only (Amit 2026-12-01, "which model did best per day and overall"): every model in the stored effects,
# plain (fired at |e| >= 1) and HI (slots at |e| >= 1.5), 3+3 a day, $500 a trade, unhedged, as % of a $5,000 book.
RANK_COLS = ("e_XGB", "e_LGBM", "e_MLP", "e_ENS", "e_RFR")


# ---------- pure helpers (tested) ----------

def picks(eff, col, hi):
    """Every day's picks: fired at |e| >= 1, slots only at |e| >= hi, 3 long + 3 short in time order."""
    day_all = eff.assign(e=eff[col], fired=eff[col].abs() >= 1)
    rng = np.random.default_rng(0)          # the control is not used here
    out = []
    for _, day in day_all.groupby("d", sort=True):
        p, _ = X3.picks(day, rng, cap=CAP, hi=hi, cut=1.0)
        if len(p):
            out.append(p)
    return pd.concat(out, ignore_index=True) if out else day_all.iloc[0:0].assign(side=0)


def hedged(p, spy_cost=SPY_COST, beta=False):
    """Hedged net per trade: own net minus side x SPY's return over the same window, minus SPY's costs."""
    h = p["beta"].to_numpy(float) if beta and "beta" in p else np.ones(len(p))
    return N.net(p).to_numpy(float) - p["side"].to_numpy(float) * h * p["spy_ret"].to_numpy(float) - spy_cost * np.abs(h)


def daily(p, values):
    return pd.Series(values, index=p.index).groupby(p["d"].to_numpy()).mean()


def summary(p, values):
    s = daily(p, values)
    yr = pd.DatetimeIndex(s.index).year
    by = {str(y): float(g.mean()) for y, g in s.groupby(yr)}
    return {"trades": int(len(p)), "per_trade": float(np.mean(values)) if len(p) else None,
            "daily": X3.tstat(s.to_numpy(float)), "daily_sd": float(s.std()) if len(s) > 1 else None,
            "worst_day": float(s.min()) if len(s) else None, "by_year": by,
            "years_positive": int(sum(v > 0 for v in by.values())), "years": len(by),
            "longs": float(np.mean(values[p["side"].to_numpy() > 0])) if (p["side"] > 0).any() else None,
            "shorts": float(np.mean(values[p["side"].to_numpy() < 0])) if (p["side"] < 0).any() else None}


def verdict(s):
    d = s["daily"]
    ok = bool(d["mean"] > 0 and d["t_nw"] >= T_MIN and s["years_positive"] >= YEARS_MIN)
    return {"passes": ok, "result": "passed" if ok else "failed"}


def ranking(eff):
    out = {}
    for col in RANK_COLS:
        if col not in eff:
            continue
        for tag, hi in (("plain", 1.0), ("HI", 1.5)):
            p = picks(eff, col, hi)
            if p.empty:
                continue
            net = N.net(p).to_numpy(float)
            usd = pd.Series(500 * net).groupby(p["d"].to_numpy()).sum()
            yr = pd.DatetimeIndex(usd.index).year
            out[f"{col[2:]} {tag}"] = {
                "trades": int(len(p)), "days": int(len(usd)), "per_trade": float(net.mean()),
                "pct_per_day": float(100 * usd.mean() / 5000), "total_pct_of_5000": float(100 * usd.sum() / 5000),
                "day_t": X3.tstat((usd / 5000).to_numpy(float))["t_nw"],
                "by_year_pct": {str(y): float(100 * g.sum() / 5000) for y, g in usd.groupby(yr)}}
    return out


def report(eff):
    eff = eff[(eff["d"] < HOLDOUT) & np.isfinite(eff["spy_ret"])].reset_index(drop=True)
    out = {"rule": "HEDGE1 passes if NXM-ENS hedged (each trade minus side x SPY's return over its window, SPY costs "
                   "0.04% round trip) has daily mean > 0, NW t (5 lags) >= 2 and is positive in at least 5 of 7 test "
                   "years (2019-01..2025-09)",
           "first_day": str(eff["d"].min().date()), "last_day": str(eff["d"].max().date()), "books": {}}
    for name, (col, hi) in BOOKS.items():
        p = picks(eff, col, hi)
        if p.empty:
            out["books"][name] = None
            continue
        un, hd = N.net(p).to_numpy(float), hedged(p)
        b = {"unhedged": summary(p, un), "hedged": summary(p, hd),
             "hedged_stress_cost_0.2pct": summary(p, hedged(p, SPY_COST_STRESS)),
             "hedged_beta": summary(p, hedged(p, beta=True)) if "beta" in p else None,
             "share_of_unhedged_profit_kept": float(hd.sum() / un.sum()) if un.sum() > 0 else None}
        b["verdict"] = verdict(b["hedged"]) if name == PRIMARY else "reported"
        out["books"][name] = b
    out["ranking_descriptive"] = ranking(eff)
    out["verdict"] = out["books"][PRIMARY]["verdict"] if out["books"].get(PRIMARY) else {"passes": False, "result": "no data"}
    return out


# ---------- job ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--state", default="cache/nxvote")
    ap.add_argument("--out", default="research/results/HEDGE1")
    a = ap.parse_args()
    d3 = X3.nx3dir(a.cache)
    cols = ["symbol", "d", "t", "spy_ret"]
    ev = pd.concat([pd.read_parquet(f) for f in sorted((d3 / X3.TRADES).glob("t_*.parquet"))], ignore_index=True)
    cols += ["beta"] if "beta" in ev else []
    ev = ev[ev["kind"] == "real"][cols].drop_duplicates(["symbol", "d", "t"])
    eff = pd.concat([pd.read_parquet(f) for f in sorted(Path(a.state).glob("y*.parquet"))], ignore_index=True)
    n0 = len(eff)
    eff = eff.merge(ev, on=["symbol", "d", "t"], how="left")
    rep = report(eff)
    rep["funnel"] = {"events": n0, "with_spy_ret": int(np.isfinite(eff["spy_ret"]).sum())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "HEDGE1.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(out / "HEDGE1_result.json")
    print(json.dumps(rep, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
