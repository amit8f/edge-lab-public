"""LONG-ENS5 (research/prereg/LONGENS5.md): NXM-ENS longs only, 3 x $500 (A) vs 5 x $300 (B, primary) vs 5 x $500 (C).
History 2019-01..2025-09 (holdout from 2025-10-01 untouched), can only reject. Reads NXM-VOTE's stored test-year
effects (e_ENS = ENS effect / cut, cache/nxvote) as HEDGE1 does. Summary numbers only.

    python -m tracks.news.longens5_study --cache cache/nx1 --state cache/nxvote --out research/results/LONGENS5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.news import cost1_study as K
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X3

HOLDOUT = pd.Timestamp("2025-10-01")
BOOK = 5000.0
BOOKS = {"A": (3, 500.0), "B": (5, 300.0), "C": (5, 500.0)}
PRIMARY, BASE = "B", "A"
T_MIN = 2.0
SKIP_C = 0.005
SEED = 20261203


# ---------- pure helpers (tested) ----------

def net_at(t, notional):
    """N.net with costs for a position of `notional` dollars (commission minimums depend on size)."""
    old = N.NOTIONAL
    try:
        N.NOTIONAL = float(notional)
        return N.net(t).to_numpy(float)
    finally:
        N.NOTIONAL = old


def picks(eff, cap, seed=SEED):
    """Each day's first `cap` fired longs (|e_ENS| >= 1, e > 0) in time order, and as many random real events as longs."""
    d = eff.assign(e=eff["e_ENS"], fired=eff["e_ENS"].abs() >= 1)
    rng = np.random.default_rng(seed)
    ps, cs = [], []
    for _, day in d.groupby("d", sort=True):
        p, c = X3.picks(day, rng, cap=cap, hi=1.0, cut=1.0, only=1)
        if len(p):
            ps.append(p)
            cs.append(c)
    empty = d.iloc[0:0].assign(side=0)
    return (pd.concat(ps, ignore_index=True) if ps else empty), (pd.concat(cs, ignore_index=True) if cs else empty)


def day_usd(p, notional, values=None):
    v = net_at(p, notional) if values is None else np.asarray(values, float)
    return pd.Series(notional * v).groupby(p["d"].to_numpy()).sum()


def book_summary(usd, nets):
    s = usd / BOOK
    yr = pd.DatetimeIndex(s.index).year
    top5 = usd.sort_values(ascending=False).head(5).sum()
    return {"trades": int(len(nets)), "days": int(len(s)), "per_trade": float(np.nanmean(nets)) if len(nets) else None,
            "pct_per_day": float(100 * s.mean()), "total_pct_of_5000": float(100 * s.sum()),
            "daily_sd_pct": float(100 * s.std()) if len(s) > 1 else None, "worst_day_pct": float(100 * s.min()),
            "top5_days_share": float(top5 / usd.sum()) if usd.sum() > 0 else None,
            "day": X3.tstat(s.to_numpy(float)),
            "by_year_pct": {str(y): float(100 * g.sum()) for y, g in s.groupby(yr)}}


def verdict(b, a):
    t_b, t_a = b["day"]["t_nw"], a["day"]["t_nw"]
    ok = bool(b["day"]["mean"] > 0 and t_b >= T_MIN and t_b > t_a)
    return {"passes": ok, "result": "passed" if ok else "failed", "t_B": t_b, "t_A": t_a}


def report(eff, quotes=None):
    eff = eff[eff["d"] < HOLDOUT].reset_index(drop=True)
    out = {"rule": "LONG-ENS5 passes if book B (first 5 NXM-ENS longs a day, $300 each) has own daily P&L mean > 0 with "
                   "NW t (5 lags) >= 2 and a higher t than book A (first 3 longs, $500 each), 2019-01..2025-09",
           "first_day": str(eff["d"].min().date()), "last_day": str(eff["d"].max().date()), "books": {}}
    usd = {}
    for name, (cap, notional) in BOOKS.items():
        p, c = picks(eff, cap)
        nets = net_at(p, notional)
        usd[name] = day_usd(p, notional, nets)
        b = book_summary(usd[name], nets)
        cu = day_usd(c, notional).reindex(usd[name].index).fillna(0.0)
        b["minus_control"] = X3.tstat(((usd[name] - cu) / BOOK).to_numpy(float))
        if name == PRIMARY and quotes is not None and len(quotes):
            m = p.merge(quotes, on=["symbol", "d", "t"], how="left")
            ok = np.isfinite(m["hs_in"]) & np.isfinite(m["hs_out"])
            flat = np.asarray(m["side"] * m["ret"], float) - nets
            meas = K.measured_net(m["side"] * m["ret"], flat, m["price"], m["hs_in"], m["hs_out"])
            keep = K.keep_mask(m["hs_in"], SKIP_C)
            b["measured_costs"] = {
                "coverage": float(ok.mean()),
                "covered_trades_flat": float(nets[ok].mean()) if ok.any() else None,
                "covered_trades_measured": float(meas[ok].mean()) if ok.any() else None,
                "all_measured": book_summary(day_usd(p, notional, meas), meas),
                "skip_wide_entries": book_summary(day_usd(p[keep], notional, meas[keep]), meas[keep]) if keep.any() else None,
                "skipped_share": float(1 - keep.mean())}
        out["books"][name] = b
    both = pd.concat([usd[PRIMARY], usd[BASE]], axis=1).fillna(0.0)
    out["B_minus_A"] = X3.tstat(((both.iloc[:, 0] - both.iloc[:, 1]) / BOOK).to_numpy(float))
    out["verdict"] = verdict(out["books"][PRIMARY], out["books"][BASE])
    return out


# ---------- job ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--state", default="cache/nxvote")
    ap.add_argument("--out", default="research/results/LONGENS5")
    a = ap.parse_args()
    eff = pd.concat([pd.read_parquet(f) for f in sorted(Path(a.state).glob("y*.parquet"))], ignore_index=True)
    qf = sorted(K.cdir(a.cache).glob("q_*.parquet"))
    quotes = pd.concat([pd.read_parquet(f) for f in qf], ignore_index=True).drop_duplicates(["symbol", "d", "t"]) if qf else None
    rep = report(eff, quotes)
    rep["funnel"] = {"events": int(len(eff)), "quote_files": len(qf)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "LONGENS5.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(out / "LONGENS5_result.json")
    print(json.dumps(rep, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
