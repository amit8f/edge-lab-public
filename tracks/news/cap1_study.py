"""CAP1 (research/prereg/CAP1.md, Amendment 1): L long slots and S short slots, each 0..10 with 1 <= L + S <= 10,
for NX3 (bar 1.0) and NX3-HI (bar 1.5).

Same walk-forward models, seeds, events, costs and control as NX3. Each day's fired events are taken uncapped once,
each with its random control at the same position; a mix keeps the first L longs and first S shorts (time order)
and their controls. Daily score = sum over kept picks of (pick net - control net). Choose the mix on 2019-2023
(best mean daily score; within 5% of the best goes to the fewest slots), test once on 2024-01..2025-09: score > 0
with NW t >= 2 and, if not 3+3, chosen minus 3+3 NW t >= 1.5.
Writes summaries only.

    python -m tracks.news.cap1_study --cache cache/nx1 --out research/results/CAP1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

HOLDOUT = pd.Timestamp("2025-10-01")
SIDE = tuple(range(11))
MIXES = tuple((lo, sh) for lo in SIDE for sh in SIDE if 1 <= lo + sh <= 10)
BASE = (3, 3)
BARS = {"NX3": 1.0, "NX3-HI": 1.5}
CHOOSE, TEST = (2019, 2020, 2021, 2022, 2023), (2024, 2025)
NEAR, T_MAIN, T_VS3 = 0.05, 2.0, 1.5


# ---------- pure helpers (tested) ----------

def day_row(p, c):
    """One day's picks and controls (same order) -> score and side splits."""
    pn, cn = N.net(p).to_numpy(float), N.net(c).to_numpy(float)
    d, s = pn - cn, p["side"].to_numpy()
    return {"score": float(d.sum()), "n": len(p), "pick_net_sum": float(pn.sum()),
            "long_score": float(d[s > 0].sum()), "short_score": float(d[s < 0].sum())}


def take(p, c, lo, sh):
    """First `lo` longs and first `sh` shorts of the uncapped picks (time order) and their paired controls."""
    side = p["side"].to_numpy()
    keep = np.zeros(len(p), bool)
    keep[np.flatnonzero(side > 0)[:lo]] = True
    keep[np.flatnonzero(side < 0)[:sh]] = True
    return p[keep], c[keep]


def choose(means, near=NEAR):
    """means: {(lo, sh): mean daily score} -> the mix with the fewest slots within `near` of the best (best > 0),
    then the higher score."""
    best = max(means.values())
    if not best > 0:
        return max(means, key=means.get)
    ok = [k for k, v in means.items() if v >= best * (1 - near)]
    return min(ok, key=lambda k: (k[0] + k[1], -means[k]))


def verdict(score, vs3, cap):
    """score / vs3: daily series on the test period."""
    m, _, t = X.nw_tstat(score, 5)
    out = {"mix": f"{cap[0]}+{cap[1]}", "mean": float(m), "t_nw": float(t), "days": len(score)}
    if cap == BASE:
        out["vs_cap3"] = None
        out["passes"] = False
        out["result"] = "keep 3+3"
        return out
    m3, _, t3 = X.nw_tstat(vs3, 5)
    out["vs_cap3"] = {"mean": float(m3), "t_nw": float(t3)}
    out["passes"] = bool(m > 0 and t >= T_MAIN and m3 > 0 and t3 >= T_VS3)
    out["result"] = f"{cap[0]}+{cap[1]} passes" if out["passes"] else "fails"
    return out


# ---------- job ----------

def daily(cache):
    d3 = X.nx3dir(cache)
    ev = pd.concat([pd.read_parquet(f) for f in sorted((d3 / X.TRADES).glob("t_*.parquet"))], ignore_index=True)
    ev = ev[np.isfinite(ev["mret"]) & (ev["next"] <= N.LAST_EXIT)].reset_index(drop=True)
    caldates = pd.DatetimeIndex(X.calendar(cache)["date"])
    rows = []
    for yr in CHOOSE + TEST:
        start = pd.Timestamp(f"{yr}-01-01")
        cut_d = caldates[max(caldates.searchsorted(start) - N.PURGE - 1, 0)]
        tr = ev[ev["d"] <= cut_d]
        te = ev[(ev["d"] >= start) & (ev["d"] < pd.Timestamp(f"{yr + 1}-01-01")) & (ev["d"] < HOLDOUT)]
        if tr.empty or te.empty:
            continue
        model = X.Model(tr)
        real = te[te["kind"] == "real"]
        e = model.effect(real[X.INPUTS].to_numpy(float))
        real = real.assign(e=e, fired=model.fires(e))
        for arm, bar in BARS.items():
            rng = np.random.default_rng(X.SEED + yr)
            for d, day in real.groupby("d", sort=True):
                p, c = X.picks(day, rng, cap=None, hi=bar, cut=model.cut)
                if p.empty or c.empty:
                    continue
                p, c = p.reset_index(drop=True), c.reset_index(drop=True)
                for lo, sh in MIXES:
                    pp, cc = take(p, c, lo, sh)
                    if len(pp):
                        rows.append({"arm": arm, "cap": f"{lo}+{sh}", "year": yr, "d": d, **day_row(pp, cc)})
                    else:
                        rows.append({"arm": arm, "cap": f"{lo}+{sh}", "year": yr, "d": d, "score": 0.0, "n": 0,
                                     "pick_net_sum": 0.0, "long_score": 0.0, "short_score": 0.0})
        print(f"[cap1] {yr} done", flush=True)
    return pd.DataFrame(rows)


def report(t):
    rep = {}
    for arm in BARS:
        a = t[t["arm"] == arm]
        wide = a.pivot_table(index="d", columns="cap", values="score", aggfunc="sum").fillna(0.0)
        yr = a.groupby("d")["year"].first().reindex(wide.index)
        ch, te = wide[yr.isin(CHOOSE)], wide[yr.isin(TEST)]
        key = {f"{lo}+{sh}": (lo, sh) for lo, sh in MIXES}
        means = {key[k]: float(ch[k].mean()) for k in key}
        cap = choose(means)
        ck, bk = f"{cap[0]}+{cap[1]}", f"{BASE[0]}+{BASE[1]}"
        side = {}
        for per, idx in (("choice", yr.isin(CHOOSE)), ("test", yr.isin(TEST))):
            g = a[a["d"].isin(wide.index[idx])]
            side[per] = {str(k): {"score_per_day": float(wide.loc[idx, k].mean()),
                                  "t_nw": float(X.nw_tstat(wide.loc[idx, k].to_numpy(float), 5)[2]),
                                  "per_trade_net": float(g[g["cap"] == k]["pick_net_sum"].sum() / max(g[g["cap"] == k]["n"].sum(), 1)),
                                  "picks_per_day": float(g[g["cap"] == k]["n"].mean()),
                                  "days_with_picks": int(((g["cap"] == k) & (g["n"] > 0)).sum()),
                                  "long_score_per_day": float(g[g["cap"] == k]["long_score"].sum() / max(idx.sum(), 1)),
                                  "short_score_per_day": float(g[g["cap"] == k]["short_score"].sum() / max(idx.sum(), 1))}
                         for k in key}
        rep[arm] = {"choice_means": {f"{k[0]}+{k[1]}": v for k, v in means.items()}, "chosen": ck,
                    "choice_top10": sorted(((f"{k[0]}+{k[1]}", v) for k, v in means.items()), key=lambda x: -x[1])[:10],
                    "test": verdict(te[ck].to_numpy(float), (te[ck] - te[bk]).to_numpy(float), cap),
                    "by_mix": side,
                    "by_year_chosen": {str(y): float(wide.loc[yr == y, ck].mean()) for y in sorted(yr.unique())}}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/CAP1")
    a = ap.parse_args()
    rep = report(daily(a.cache))
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    tmp = o / "CAP1.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(o / "CAP1.json")
    print(json.dumps({k: v["test"] for k, v in rep.items()}, default=float), flush=True)


if __name__ == "__main__":
    main()
