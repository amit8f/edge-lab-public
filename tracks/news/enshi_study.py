"""ENS-HI (research/prereg/ENSHI.md): NX3-HI's bar (confidence >= 1.5) on NXM's five-model ensemble, 3+3 slots in
time order, next-close exit, same-day random control. History 2019-01..2025-09, can only reject.

Reads NXM-VOTE's stored test-year effects (each event's e / cut for XGB and ENS); a missing year is refitted the
same way (nxvote_study.year_effects) and saved, so a rerun resumes. Summary numbers only.

    python -m tracks.news.enshi_study --cache cache/nx1 --state cache/nxvote --out research/results/ENSHI
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.news import nx1_study as N
from tracks.news import nx3_study as X3
from tracks.news import nxvote_study as V

HOLDOUT = pd.Timestamp("2025-10-01")
BAR, CAP, T_MIN = 1.5, 3, 1.5


# ---------- pure helpers (tested) ----------

def book(eff, col, seed):
    """Daily rows (days with a pick) and the picks for one score column (e / cut): fired at |e| >= 1, slots only
    at |e| >= BAR, 3 long + 3 short in time order, control as NX3's."""
    day_all = eff.assign(e=eff[col], fired=eff[col].abs() >= 1)
    rng = np.random.default_rng(seed)
    rows, picks = [], []
    for d, day in day_all.groupby("d", sort=True):
        p, c = X3.picks(day, rng, cap=CAP, hi=BAR, cut=1.0)
        if p.empty or c.empty:
            continue
        pn, cn = N.net(p).to_numpy(float), N.net(c).to_numpy(float)
        rows.append({"d": d, "pmc": float(pn.mean() - cn.mean()), "own": float(pn.mean()), "n": len(p),
                     "long_pmc": float((pn - cn)[p["side"].to_numpy() > 0].mean()) if (p["side"] > 0).any() else np.nan,
                     "short_pmc": float((pn - cn)[p["side"].to_numpy() < 0].mean()) if (p["side"] < 0).any() else np.nan})
        picks.append(p[["d", "symbol", "t", "side"]].assign(net=pn))
    pk = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame(columns=["d", "symbol", "t", "side", "net"])
    return pd.DataFrame(rows, columns=["d", "pmc", "own", "n", "long_pmc", "short_pmc"]), pk


def verdict(days, picks):
    pmc = X3.tstat(days["pmc"].to_numpy(float))
    own = float(picks["net"].mean()) if len(picks) else float("nan")
    ok = bool(pmc["mean"] > 0 and pmc["t_nw"] >= T_MIN and own > 0)
    return {"pick_minus_control": pmc, "own_net_per_trade": own, "trades": int(len(picks)),
            "passes": ok, "result": "passed" if ok else "failed"}


def describe(days, picks):
    yr = days["d"].dt.year
    return {"days_with_picks": int(len(days)), "picks_per_day": float(days["n"].mean()) if len(days) else None,
            "by_year": {str(y): {"pmc": float(g["pmc"].mean()), "own": float(g["own"].mean()), "days": int(len(g))}
                        for y, g in days.groupby(yr)},
            "per_side_net": {int(s): float(g["net"].mean()) for s, g in picks.groupby("side")},
            "per_side_pmc": {"long": X3.tstat(days["long_pmc"].to_numpy(float)),
                             "short": X3.tstat(days["short_pmc"].to_numpy(float))}}


def report(eff):
    eff = eff[eff["d"] < HOLDOUT].reset_index(drop=True)
    seed = X3.SEED + 900
    ed, ep = book(eff, "e_ENS", seed)
    hd, hp = book(eff, "e_XGB", seed)
    both = pd.concat([ed.set_index("d")["pmc"], hd.set_index("d")["pmc"]], axis=1, keys=["e", "h"]).dropna()
    ov = ep.merge(hp[["d", "symbol", "side"]].assign(x=1), on=["d", "symbol", "side"], how="left")
    return {"rule": "ENS-HI passes if pick minus same-day random control has mean > 0 with NW t (5 lags) >= 1.5 and "
                    "the picks' own mean net per trade > 0 (2019-01..2025-09)",
            "first_day": str(eff["d"].min().date()), "last_day": str(eff["d"].max().date()),
            "verdict": verdict(ed, ep), "ens_hi": describe(ed, ep),
            "reported": {"nx3_hi_same_events": verdict(hd, hp) | describe(hd, hp),
                         "ens_hi_minus_nx3_hi_paired": X3.tstat((both["e"] - both["h"]).to_numpy(float)),
                         "share_of_ens_hi_picks_also_nx3_hi": float(ov["x"].notna().mean()) if len(ov) else None,
                         "rule21": "not recomputed; see results/NXM/NXM_walkforward.json (ENS in-sample vs out)"}}


# ---------- job ----------

def run(ev, cal, state, out, years=N.TEST_YEARS, deadline=float("inf")):
    state, out = Path(state), Path(out)
    state.mkdir(parents=True, exist_ok=True)
    for yr in years:
        f = state / f"y{yr}.parquet"
        if f.exists():
            continue
        if time.monotonic() > deadline:
            return None
        t0 = time.monotonic()
        res = V.year_effects(ev, cal, yr)
        if res is not None:
            N.atomic_parquet(res, f)
        print(f"[enshi] {yr} effects done in {time.monotonic() - t0:.0f}s", flush=True)
    eff = pd.concat([pd.read_parquet(state / f"y{yr}.parquet") for yr in years if (state / f"y{yr}.parquet").exists()],
                    ignore_index=True)
    rep = report(eff)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "ENSHI.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(out / "ENSHI_result.json")
    print(json.dumps(rep, indent=1, default=float), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--state", default="cache/nxvote")
    ap.add_argument("--out", default="research/results/ENSHI")
    ap.add_argument("--budget-min", type=float, default=290)
    a = ap.parse_args()
    deadline = time.monotonic() + a.budget_min * 60
    d3 = X3.nx3dir(a.cache)
    ev = pd.concat([pd.read_parquet(f) for f in sorted((d3 / X3.TRADES).glob("t_*.parquet"))], ignore_index=True)
    ev = ev[np.isfinite(ev["mret"]) & (ev["next"] <= N.LAST_EXIT)].reset_index(drop=True)
    if run(ev, X3.calendar(a.cache), a.state, a.out, deadline=deadline) is None:
        print("[enshi] time budget used; rerun to continue")


if __name__ == "__main__":
    main()
