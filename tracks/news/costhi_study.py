"""COST-HI (research/prereg/COSTHI.md): NX3-HI's 3+3 slots, taken only when the expected move is at least 3 times the
measured cost at entry.

    python -m tracks.news.costhi_study --cache cache/nx1 --out research/results/COSTHI

Needs models5_study's picks (every candidate) and cost1_study's quotes. No download except the French factors.
Writes summaries only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import costs as AC
from core import stats
from core.stats import deflated_sharpe, factor_alpha
from tracks.news import cost1_study as Q
from tracks.news import models5_study as M
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

K, K_ALSO = 3.0, (2.0, 5.0)
SPREAD_MAX = 0.005          # COST1's chosen c
CAP, UNIT = X.PICKS, N.NOTIONAL / 5000.0
DRAWS, BOOT, SEED, TRIALS = 200, 2000, 20261222, 242


# ---------- pure helpers (tested) ----------

def entry_cost(flat, price, hs_in):
    """Round trip cost known at entry: the flat cost with its spread swapped for twice the entry half-spread."""
    flat_spread = np.where(np.asarray(price, float) >= 5, AC.SPREAD_ROUND_TRIP["main"], AC.SPREAD_ROUND_TRIP["penny"])
    return np.asarray(flat, float) - flat_spread + 2 * np.asarray(hs_in, float)


def slots(p, ok, cap=CAP):
    """Boolean mask over p (in NX3's order within each day and side): the first `cap` allowed per day and side."""
    ok = np.asarray(ok, bool)
    n = pd.Series(ok.astype(int)).groupby([p["d"].to_numpy(), p["side"].to_numpy()]).cumsum().to_numpy()
    return ok & (n <= cap)


def daily(p, mask, days):
    """Book return per day of `days`: sum of net x UNIT over the taken trades, 0 without one."""
    x = p.loc[mask].groupby("d")["net_m"].sum() * UNIT
    return x.reindex(days, fill_value=0.0).to_numpy(float)


def random_daily(p, mask, pool, days, rng, draws=DRAWS):
    """Mean over draws of the daily return of as many trades per day and side, drawn from that day's `pool`."""
    out = pd.Series(0.0, index=days)
    net, take, pool = p["net_m"].to_numpy(float), np.asarray(mask), np.asarray(pool)
    for (d, _), ix in p.groupby(["d", "side"]).indices.items():
        k, cand = int(take[ix].sum()), ix[pool[ix]]
        if k:
            out[d] += np.mean([net[rng.choice(cand, size=k, replace=False)].sum() for _ in range(draws)]) * UNIT
    return out.to_numpy(float)


def boot_ci(x, month, n=BOOT, seed=SEED):
    by = [g.to_numpy() for _, g in pd.Series(np.asarray(x, float)).groupby(np.asarray(month))]
    rng = np.random.default_rng(seed)
    m = [np.concatenate([by[i] for i in rng.integers(len(by), size=len(by))]).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ---------- data ----------

def year_cuts(cache):
    """Each test year's firing cut, from the same models and training rows as models5_study.stage_picks, and vol20."""
    ev = pd.concat([pd.read_parquet(f) for f in sorted((X.nx3dir(cache) / X.TRADES).glob("t_*.parquet"))],
                   ignore_index=True)
    ev = ev[np.isfinite(ev["mret"]) & (ev["next"] <= N.LAST_EXIT)].reset_index(drop=True)
    caldates = pd.DatetimeIndex(X.calendar(cache)["date"])
    cuts = {}
    for yr in N.TEST_YEARS:
        last = caldates[max(caldates.searchsorted(pd.Timestamp(f"{yr}-01-01")) - N.PURGE - 1, 0)]
        cuts[yr] = X.Model(ev[ev["d"] <= last]).cut
    vol = ev.loc[ev["kind"] == "real", ["symbol", "d", "t", "vol20"]].drop_duplicates(["symbol", "d", "t"])
    return cuts, vol


def load(cache):
    p = pd.read_parquet(M.mdir(cache) / "picks.parquet")
    files = sorted(Q.cdir(cache).glob("q_*.parquet"))
    missing = set(p["d"].dt.to_period("M").astype(str)) - {f.stem[2:] for f in files}
    if missing:
        raise SystemExit(f"cost1 quotes unfinished: {len(missing)} months missing; run this stage again")
    n, key = len(p), ["symbol", "d", "t"]
    cuts, vol = year_cuts(cache)
    p = p.merge(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True), on=key, how="left")
    p = p.merge(vol, on=key, how="left")
    assert len(p) == n, "a merge added rows"
    flat = N.cost_frac(p["price"], p["side"] < 0, p["days"])
    p["gross"] = p["side"] * p["ret"]
    p["net_m"] = Q.measured_net(p["gross"], flat, p["price"], p["hs_in"], p["hs_out"])
    p["cost_in"] = entry_cost(flat, p["price"], p["hs_in"])
    p["move"] = p["conf"] * p["year"].map(cuts) * p["vol20"] * X.HOLD_SCALE
    return p


# ---------- the test ----------

def describe(p, mask, days):
    t, x = p[mask], daily(p, mask, days)
    yr = days.year
    return {"trades": int(len(t)), "net_per_trade": float(t["net_m"].mean()), "gross_per_trade": float(t["gross"].mean()),
            "win_rate": float((t["net_m"] > 0).mean()), "daily": X.tstat(x),
            "per_side": {int(s): {"trades": int(len(g)), "net": float(g["net_m"].mean())} for s, g in t.groupby("side")},
            "per_year": {int(y): {"trades": int((t["year"] == y).sum()), "net": float(t.loc[t["year"] == y, "net_m"].mean()),
                                  "daily_mean": float(x[yr == y].mean())} for y in sorted(set(yr))},
            "years_2019_2023": float(t.loc[t["year"] <= 2023, "net_m"].mean()),
            "years_2024_2025": float(t.loc[t["year"] >= 2024, "net_m"].mean())}


def run(p, factors):
    days = pd.DatetimeIndex(sorted(p["d"].unique()))
    month = days.to_period("M")
    quoted = np.isfinite(p["cost_in"].to_numpy(float)) & np.isfinite(p["move"].to_numpy(float))
    ok = {k: quoted & (p["move"].to_numpy(float) >= k * p["cost_in"].to_numpy(float)) for k in (K, *K_ALSO)}
    base, hi = slots(p, np.ones(len(p), bool)), slots(p, ok[K])
    rival = slots(p, Q.keep_mask(p["hs_in"], SPREAD_MAX))
    b, h, r = (daily(p, m, days) for m in (base, hi, rival))
    c = random_daily(p, hi, quoted, days, np.random.default_rng(SEED))
    mon = pd.Series(h).groupby(month).sum()
    ff5, umd = factors
    alpha = factor_alpha(mon.to_numpy(), mon.index, ff5, umd, 3)
    ci, skipped = boot_ci(h, month), ~ok[K]
    q = pd.qcut(p["move"], 5, labels=False, duplicates="drop")
    rep = {"rule": f"expected move >= {K:g} x entry cost", "candidates": int(len(p)), "days": int(len(days)),
           "entry_quote_share": float(p["hs_in"].notna().mean()), "skipped_share": float(skipped.mean()),
           "NX3_HI": describe(p, base, days), "COST_HI": describe(p, hi, days),
           "RIVAL_spread_0.5pct": describe(p, rival, days),
           "minus_nx3hi": X.tstat(h - b), "minus_random": X.tstat(h - c), "minus_rival": X.tstat(h - r),
           "daily_mean_ci95": ci, "alpha_monthly": {k: alpha[k] for k in ("alpha", "se", "t", "n")},
           "deflated_sharpe": deflated_sharpe(h, TRIALS),
           "kept_vs_skipped": {n: {"n": int(m.sum()), "median_move": float(p.loc[m, "move"].median()),
                                   "median_cost": float(p.loc[m, "cost_in"].median()), "gross": float(p.loc[m, "gross"].mean()),
                                   "net": float(p.loc[m, "net_m"].mean())} for n, m in (("kept", ok[K]), ("skipped", skipped))},
           "gross_by_move_fifth": [float(v) for v in p.groupby(q)["gross"].mean()],
           "move_fifth_medians": [float(v) for v in p.groupby(q)["move"].median()],
           "exploratory": {f"k={k:g}": describe(p, slots(p, ok[k]), days) for k in K_ALSO}}
    d, m = rep["minus_nx3hi"], rep["minus_random"]
    rep["checks"] = {"beats_nx3hi": bool(d["mean"] > 0 and d["t_nw"] >= 3),
                     "own_net": bool(rep["COST_HI"]["net_per_trade"] > 0 and ci[0] > 0),
                     "beats_random": bool(m["mean"] > 0 and m["t_nw"] >= 2),
                     "alpha": bool(alpha["alpha"] > 0 and alpha["t"] >= 2)}
    rep["verdict"] = "passed" if all(rep["checks"].values()) else "failed"
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/COSTHI")
    a = ap.parse_args()
    p = load(Path(a.cache))
    ff5, umd = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
    rep = run(p, (ff5[0], umd[0]))
    rep["factor_sha256"] = {"ff5": ff5[1], "umd": umd[1]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "COSTHI_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
