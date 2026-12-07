"""BOOM-SCAN (research/prereg/BOOMSCAN.md): an intraday short scanner on BOOM1's top 20 picks.

Stage `boomscan` (nx3-study workflow, on main): reads BOOM2's picks, minutes and stored session minute paths (cache
nx3/boom2), builds one row per (pick, checkpoint) every 10 minutes 9:40-14:00 ET from bars that started before the
checkpoint, labels it with the short trade from the next bar's open (+8% stop, -8% target, else the close; a bar
that reaches both is ambiguous and dropped, as BOOM2), trains LightGBM on 2019-2022, chooses the cut on 2023 and
tests once on 2024-01..2025-09. Writes research/results/BOOMSCAN/ (summary numbers and the frozen model only).
Costs: NX3's cost model at the session's open price (one cost per pick-day; Amendment 1).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.main import boom1_study as B
from tracks.main import boom2_study as B2
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

SEED = 20261207
FIRST, LAST = pd.Timestamp("2019-01-01"), pd.Timestamp("2025-09-30")
TRAIN_LAST, CHOOSE_LAST = pd.Timestamp("2022-12-31"), pd.Timestamp("2023-12-31")
CHECKS = [pd.Timedelta(hours=9, minutes=40) + pd.Timedelta(minutes=10 * k) for k in range(27)]   # 9:40 .. 14:00
BAR = 0.08
MAX_DAY = 3
QS = (0.90, 0.95, 0.98, 0.99)
MIN_BARS = 5
PER_TRADE = 500.0
OUT = Path("research/results/BOOMSCAN")
PATH_INPUTS = ["r_open", "gap", "r10", "r30", "dist_hi", "dist_lo", "rng", "rv", "mins", "up_touched", "dn_touched"]
PRE_INPUTS = ["score", "pm_gap", *B.INPUTS]
INPUTS = PATH_INPUTS + PRE_INPUTS


# ---------- pure helpers (tested) ----------

def path_inputs(t, o, h, l, c, open_px, prev_c, c_t, open_t):
    """Inputs at checkpoint c_t from bars that started before it, or None (fewer than MIN_BARS bars)."""
    k = int(np.searchsorted(t, np.datetime64(c_t), side="left"))       # bars [0, k) started before c_t
    if k < MIN_BARS:
        return None
    px = c[k - 1]

    def back(m):
        j = int(np.searchsorted(t, np.datetime64(c_t - pd.Timedelta(minutes=m)), side="left"))
        return px / c[j - 1] - 1 if j >= 1 else px / open_px - 1
    hi, lo = float(np.max(h[:k])), float(np.min(l[:k]))
    lr = np.diff(np.log(c[:k]))
    return {"r_open": px / open_px - 1, "gap": open_px / prev_c - 1 if prev_c > 0 else np.nan,
            "r10": back(10), "r30": back(30), "dist_hi": px / hi - 1, "dist_lo": px / lo - 1, "rng": hi / lo - 1,
            "rv": float(np.std(lr)) if len(lr) > 1 else 0.0, "mins": (c_t - open_t).total_seconds() / 60,
            "up_touched": float(hi >= open_px * (1 + BAR)), "dn_touched": float(lo <= open_px * (1 - BAR))}


def short_exit(o, h, l, c, i):
    """The short from bar i's open: (entry, exit) with the +8% stop and -8% target first touched from bar i on, else
    the last close; exit NaN when one bar reaches both (ambiguous)."""
    e = o[i]
    lab, px = B2.first_touch(h[i:], l[i:], c[i:], e, BAR)
    return e, (np.nan if lab == 2 else px)


def rule_picks(day, col="pred", cut=0.0, k=MAX_DAY):
    """One day's rows -> the rule's shorts: checkpoints in time order, rows with col >= cut, highest first, a stock
    once, at most k."""
    out, seen = [], set()
    for _, g in day[day[col] >= cut].sort_values(["c_t", col], ascending=[True, False], kind="stable").groupby(
            "c_t", sort=True):
        for r in g.itertuples(index=False):
            if len(out) >= k:
                return pd.DataFrame(out)
            if r.symbol in seen:
                continue
            seen.add(r.symbol)
            out.append(r._asdict())
    return pd.DataFrame(out) if out else day.iloc[0:0]


def control_picks(day, n, rng):
    """n random rows of the day with distinct stocks."""
    if n <= 0 or day.empty:
        return day.iloc[0:0]
    d = day.iloc[rng.permutation(len(day))].drop_duplicates("symbol")
    return d.head(n)


def daily_usd(p, days):
    usd = (PER_TRADE * p["net"]).groupby(p["d"]).sum() if len(p) else pd.Series(dtype=float)
    return usd.reindex(days).fillna(0.0)


# ---------- stage ----------

def rows(cache):
    """One row per (pick, checkpoint) with inputs, entry, exit and net."""
    df = B2.load_all(cache)
    df = df[(df["nxt"] >= FIRST) & (df["nxt"] <= LAST)].reset_index(drop=True)
    ses = X.sessions(X.calendar(cache)).set_index("date")
    out = []
    for f in sorted((X.nx3dir(cache) / "boom2" / "paths").glob("p_*.parquet")):
        paths = pd.read_parquet(f)
        g = {k: v.sort_values("t") for k, v in paths.groupby(["symbol", "nxt"])}
        sub = df[df["nxt"].isin(paths["nxt"].unique())]
        for r in sub.itertuples(index=False):
            p = g.get((r.symbol, r.nxt))
            if p is None or len(p) < MIN_BARS or r.nxt not in ses.index:
                continue
            t = p["t"].to_numpy("datetime64[ns]")
            o, h, l, c = (p[x].to_numpy(float) for x in "ohlc")
            open_t = ses.loc[r.nxt, "open_t"]
            cost = float(N.cost_frac(np.array([r.open]), np.array([True]), np.array([1.0]))[0])
            pre = {k: getattr(r, k) for k in PRE_INPUTS}
            for off in CHECKS:
                c_t = r.nxt + off
                i = int(np.searchsorted(t, np.datetime64(c_t), side="left"))
                if i >= len(t) or t[i] != np.datetime64(c_t):
                    continue
                x = path_inputs(t, o, h, l, c, float(r.open), float(r.c), c_t, open_t)
                if x is None:
                    continue
                e, xp = short_exit(o, h, l, c, i)
                if not np.isfinite(xp):
                    continue
                out.append({"symbol": r.symbol, "d": r.nxt, "c_t": c_t, "entry": e, "exit": xp,
                            "net": -(xp / e - 1) - cost, "long_net": (xp / e - 1) - cost, **x, **pre})
        print(f"[boomscan] {f.stem}: {len(out)} rows so far", flush=True)
    return pd.DataFrame(out)


def model():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1,
                             n_jobs=-1)


def book(te, cut, rng_seed=SEED):
    rng = np.random.default_rng(rng_seed)
    picks, ctl = [], []
    for _, day in te.groupby("d", sort=True):
        p = rule_picks(day, cut=cut)
        picks.append(p)
        ctl.append(control_picks(day, len(p), rng))
    picks = pd.concat(picks, ignore_index=True) if picks else te.iloc[0:0]
    ctl = pd.concat(ctl, ignore_index=True) if ctl else te.iloc[0:0]
    return picks, ctl


def summary(picks, ctl, days, col="net"):
    p, c = picks.assign(net=picks[col]), ctl.assign(net=ctl[col])
    up, uc = daily_usd(p, days), daily_usd(c, days)
    return {"trades": int(len(p)), "net_per_trade": float(p["net"].mean()) if len(p) else None,
            "win_rate": float((p["net"] > 0).mean()) if len(p) else None,
            "control_net_per_trade": float(c["net"].mean()) if len(c) else None,
            "total_usd": float(up.sum()), "day": X.tstat((up / 5000).to_numpy(float)),
            "minus_control_day": X.tstat(((up - uc) / 5000).to_numpy(float)),
            "by_year_usd": {str(y): float(v) for y, v in up.groupby(pd.DatetimeIndex(up.index).year).sum().items()}}


def run(cache, out=OUT):
    df = rows(cache)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr, ch, te = df[df["d"] <= TRAIN_LAST], df[(df["d"] > TRAIN_LAST) & (df["d"] <= CHOOSE_LAST)], df[df["d"] > CHOOSE_LAST]
    m = model().fit(tr[INPUTS].to_numpy(np.float32), tr["net"].to_numpy(float))
    m.booster_.save_model(str(out / "boomscan_v1.txt"))
    ch = ch.assign(pred=m.predict(ch[INPUTS].to_numpy(np.float32)))
    te = te.assign(pred=m.predict(te[INPUTS].to_numpy(np.float32)))
    ch_days, te_days = pd.DatetimeIndex(sorted(ch["d"].unique())), pd.DatetimeIndex(sorted(te["d"].unique()))
    choice = {}
    for q in QS:
        cut = float(np.quantile(ch["pred"], q))
        p, c = book(ch, cut)
        choice[str(q)] = {"cut": cut} | summary(p, c, ch_days)
    ok = [q for q in QS if choice[str(q)]["trades"] >= 100]
    q = max(ok, key=lambda x: (choice[str(x)]["net_per_trade"], x)) if ok else max(QS)
    cut = choice[str(q)]["cut"]
    p, c = book(te, cut)
    res = summary(p, c, te_days)
    passes = bool(res["trades"] >= 100 and (res["net_per_trade"] or -1) > 0 and res["day"]["t_nw"] >= 2
                  and res["minus_control_day"]["mean"] > 0)
    near = bool(not passes and (res["net_per_trade"] or -1) > 0 and res["day"]["t_nw"] >= 1.5)
    # exploratory: the long side (lowest predictions), each q, by checkpoint hour
    lo = te.assign(pred=-te["pred"])
    lp, lc = book(lo, float(np.quantile(-ch["pred"], q)))
    expl = {"long_side": summary(lp, lc, te_days, col="long_net"),
            "each_q_test": {str(x): summary(*book(te, choice[str(x)]["cut"]), te_days) for x in QS},
            "by_entry_hour_net": {str(k): float(v) for k, v in p.groupby(pd.DatetimeIndex(p["c_t"]).hour)["net"].mean().items()} if len(p) else {}}
    rep = {"rule": "BOOM-SCAN passes if 2024-01..2025-09 has 100+ shorts, net per trade > 0 after costs, daily NW t >= 2 "
                   "and mean (rule minus random control) per day > 0",
           "rows": {"train_2019_2022": int(len(tr)), "choose_2023": int(len(ch)), "test": int(len(te))},
           "pick_days_test": int(te.groupby(["symbol", "d"]).ngroups), "q": q, "cut": cut, "choice_2023": choice,
           "test": res, "verdict": {"passes": passes, "near_miss": near,
                                    "result": "passed" if passes else ("near miss" if near else "failed")},
           "exploratory": expl}
    (out / "BOOMSCAN_result.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "boomscan_v1_meta.json").write_text(json.dumps({"inputs": INPUTS, "cut": cut, "q": q, "seed": SEED,
                                                            "trained_on": "2019-01..2022-12"}, indent=1))
    print(json.dumps(rep, indent=1, default=float), flush=True)
    return rep


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    run(a.cache, a.out)


if __name__ == "__main__":
    main()
