"""BOOM-SURPRISE (research/prereg/BOOMSURP.md): BOOM1's nightly top 20 trained on moves that are big for that stock (8%+
from the open and at least 2 times its own average daily range). Filter only, no trades.

    python -m tracks.main.boomsurp_study --cache cache/nx1 --out research/results/BOOMSURP
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.main import boom1_study as B
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

K = 2.0
MIN_LIFT, MIN_RATE, MIN_T = 5.0, 0.15, 3.0
BASES = ("BOOM1", "NEWS", "VOL")


def label(df):
    far = df[["up_move", "down_move"]].max(axis=1)
    return ((far >= B.BOOM) & (far >= K * df["atr14"])).astype(np.int8)


def top_picks(te, score):
    """The day's TOP stocks by score, on days with enough stocks (BOOM1's rule)."""
    te = te.assign(s=np.asarray(score, float))
    te = te[te.groupby("d")["d"].transform("size") >= B.TOP * 5]
    return te.sort_values(["d", "s", "symbol"], ascending=[True, False, True]).groupby("d").head(B.TOP)


def repeats(p):
    days = [set(g) for _, g in p.groupby("d")["symbol"]]
    return {"repeat_from_day_before": float(np.mean([len(a & b) / len(b) for a, b in zip(days, days[1:])])),
            "distinct_per_20_days": float(np.mean([len(set().union(*days[i:i + 20])) for i in range(0, len(days) - 19, 20)]))
            if len(days) >= 20 else None}


def direction(p):
    """Exploratory: open-to-close move on the side of the pre-open news tone, daily mean, before costs."""
    x = p[(p["pre_news"] > 0) & p["pre_lm_net"].notna() & (p["pre_lm_net"] != 0)]
    r = np.sign(x["pre_lm_net"]) * x["move"]
    return {"picks": int(len(x)), "mean": float(r.mean()) if len(x) else None,
            "daily": X.tstat(r.groupby(x["d"]).mean().to_numpy(float))}


def report(picks, base):
    """The registered report from each arm's picks and the daily base rate."""
    daily = {a: p.groupby("d")["surp"].mean() for a, p in picks.items()}
    rep = {"arms": {}}
    for a, p in picks.items():
        booms = p[p["surp"] == 1]
        up = booms["up_move"] >= booms["down_move"]
        rep["arms"][a] = {"rate": X.tstat(daily[a].to_numpy(float)), "lift": float(daily[a].mean() / base.mean()),
                          "per_year": {int(y): float(v) for y, v in daily[a].groupby(daily[a].index.year).mean().items()},
                          "up_share": float(up.mean()) if len(booms) else None, "hit_8pct": float(p["boom"].mean()),
                          "hit_15pct": float((p[["up_move", "down_move"]].max(axis=1) >= B.BIG).mean()), **repeats(p)}
    best = max((a for a in BASES), key=lambda a: daily[a].mean())
    gap = (daily["MODEL"] - daily[best]).to_numpy(float)
    m = rep["arms"]["MODEL"]
    rep |= {"base_rate": float(base.mean()), "best_baseline": best, "model_minus_best": X.tstat(gap),
            "direction_exploratory": direction(picks["MODEL"])}
    g = rep["model_minus_best"]
    rep["checks"] = {"lift_5x": bool(m["lift"] >= MIN_LIFT), "beats_best": bool(g["mean"] > 0 and g["t_nw"] >= MIN_T),
                     "rate_15pct": bool(m["rate"]["mean"] >= MIN_RATE)}
    rep["verdict"] = "passed" if all(rep["checks"].values()) else "failed"
    return rep


def run(cache, out):
    df = B.load(cache)
    df["surp"] = label(df)
    cal = pd.DatetimeIndex(X.calendar(cache)["date"])
    print(f"[boomsurp] {len(df)} stock-days, {df['d'].min():%Y-%m-%d}..{df['nxt'].max():%Y-%m-%d}, 8% rate "
          f"{df['boom'].mean():.4f}, surprise rate {df['surp'].mean():.4f}")
    picks, imp, ins = {}, {}, {}
    base = []
    for yr in N.TEST_YEARS:
        start = pd.Timestamp(f"{yr}-01-01")
        tr = df[df["d"] <= cal[max(cal.searchsorted(start) - N.PURGE - 1, 0)]]
        te = df[(df["d"] >= start) & (df["d"] < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(tr) > B.TRAIN_ROWS:
            tr = tr.iloc[np.sort(np.random.default_rng(B.SEED + yr).choice(len(tr), B.TRAIN_ROWS, replace=False))]
        Xtr, Xte = tr[B.INPUTS].to_numpy(np.float32), te[B.INPUTS].to_numpy(np.float32)
        m = B.classifier().fit(Xtr, tr["surp"].to_numpy())
        b1 = B.classifier().fit(Xtr, tr["boom"].to_numpy())
        imp[yr] = dict(zip(B.INPUTS, map(float, m.get_feature_importance())))
        n = max(int(len(tr) * B.TOP / te.groupby("d").size().mean()), 1)      # the same share of rows as 20 a day
        ins[yr] = float(tr["surp"].to_numpy()[np.argsort(-m.predict_proba(Xtr)[:, 1])[:n]].mean())
        sc = {"MODEL": m.predict_proba(Xte)[:, 1], "BOOM1": b1.predict_proba(Xte)[:, 1],
              "NEWS": te["pre_articles"].to_numpy(float) + te["vol20"].rank(pct=True).to_numpy(float) * 0.5,
              "VOL": te["vol20"].to_numpy(float), "RANDOM": np.random.default_rng(B.SEED + yr).random(len(te))}
        for a, s in sc.items():
            picks.setdefault(a, []).append(top_picks(te, s))
        day = te[te["d"].isin(set(picks["MODEL"][-1]["d"]))]
        base.append(day.groupby("d")["surp"].mean())
        print(f"[boomsurp] {yr}: " + ", ".join(f"{a} {p[-1]['surp'].mean():.3f}" for a, p in picks.items()))
    rep = report({a: pd.concat(p, ignore_index=True) for a, p in picks.items()}, pd.concat(base))
    rep |= {"stock_days": int(len(df)), "in_sample_rate": ins,
            "importance_top15": {k: float(v) for k, v in pd.DataFrame(imp).mean(axis=1).nlargest(15).items()}}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "BOOMSURP_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/BOOMSURP")
    a = ap.parse_args()
    run(a.cache, a.out)
