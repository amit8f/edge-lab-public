"""GAP1 (research/prereg/GAP1.md): is NX3's per-trade net different when the price had already moved with the bet
between the previous close and entry?

    python -m tracks.news.gap1_study --cache cache/nx1 --out research/results/GAP1

Reads NX3's fired trades (research/results/NX3/NX3_fired_trades.csv, written by nx3-study stage bars from NX3's
walk-forward) and NX3's event table (time, entry, previous adjusted close), keeps the 3+3 cap (first 3 buys and first
3 shorts a day by time), and compares the top and bottom terciles of gap_with = side x (entry / previous close - 1),
cut points from 2019-2022, on 2023-01..2025-09 trades. One look; only summary numbers are written.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIRED = Path("research/results/NX3/NX3_fired_trades.csv")
CUT_END, TEST_START, LAST = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2025-09-30")
CAP, DRAWS, SEED = 3, 2000, 20261216


def trades(fired, events):
    """Fired trades joined to their event (first real event of the stock that day) and capped 3+3 by time."""
    ev = events[events["kind"] == "real"].sort_values(["d", "t", "symbol"]).drop_duplicates(["symbol", "d"])
    f = fired.assign(d=pd.to_datetime(fired["d"])).merge(ev[["symbol", "d", "t", "entry", "prev_ac"]],
                                                         on=["symbol", "d"], how="inner")
    f = f[(f["d"] <= LAST) & np.isfinite(f["entry"]) & np.isfinite(f["prev_ac"]) & (f["prev_ac"] > 0)]
    f = f.sort_values(["d", "t", "symbol"], kind="stable").groupby(["d", "side"]).head(CAP).reset_index(drop=True)
    sign = np.where(f["side"] == "long", 1.0, -1.0)
    return f.assign(gap_with=sign * (f["entry"] / f["prev_ac"] - 1))


def day_boot_diff(t, lo_cut, hi_cut, draws=DRAWS, seed=SEED):
    """Top-minus-bottom tercile mean net and its standard error from resampling whole days."""
    top, bot = t["gap_with"] > hi_cut, t["gap_with"] <= lo_cut
    diff = t.loc[top, "net"].mean() - t.loc[bot, "net"].mean()
    days = t["d"].unique()
    g = {d: x for d, x in t.groupby("d")}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        s = pd.concat([g[d] for d in rng.choice(days, size=len(days), replace=True)])
        tp, bt = s["gap_with"] > hi_cut, s["gap_with"] <= lo_cut
        if tp.any() and bt.any():
            out.append(s.loc[tp, "net"].mean() - s.loc[bt, "net"].mean())
    se = float(np.std(out, ddof=1)) if len(out) > 1 else float("nan")
    return float(diff), se


def summary(t, lo_cut, hi_cut):
    terc = np.where(t["gap_with"] <= lo_cut, "bottom", np.where(t["gap_with"] > hi_cut, "top", "middle"))
    g = t.assign(tercile=terc).groupby("tercile")["net"]
    return {k: {"trades": int(g.size()[k]), "net_mean": float(g.mean()[k])} for k in g.size().index}


def run(fired, events, draws=DRAWS):
    t = trades(fired, events)
    base = t[t["d"] < CUT_END]
    lo_cut, hi_cut = (float(x) for x in base["gap_with"].quantile([1 / 3, 2 / 3]))
    test = t[t["d"] >= TEST_START]
    diff, se = day_boot_diff(test, lo_cut, hi_cut, draws)
    tstat = diff / se if se and np.isfinite(se) and se > 0 else 0.0
    res = {"rule": "GAP1 primary: 2023-01..2025-09 top minus bottom gap_with tercile mean net per trade, day bootstrap "
                   "|t| >= 2 (two-sided)",
           "cut_points_2019_2022": {"bottom_max": lo_cut, "top_min": hi_cut},
           "trades_2019_2022": int(len(base)), "trades_test": int(len(test)), "test_days": int(test["d"].nunique()),
           "primary": {"top_minus_bottom": diff, "se": se, "t": float(tstat), "pass": bool(abs(tstat) >= 2),
                       "direction": "continuation (moves with the bet keep going)" if diff > 0 else
                       "priced in (moves with the bet do worse)"},
           "test_terciles": summary(test, lo_cut, hi_cut),
           "exploratory": {
               "longs": summary(test[test["side"] == "long"], lo_cut, hi_cut),
               "shorts": summary(test[test["side"] == "short"], lo_cut, hi_cut),
               "by_year": {str(y): summary(x, lo_cut, hi_cut) for y, x in test.groupby(test["d"].dt.year)},
               "terciles_2019_2022": summary(base, lo_cut, hi_cut)}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/GAP1")
    a = ap.parse_args()
    from tracks.news import nx3_study as X
    cols = ["symbol", "d", "t", "kind", "entry", "prev_ac"]
    events = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((X.nx3dir(a.cache) / X.TRADES).glob("t_*.parquet"))],
                       ignore_index=True)
    res = run(pd.read_csv(FIRED), events)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "GAP1_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["primary"]), flush=True)


if __name__ == "__main__":
    main()
