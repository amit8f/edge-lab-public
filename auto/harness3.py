"""AUTO5-AUTO7 harness (research/prereg/AUTO5.md): the second round of self-improving loops, with a stricter keep
rule and a control loop. Frozen at registration and read-only to the agents. Same events, book, costs, safety and
look-ahead check as harness2; what changes is what a trial reports and how it is kept (auto/decide3.py).

    python -m auto.harness3 --stage tune  --loop auto5 --candidate auto/loops/auto5/candidate.py
    python -m auto.harness3 --stage check --loop auto5      (2023, once: best kept vs start.py, and vs the control)

Loops: auto5 starts from NX3-HI, auto6 from the Ensemble, auto7 from LightGBM, and auto5c is the control: the same
LightGBM start and agent on events whose outcomes are shuffled among the same day's events, so any "edge" it finds is
search luck. Its best tuning score is the bar the real loops' best must clear.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from auto.harness import PURGE_DAYS, load_candidate, sharpe
from auto.harness2 import OUTCOME, book, leak_check

TUNE_YEARS, CHECK_YEARS = (2020, 2021, 2022), (2023,)
LOOPS = ("auto5", "auto6", "auto7", "auto5c")
CONTROL = "auto5c"
SHUFFLE_SEED = 20261216
OUT_COLS = ["ret", "mret", "spy_ret", "net_long", "net_short"]


def shuffle_outcomes(events, seed=SHUFFLE_SEED):
    """The control's events: outcome columns permuted among events of the same day and kind (inputs untouched)."""
    e = events.reset_index(drop=True).copy()
    rng = np.random.default_rng(seed)
    cols = [c for c in OUT_COLS if c in e.columns]
    for _, idx in e.groupby(["d", "kind"]).indices.items():
        if len(idx) > 1:
            p = rng.permutation(idx)
            e.loc[idx, cols] = e.loc[p, cols].to_numpy()
    return e


def double_cost(frame):
    """Net after twice the cost: cost = ret - net_long for a buy, -ret - net_short for a short."""
    return frame.assign(net_long=2 * frame["net_long"] - frame["ret"], net_short=2 * frame["net_short"] + frame["ret"])


def walk(events, cand, years):
    """Walk-forward as harness2 (retrain each year on events whose exit is 14+ days before it), booked at normal and
    double costs. Returns a dict with the daily series at both cost levels, trades and per-year results."""
    daily, daily2, trades, per = [], [], 0, {}
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        tr = events[events["next"] < start - pd.Timedelta(days=PURGE_DAYS)]
        te = events[(events["d"].dt.year == y) & (events["kind"] == "real")].reset_index(drop=True)
        if te.empty:
            continue
        m = cand.fit(tr.drop(columns=["net_long", "net_short"]).reset_index(drop=True))
        blind = te.drop(columns=[c for c in OUTCOME if c in te.columns])
        s = np.asarray(cand.score(m, blind), float)
        if s.shape != (len(te),):
            raise ValueError(f"score() returned shape {s.shape}, need ({len(te)},)")
        bad = leak_check(cand, m, blind, s, seed=y)
        if bad is not None:
            raise ValueError(f"score() uses rows after a row's own time (cut {bad}); rejected")
        dly, n = book(te, s)
        dly2, _ = book(double_cost(te), s)
        daily.append(dly)
        daily2.append(dly2)
        trades += n
        per[str(y)] = {"sharpe": sharpe(dly), "mean": float(dly.mean()), "trades": n}
    d = pd.concat(daily) if daily else pd.Series(dtype=float)
    d2 = pd.concat(daily2) if daily2 else pd.Series(dtype=float)
    return {"sharpe": sharpe(d), "mean_daily": float(d.mean()) if len(d) else 0.0, "days": len(d), "trades": trades,
            "per_year": per, "mean_daily_2x": float(d2.mean()) if len(d2) else 0.0,
            "days_index": [x.strftime("%Y-%m-%d") for x in d.index], "daily": [round(float(x), 7) for x in d]}


def nw_t(x, lags=5):
    """Newey-West t-stat of the mean of x."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return 0.0
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else 0.0


def load_events(path, loop):
    ev = pd.read_parquet(path)
    return shuffle_outcomes(ev) if loop == CONTROL else ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tune", "check"])
    ap.add_argument("--events", default="cache/auto2/events.parquet")
    ap.add_argument("--loop", choices=LOOPS, required=True)
    ap.add_argument("--candidate")
    a = ap.parse_args()
    events = load_events(a.events, a.loop)
    if a.stage == "tune":
        print(json.dumps(walk(events[events["d"] < pd.Timestamp("2023-01-01")], load_candidate(a.candidate), TUNE_YEARS)))
        return
    d = Path("auto/loops") / a.loop
    best = walk(events, load_candidate(d / "candidate.py"), CHECK_YEARS)
    start = walk(events, load_candidate(d / "start.py"), CHECK_YEARS)
    diff = np.asarray(best["daily"]) - np.asarray(start["daily"])
    out = {"loop": a.loop, "best": {k: v for k, v in best.items() if k not in ("daily", "days_index")},
           "start": {k: v for k, v in start.items() if k not in ("daily", "days_index")},
           "gain_mean": float(diff.mean()), "gain_nw_t": nw_t(diff)}
    print(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
