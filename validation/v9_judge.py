"""V9 (research/prereg/V9.md): how often does our event-study exam pass a worthless rule, and how often does it miss a good one?

Usage: python -m validation.v9_judge [--out research/results/V9]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main import flows as F
from tracks.main.longterm.screen_widetrend import after_holes, fred
from tracks.main.rebal1_study import HOLDOUT, START, bond_returns

SEED, COST, A_YEAR, N_LUCK, N_EDGE, IDEAS = 20261230, 0.0004, 8, 5000, 300, 242
EDGES, HOLDS, MIN_EVENTS = (0.001, 0.002, 0.003, 0.005, 0.008), (1, 3, 5), 200


def fake_rule(r, rng):
    """Random days, asset and hold: (events, hold). Windows never run past the data."""
    hold, asset = int(rng.choice(HOLDS)), str(rng.choice(["stock", "bond"]))
    ok = np.arange(len(r)) < len(r) - hold
    b = np.sort(np.concatenate([rng.choice(ix, A_YEAR, replace=False) for y in r.index.year.unique() if len(ix := np.flatnonzero((r.index.year == y) & ok)) >= 60]))
    return pd.DataFrame({"b": b, "assets": [(asset,)] * len(b), "year": r.index.year[b]}), hold


def exam(r, ev, hold, rng):
    """(t, verdict). The slow parts (placebos, intervals) are only drawn when they can matter."""
    df, _ = F.measure(r, ev, COST, hold=hold)
    s = F.summarize(df)
    if s["nw_t"] < 3 or s["mean_excess"] <= 0:
        return s["nw_t"], F.verdict(s, 0.0, MIN_EVENTS)
    df, p = F.measure(r, ev, COST, rng, hold)
    late = float(df.loc[df["year"] >= 2016, "net"].mean())
    return s["nw_t"], F.verdict({**s, "placebo_p": p, "ci95": F.year_ci(df, rng)}, late, MIN_EVENTS)


def plant(r, ev, edge):
    x = r.copy()
    a = x.columns.get_loc(ev["assets"].iloc[0][0])
    x.iloc[ev["b"].to_numpy() + 1, a] += edge
    return x


def shares(v):
    return {"pass": float(np.mean([x == "PASS" for x in v])), "near_miss": float(np.mean([x.startswith("NEAR") for x in v]))}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    us, sha = stats.fetch_french(stats.FF5 + "_daily")
    us.index = pd.DatetimeIndex(us.index)
    us = us[(us.index >= START) & (us.index < HOLDOUT)]
    r = pd.concat([(us["Mkt-RF"] + us["RF"]).rename("stock"), bond_returns(after_holes(fred("DGS20")), us.index).rename("bond")], axis=1).dropna()
    rng = np.random.default_rng(SEED)
    got = [exam(r, *fake_rule(r, rng), rng) for _ in range(N_LUCK)]
    t = np.array([g[0] for g in got])
    best = t[rng.integers(0, len(t), (5000, IDEAS))].max(axis=1)
    res = {"study": "V9", "sha256": sha, "days": len(r), "worthless": {"n": N_LUCK, **shares([g[1] for g in got]), "passes": int(sum(g[1] == "PASS" for g in got)),
           "share_t_over_2": float((t >= 2).mean()), "t_spread": float(t.std())}, f"best_t_of_{IDEAS}": {"median": float(np.median(best)), "p95": float(np.quantile(best, .95))}, "good": {}}
    print(json.dumps(res, indent=1), flush=True)
    for e in EDGES:
        v = []
        for _ in range(N_EDGE):
            ev, hold = fake_rule(r, rng)
            v.append(exam(plant(r, ev, e), ev, hold, rng)[1])
        res["good"][f"{e:.1%}"] = shares(v)
    (out / "V9_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/V9")
    ap.add_argument("--cache")
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
