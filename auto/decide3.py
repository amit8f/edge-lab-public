"""AUTO5-AUTO7's keep-or-throw step (research/prereg/AUTO5.md). A proposal is kept only if it passes every gate:

1. it made at least MIN_TRADES trades over 2020-2022,
2. its daily net mean is above 0 in each of 2020, 2021 and 2022,
3. its daily net mean is above 0 at twice the costs,
4. its daily net beats the current best kept candidate's, day by day: mean gain > 0 with Newey-West t >= PAIRED_T.

The trial log keeps the Sharpe for the record, but the agent is shown only "kept" or which gate failed. Each trial's
daily returns go to daily.jsonl next to the log, so effective trial counts and backtest-overfitting checks can be run.

    python -m auto.decide3 --new /tmp/new.py --idea-json /tmp/idea.json --score-json /tmp/score.json \
        --candidate auto/loops/auto5/candidate.py --trials research/results/AUTO5/trials.jsonl
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from auto.harness3 import nw_t
from core.lock import lock_hash, verify

MIN_TRADES, PAIRED_T = 300, 1.5


def gates(res, best_daily):
    """(kept, reason). best_daily None = nothing kept yet (the starting recipe is kept as the baseline)."""
    if res is None:
        return False, "crashed"
    if best_daily is None:
        return True, "baseline"
    if res["trades"] < MIN_TRADES:
        return False, f"too few trades ({res['trades']} < {MIN_TRADES})"
    lost = [y for y, v in sorted(res["per_year"].items()) if v["mean"] <= 0]
    if lost:
        return False, "lost money in " + ", ".join(lost)
    if res["mean_daily_2x"] <= 0:
        return False, "loses at double costs"
    new, old = np.asarray(res["daily"], float), np.asarray(best_daily, float)
    if len(new) != len(old):
        return False, "day count differs from the best (check the harness)"
    diff = new - old
    t = nw_t(diff)
    if diff.mean() <= 0 or t < PAIRED_T:
        return False, "not clearly better than the current best day by day"
    return True, "kept"


def best_daily(daily_file, trials):
    kept = [t["n"] for t in trials if t.get("kept")]
    if not kept or not daily_file.exists():
        return None
    for line in daily_file.read_text().splitlines():
        r = json.loads(line)
        if r["n"] == kept[-1]:
            return r["daily"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--idea-json", required=True)
    ap.add_argument("--score-json", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--trials", required=True)
    a = ap.parse_args()
    tf = Path(a.trials)
    tf.parent.mkdir(parents=True, exist_ok=True)
    df = tf.with_name("daily.jsonl")
    trials = [json.loads(x) for x in tf.read_text().splitlines() if x.strip()] if tf.exists() else []
    idea = json.loads(Path(a.idea_json).read_text() or "{}")
    raw = Path(a.score_json).read_text().strip().splitlines()
    res, err = None, None
    try:
        res = json.loads(raw[-1]) if raw else None
    except json.JSONDecodeError:
        err = (raw[-1] if raw else "")[:300]
    if res is None and err is None:
        err = "no score (crash, timeout or rejected)"
    kept, why = gates(res, best_daily(df, trials))
    src = Path(a.new).read_text()
    n = len(trials)
    summary = {k: v for k, v in res.items() if k not in ("daily", "days_index")} if res else None
    row = {"n": n, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "idea": idea.get("idea", ""),
           "repairs": idea.get("repairs", 0), "score": res.get("sharpe") if res else None, "result": summary,
           "kept": bool(kept), "verdict": why, "error": err, "sha256": hashlib.sha256(src.encode()).hexdigest(),
           "lock": lock_hash(), "lock_ok": not verify()}
    with tf.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    if res:
        with df.open("a") as fh:
            fh.write(json.dumps({"n": n, "daily": res["daily"]}) + "\n")
    if kept and n > 0:
        shutil.copyfile(a.new, a.candidate)
    print(json.dumps({k: row[k] for k in ("n", "kept", "verdict", "idea")}))


if __name__ == "__main__":
    main()
