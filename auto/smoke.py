"""Quick crash test for a proposed candidate.py (AUTO2.md Clarification 2026-12-16, AUTO5.md): fit on a small sample
of 2018-2019 events and score the first 40 trading days of 2020, with the same shape and look-ahead checks as the
harness. It prints only "ok" or the error, never a score, so the agent learns nothing about returns from it.

    python -m auto.smoke --events cache/auto2/events.parquet --candidate /tmp/new.py

Exit code 0 = ran cleanly, 1 = crashed (error text on stderr, for auto.agent --repair).
"""
import argparse
import sys
import traceback

import numpy as np
import pandas as pd

from auto.harness import load_candidate
from auto.harness2 import OUTCOME, leak_check

TRAIN_FRAC, TEST_DAYS, SEED = 0.2, 40, 20261216


def slices(events):
    """(train sample, blind test frame) for the smoke run."""
    tr = events[(events["next"] < pd.Timestamp("2019-12-15")) & (events["d"] >= pd.Timestamp("2018-01-01"))]
    tr = tr.sample(frac=TRAIN_FRAC, random_state=SEED) if len(tr) > 2000 else tr
    days = np.sort(events.loc[events["d"].dt.year == 2020, "d"].unique())[:TEST_DAYS]
    te = events[events["d"].isin(days) & (events["kind"] == "real")].reset_index(drop=True)
    blind = te.drop(columns=[c for c in OUTCOME if c in te.columns])
    return tr.drop(columns=["net_long", "net_short"]).reset_index(drop=True), blind


def run(events, path):
    cand = load_candidate(path)
    tr, blind = slices(events)
    m = cand.fit(tr)
    s = np.asarray(cand.score(m, blind), float)
    if s.shape != (len(blind),):
        raise ValueError(f"score() returned shape {s.shape}, need ({len(blind)},)")
    bad = leak_check(cand, m, blind, s, seed=0)
    if bad is not None:
        raise ValueError(f"score() uses rows after a row's own time (cut {bad})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="cache/auto2/events.parquet")
    ap.add_argument("--candidate", required=True)
    a = ap.parse_args()
    try:
        run(pd.read_parquet(a.events), a.candidate)
    except Exception:  # any crash is reported back to the agent
        print(traceback.format_exc()[-2000:], file=sys.stderr)
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()
