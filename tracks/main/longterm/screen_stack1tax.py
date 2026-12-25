"""STACK1, POST-HOC (decides nothing, not counted): what is left after tax on gains actually taken, and how much of REBAL1's edge the book needs.

Tax: 25% on each year's realised gains (average cost, T-bill interest and a 1.5% yearly dividend included, losses carried forward), paid from the book on
the year's last day; everything is sold and taxed at the end. Holding pays on dividends every year and on its gain at the end.

Usage: python -m tracks.main.longterm.screen_stack1tax [--out research/results/STACK1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main.longterm import screen_stack1 as ST
from tracks.main.longterm.screen_widetrend import after_holes, fred
from tracks.main.rebal1_study import HOLDOUT, START, bond_returns, events

TAX, DIVIDEND, COST = 0.25, 0.015, 0.0002


def taxed(r, rf, sched, start, end, cost=COST, tax=TAX, dividend=DIVIDEND):
    """Final value of $1 after tax. `dividend`: the yearly part of the stock columns' return that is paid out (the 2x fund pays about none)."""
    R, f, year = r.to_numpy(), rf.to_numpy(), r.index.year
    pays = np.array([dividend / 252 if c == "stock" else 0.0 for c in r.columns])
    pos, basis, cash, gain, carry = np.zeros(R.shape[1]), np.zeros(R.shape[1]), 1.0, 0.0, 0.0
    for d in range(start, end + 1):
        if d in sched:
            total = cash + pos.sum()
            total -= cost * np.abs(sched[d] * total - pos).sum()
            new = sched[d] * total
            sold = np.maximum(pos - new, 0)
            part = np.divide(sold, pos, out=np.zeros_like(pos), where=pos > 0)
            gain += (sold - part * basis).sum()
            basis = basis * (1 - part) + np.maximum(new - pos, 0)
            pos, cash = new, total - new.sum()
        paid = pos * pays
        gain += paid.sum() + cash * f[d]
        basis = basis + paid                                         # reinvested
        pos, cash = pos * (1 + R[d]), cash * (1 + f[d])
        if d == end or year[d + 1] != year[d]:
            if d == end:
                gain += (pos - basis).sum()
            base = gain + carry
            due, carry, gain = tax * max(base, 0), min(base, 0), 0.0
            share = due / (cash + pos.sum())                          # taken evenly from everything held
            gain += share * (pos - basis).sum() if d != end else 0.0
            pos, basis, cash = pos * (1 - share), basis * (1 - share), cash * (1 - share)
    return float(cash + pos.sum())


def weaker(r, keep):
    """REBAL1's average edge (0.63% a trade) cut to `keep` of itself, over five sessions, in what the T-bill half buys."""
    inside = np.zeros(len(r), bool)
    for b in events(r[["stock", "bond"]])["b"]:
        inside[b + 1:b + 6] = True
    return r.assign(**{k: r[k] - inside * ST.EDGE * (1 - keep) / 5 for k in ("stock", "bond")})


def table(r, rf):
    s, a, b = ST.schedule(r)
    years = (b - a + 1) / 252
    grow = lambda v: v ** (1 / years) - 1
    hold = grow(taxed(r, rf, {a: np.array([0.0, 1.0, 0.0])}, a, b, 0.0))
    return {"hold": hold, "book_by_share_of_edge_kept": {f"{k:.0%}": grow(taxed(weaker(r, k)[ST.COLS], rf, s, a, b)) for k in (1.0, 0.8, 0.66, 0.5, 0.39, 0.25, 0.0)}}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    us, _ = stats.fetch_french(stats.FF5 + "_daily")
    us.index = pd.DatetimeIndex(us.index)
    us = us[(us.index >= START - pd.Timedelta(days=30)) & (us.index < HOLDOUT)]
    stock = us["Mkt-RF"] + us["RF"]
    r = pd.concat([ST.twice(stock, us["RF"]).rename("lev"), stock.rename("stock"), bond_returns(after_holes(fred("DGS20")), us.index).rename("bond")], axis=1).dropna()[ST.COLS]
    rf = us["RF"].reindex(r.index)
    late = r.index >= "2009-12-01"
    res = {"study": "STACK1 after tax, post-hoc", "growth_a_year_after_tax": {"1993-2025": table(r, rf), "2010-2025": table(r[late], rf[late])}}
    (out / "STACK1_tax_posthoc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/STACK1")
    ap.add_argument("--cache")
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
