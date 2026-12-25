"""STACK1 (research/prereg/STACK1.md): half in a 2x stock fund, half in T-bills, and REBAL1's month-end pick on the T-bill half.

Usage: python -m tracks.main.longterm.screen_stack1 [--out research/results/STACK1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main.longterm.screen_slowmix import after_tax, describe, monthly, part, simulate
from tracks.main.longterm.screen_widetrend import after_holes, fred
from tracks.main.rebal1_study import HOLDOUT, START, bond_returns, events
from tracks.main.timing import mean_t
from tracks.main.tom1_study import etf_returns

DRAG, LAGS, EDGE = 0.0119, 6, 0.0063
COLS = ["lev", "stock", "bond"]


def twice(stock, rf, drag=DRAG):
    return 2 * stock - rf - drag / 252


def schedule(r, trade=True):
    """{row: weights from the close before that row}, first row, last row. Columns lev, stock, bond."""
    ev, base = events(r[["stock", "bond"]]), np.array([0.5, 0.0, 0.0])
    ev = ev[ev["buy"] >= START]
    first, last = int(r.index.searchsorted(max(START, r.index[0]))), int(r.index.get_loc(ev["sell"].iloc[-1]))
    out = {first: base}
    for b, sell, pick in zip(ev["b"], ev["sell"], ev["asset"]):
        out[b + 1] = np.array([0.5, 0.5 * (pick == "stock"), 0.5 * (pick == "bond")]) if trade else base
        if (end := r.index.get_loc(sell)) < last:
            out[end + 1] = base
    return out, first, last


def study(r, rf):
    s, a, b = schedule(r)
    book, _ = simulate(r[COLS], rf, s, a, b)
    base, _ = simulate(r[COLS], rf, schedule(r, trade=False)[0], a, b)
    hold = (1 + r["stock"].iloc[a:b + 1]).cumprod()
    return book, base, hold


def summary(book, base, hold, rf):
    diff = monthly(book) - monthly(hold)
    return {"book": describe(book, rf), "base_only": describe(base, rf), "hold": describe(hold, rf), "book_minus_hold": mean_t(diff, LAGS),
            "after_tax_growth": {"book": after_tax(book, True), "hold": after_tax(hold, False)}}


def verdict(long, funds):
    d = long["book_minus_hold"]
    c = {"1_t3": d["mean"] > 0 and d["t"] >= 3, "2_after_tax": long["after_tax_growth"]["book"] > long["after_tax_growth"]["hold"],
         "3_fall": long["book"]["largest_fall"] <= long["hold"]["largest_fall"] + 0.05,
         "4_real_funds": funds["book"]["growth_a_year"] > funds["hold"]["growth_a_year"]}
    near = d["mean"] > 0 and d["t"] >= 1.5 and c["2_after_tax"] and c["3_fall"] and c["4_real_funds"]
    return c, "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    us, sha = stats.fetch_french(stats.FF5 + "_daily")
    us.index = pd.DatetimeIndex(us.index)
    us = us[(us.index >= START - pd.Timedelta(days=30)) & (us.index < HOLDOUT)]
    stock = us["Mkt-RF"] + us["RF"]
    r = pd.concat([twice(stock, us["RF"]).rename("lev"), stock.rename("stock"), bond_returns(after_holes(fred("DGS20")), us.index).rename("bond")], axis=1).dropna()
    rf = us["RF"].reindex(r.index)
    e = pd.concat([etf_returns(s).rename(k) for k, s in {"lev": "SSO", "stock": "SPY", "bond": "TLT"}.items()], axis=1).dropna()
    e = e[e.index < HOLDOUT]
    rfe = rf.reindex(e.index)
    j = r.join(e, rsuffix="_etf", how="inner")
    five, made = j.rolling(5).sum().dropna(), twice(e["stock"], rfe)
    grow = lambda x: float((1 + x).prod() ** (252 / len(x)) - 1)
    chk = {"stock_daily": float(j["stock"].corr(j["stock_etf"])), "bond_daily": float(j["bond"].corr(j["bond_etf"])), "bond_5day": float(five["bond"].corr(five["bond_etf"])),
           "lev_daily": float(made.corr(e["lev"])), "lev_growth_gap": grow(made) - grow(e["lev"]), "missing_tbill_days": int(rfe.isna().sum())}
    res = {"idea": "STACK1", "count": "240 (255 with phase 1)", "sha256": sha, "data_check": chk}
    print(json.dumps(res, indent=1))
    if (chk["stock_daily"] < 0.98 or chk["bond_daily"] < 0.90 or chk["bond_5day"] < 0.95 or chk["lev_daily"] < 0.99 or abs(chk["lev_growth_gap"]) > 0.0075
            or chk["missing_tbill_days"]):
        res["stopped"] = "data check failed; no strategy return was computed"
    else:
        eqs, feqs = study(r, rf), study(e, rfe)
        long, funds = summary(*eqs, rf), summary(*feqs, rfe)
        c, v = verdict(long, funds)
        cut = lambda a, b: summary(*(part(x, a, b) for x in eqs), rf)
        year = lambda x: {int(y): float(g) for y, g in (1 + monthly(x)).groupby(monthly(x).index.year).prod().sub(1).items()}
        inside = np.zeros(len(r), bool)
        for b in events(r[["stock", "bond"]])["b"]:
            inside[b + 1:b + 6] = True
        weaker = r.assign(**{k: r[k] - inside * EDGE / 2 / 5 for k in ("stock", "bond")})       # only the traded half loses it: the 2x fund is untouched
        half = simulate(weaker[COLS], rf, *schedule(r))[0]
        res |= {"verdict": v, "conditions": c, "long": long, "funds_2016_on": funds, "periods": {"1993-2009": cut("1993-11-01", "2009-12-31"), "2010-2025": cut("2010-01-01", "2025-09-30")},
                "half_the_edge": {"book": describe(half, rf), "after_tax_growth": after_tax(half, True)}, "by_year": {"book": year(eqs[0]), "hold": year(eqs[2])},
                "by_year_funds": {"book": year(feqs[0]), "hold": year(feqs[2])},
                "deflated_sharpe_of_difference": stats.deflated_sharpe(monthly(eqs[0]) - monthly(eqs[2]), 255)}
    (out / "STACK1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/STACK1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
