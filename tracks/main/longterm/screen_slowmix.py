"""SLOWMIX1 (research/prereg/SLOWMIX1.md): one book that follows 12-month trends in stocks, foreign stocks and bonds, and
holds REBAL1's pick over each month's last five sessions. Compared with just holding US stocks.

Usage: python -m tracks.main.longterm.screen_slowmix [--out research/results/SLOWMIX1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import stats
from tracks.main.rebal1_study import HOLD, HOLDOUT, bond_returns, events
from tracks.main.sector2_study import FRED, parse_fred
from tracks.main.tom1_study import etf_returns

DEV = "Developed_ex_US_3_Factors"
COST, LAGS, LOOKBACK, TAX = 0.0002, 6, 12, 0.25
FUNDS = {"stock": "SPY", "dev": "EFA", "bond": "TLT", "gold": "GLD"}
CHECKS = {"stock_daily": 0.98, "bond_daily": 0.90, "dev_daily": 0.60, "dev_5day": 0.90}


def on_days(r, days):
    """Returns r moved onto `days`: a return on another calendar's day is added to the next of `days`."""
    lev = np.log1p(r).cumsum()
    lev = lev.reindex(lev.index.union(days)).ffill().reindex(days)
    return np.expm1(lev.diff())


def month_ends(index):
    """{month: position of its last row}"""
    per = index.to_period("M")
    return {m: int(np.flatnonzero(per == m)[-1]) for m in per.unique()}


def trend_on(r, rf):
    """{month: 0/1 per asset}: held during that month because the 12 months up to its start beat T-bills."""
    lev, cash, ends = np.log1p(r).cumsum().to_numpy(), np.log1p(rf).cumsum().to_numpy(), month_ends(r.index)
    out = {}
    for m, _ in ends.items():
        a, b = ends.get(m - 1), ends.get(m - 1 - LOOKBACK)
        if a is not None and b is not None:
            out[m] = (lev[a] - lev[b] > cash[a] - cash[b]).astype(float)
    return out


def schedule(r, rf, kind):
    """{row: weights to hold from the close before that row}, from the first month with a trend signal.
    kind: book, trend, notrend, monthend, basket or hold."""
    k, cols = r.shape[1], list(r.columns)
    on, ends = trend_on(r, rf), month_ends(r.index)
    ev = events(r)
    pick = dict(zip(ev["month"], zip(ev["b"], ev["asset"])))
    out = {}
    for m, sig in on.items():
        first, last = ends[m - 1] + 1, ends[m]
        if str(m) not in pick:                      # a cut-off last month
            continue
        b, asset = pick[str(m)]
        one = np.array([float(c == asset) for c in cols])
        if kind == "hold":
            if not out:
                out[first] = np.array([float(c == "stock") for c in cols])
        elif kind == "basket":
            out[first] = np.ones(k) / k
        elif kind == "trend":
            out[first + 1] = sig / k
        else:
            mid = {"book": sig / k, "notrend": np.ones(k) / k, "monthend": np.zeros(k)}[kind]
            out[first], out[first + 1], out[b + 1] = np.zeros(k), mid, one
        end = last
    return out, min(ends[m - 1] + 1 for m in on if str(m) in pick), end


def simulate(r, rf, sched, start, end, cost=COST):
    """Daily value of $1 from row `start` to `end`: positions drift, trades happen only on scheduled rows, idle money earns rf."""
    R, f = r.to_numpy(), rf.to_numpy()
    pos, cash, eq, orders = np.zeros(R.shape[1]), 1.0, [], 0
    for d in range(start, end + 1):
        if d in sched:
            total = cash + pos.sum()
            new = sched[d] * total
            moved = np.abs(new - pos)
            orders += int((moved > 1e-3 * total).sum())
            total -= cost * moved.sum()
            pos = sched[d] * total
            cash = total - pos.sum()
        pos, cash = pos * (1 + R[d]), cash * (1 + f[d])
        eq.append(cash + pos.sum())
    return pd.Series(eq, index=r.index[start:end + 1]), orders


def monthly(eq):
    last = eq.groupby(eq.index.to_period("M")).last()
    return (last / last.shift(1).fillna(1.0)) - 1


def describe(eq, rf):
    d = eq.pct_change().fillna(eq.iloc[0] - 1)
    x = d - rf.reindex(d.index)
    v = np.r_[1.0, eq.to_numpy()]
    years = len(monthly(eq)) / 12
    return {"growth_a_year": float(eq.iloc[-1] ** (1 / years) - 1), "swing_a_year": float(d.std() * np.sqrt(252)),
            "sharpe": float(x.mean() / x.std() * np.sqrt(252)), "largest_fall": float((1 - v / np.maximum.accumulate(v)).max())}


def part(eq, a, b):
    """A stretch of eq restarted at 1."""
    s = eq[(eq.index >= a) & (eq.index <= b)]
    before = eq[eq.index < a]
    return s / (before.iloc[-1] if len(before) else 1.0)


def after_tax(eq, yearly):
    """Growth a year after 25% tax: on each year's gain with losses carried forward (yearly), or once at the end."""
    years = len(monthly(eq)) / 12
    if not yearly:
        g = eq.iloc[-1] - 1
        return float((eq.iloc[-1] - TAX * max(g, 0)) ** (1 / years) - 1)
    val, carry, prev = 1.0, 0.0, 1.0
    for _, e in eq.groupby(eq.index.year).last().items():
        gain = val * (e / prev - 1)
        base = gain + carry
        val, carry, prev = val + gain - TAX * max(base, 0), min(base, 0), e
    return float(val ** (1 / years) - 1)


def alpha(eq, r, rf):
    """Monthly return over T-bills on the assets' returns over T-bills."""
    y = monthly(eq)
    comp = lambda x: np.expm1(np.log1p(x).groupby(x.index.to_period("M")).sum()).reindex(y.index)
    f = comp(rf)
    return stats.ols_hac(y - f, comp(r).sub(f, axis=0), LAGS)


def study(r, rf, cost=COST):
    eqs, orders = {}, {}
    for kind in ("book", "trend", "monthend", "hold", "basket", "notrend"):
        s, a, b = schedule(r, rf, kind)
        eqs[kind], orders[kind] = simulate(r, rf, s, a, b, cost)
    n = len(monthly(eqs["book"]))
    res = {"months": n, "from": str(eqs["book"].index[0].date()), "to": str(eqs["book"].index[-1].date()),
           "all": {k: describe(e, rf) for k, e in eqs.items()}, "alpha": alpha(eqs["book"], r, rf),
           "alpha_trend_alone": alpha(eqs["trend"], r, rf), "alpha_monthend_alone": alpha(eqs["monthend"], r, rf),
           "orders_a_year": {k: 12 * v / n for k, v in orders.items()},
           "after_tax_growth": {"book": after_tax(eqs["book"], True), "hold": after_tax(eqs["hold"], False)}}
    return res, eqs


def verdict(long, funds, tbill_growth):
    b, h, nt = (long["all"][k] for k in ("book", "hold", "notrend"))
    c = {"1_beats_holding": b["growth_a_year"] > h["growth_a_year"] and b["largest_fall"] < h["largest_fall"],
         "2_alpha_t3": long["alpha"]["alpha"] > 0 and long["alpha"]["t"] >= 3,
         "3_trend_helps": b["sharpe"] > nt["sharpe"],
         "4_real_funds": funds["all"]["book"]["growth_a_year"] > tbill_growth and funds["alpha"]["alpha"] > 0}
    if all(c.values()):
        return c, "PASS"
    rest = c["1_beats_holding"] and c["3_trend_helps"] and c["4_real_funds"]
    return c, "NEAR-MISS (rule 19)" if rest and long["alpha"]["alpha"] > 0 and long["alpha"]["t"] >= 1.5 else "FAILED"


def load():
    us, sha = stats.fetch_french(stats.FF5 + "_daily")
    dev, sha2 = stats.fetch_french(DEV + "_Daily")
    us.index, dev.index = pd.DatetimeIndex(us.index), pd.DatetimeIndex(dev.index)
    us = us[(us.index >= "1993-10-01") & (us.index < HOLDOUT)]
    g = requests.get(FRED.format("DGS20"), timeout=60)
    g.raise_for_status()
    r = pd.concat([(us["Mkt-RF"] + us["RF"]).rename("stock"), on_days(dev["Mkt-RF"] + dev["RF"], us.index).rename("dev"),
                   bond_returns(parse_fred(g.text, "DGS20").dropna(), us.index).rename("bond")], axis=1).dropna()
    etf = pd.concat([etf_returns(s).rename(k) for k, s in FUNDS.items()], axis=1).dropna()
    return r, etf[etf.index < HOLDOUT], us["RF"], {"us": sha, "dev": sha2}


def data_check(r, etf):
    j = r.join(etf, rsuffix="_etf", how="inner")
    five = j.rolling(HOLD).sum().dropna()
    out = {f"{k}_daily": float(j[k].corr(j[k + "_etf"])) for k in ("stock", "bond", "dev")}
    return {**out, "dev_5day": float(five["dev"].corr(five["dev_etf"])), "days": int(len(j))}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    r, etf, rf, sha = load()
    chk = data_check(r, etf)
    print("data check:", json.dumps(chk))
    res = {"idea": "SLOWMIX1", "sha256": sha, "data_check": chk}
    if any(not chk[k] >= v for k, v in CHECKS.items()):
        res["stopped"] = "data check failed; no strategy return was computed"
    else:
        rf_e = rf.reindex(etf.index).fillna(0.0)
        long, eqs = study(r, rf.reindex(r.index))
        funds, feqs = study(etf, rf_e)
        fb = feqs["book"]
        tb = float(np.prod(1 + rf_e[(rf_e.index >= fb.index[0]) & (rf_e.index <= fb.index[-1])]) ** (12 / funds["months"]) - 1)
        c, v = verdict(long, funds, tb)
        cuts = {"1994-2009": ("1994-11-01", "2009-12-31"), "2010-2025": ("2010-01-01", "2025-09-30"), "2017-2025": ("2017-02-01", "2025-09-30")}
        year = lambda e: {int(y): float(x) for y, x in (1 + monthly(e)).groupby(monthly(e).index.year).prod().sub(1).items()}
        res.update({"verdict": v, "conditions": c, "long": long, "funds": funds, "tbills_growth_funds_period": tb,
                    "periods": {n: {k: describe(part(e, a, b), rf) for k, e in eqs.items()} for n, (a, b) in cuts.items()},
                    "by_year": {"book": year(eqs["book"]), "hold": year(eqs["hold"])},
                    "by_year_funds": {"book": year(feqs["book"]), "hold": year(feqs["hold"])},
                    "at_other_costs": {str(x): {**study(r, rf.reindex(r.index), x)[0]["all"]["book"]} for x in (0.0005, 0.001)},
                    "dollars_a_year_on_5000": {k: 5000 * long["all"][k]["growth_a_year"] for k in ("book", "hold")}})
    (out / "SLOWMIX1_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/SLOWMIX1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
