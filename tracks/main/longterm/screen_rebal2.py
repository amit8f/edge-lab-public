"""REBAL2 (research/prereg/REBAL2.md): REBAL1's month-end rule on European, Japanese and Asia-Pacific stocks.

Usage: python -m tracks.main.longterm.screen_rebal2 [--out research/results/REBAL2]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main.flows import HOLD, measure, periods, summarize, verdict, year_ci
from tracks.main.longterm.screen_slowmix import on_days
from tracks.main.longterm.screen_widetrend import after_holes, fred, par_bond
from tracks.main.rebal1_study import HOLDOUT, SIGNAL_DAYS, START
from tracks.main.tom1_study import etf_returns

REGIONS = {"europe": ("Europe_3_Factors_Daily", "VGK"), "japan": ("Japan_3_Factors_Daily", "EWJ"), "pacific": ("Asia_Pacific_ex_Japan_3_Factors_Daily", "EPP")}
SEED, COST, MIN_EVENTS, MIN_CORR = 20261224, 0.0010, 150, 0.85


def events(r, regions=tuple(REGIONS)):
    """One row per whole month in which at least one region lagged the bond to the signal day: those regions, held the last HOLD sessions.
    `us_in` says whether REBAL1 itself was in stocks that month (US stocks lagged the bond)."""
    logr, days = np.log1p(r), r.index
    per, out, months = days.to_period("M"), [], 0
    for m in per.unique()[1:]:
        ix = np.flatnonzero(per == m)
        n = len(ix)
        if n < HOLD + 8 or days[ix[-1]] < START:
            continue
        months += 1
        k = min(SIGNAL_DAYS, n - HOLD - 1)
        s = logr.iloc[ix[:k]].sum()
        lag = tuple(c for c in regions if s[c] < s["bond"])
        if lag:
            b = int(ix[n - HOLD - 1])
            out.append({"month": str(m), "signal": days[ix[k - 1]], "buy": days[b], "sell": days[ix[-1]], "b": b, "assets": lag,
                        "us_in": bool(s["us"] < s["bond"]), "year": int(m.year)})
    return pd.DataFrame(out), months


def load():
    us, _ = stats.fetch_french(stats.FF5 + "_daily")
    us.index = pd.DatetimeIndex(us.index)
    us = us[(us.index >= START - pd.Timedelta(days=30)) & (us.index < HOLDOUT)]
    days = us.index
    r = {"us": us["Mkt-RF"] + us["RF"], "bond": par_bond(after_holes(fred("DGS20")), days, 20)}
    for k, (name, _) in REGIONS.items():
        f, _ = stats.fetch_french(name)
        f.index = pd.DatetimeIndex(f.index)
        r[k] = on_days((f["Mkt-RF"] + f["RF"])[lambda s: s.index < HOLDOUT], days)
    etf = {"us": etf_returns("SPY"), "bond": etf_returns("TLT"), **{k: etf_returns(s) for k, (_, s) in REGIONS.items()}}
    etf = pd.DataFrame(etf).dropna()
    return pd.DataFrame(r).dropna(), etf[etf.index < HOLDOUT]


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    r, etf = load()
    five = r.join(etf, rsuffix="_etf", how="inner").rolling(HOLD).sum().dropna()
    chk = {c: float(five[c].corr(five[c + "_etf"])) for c in r}
    res = {"idea": "REBAL2", "count": "235 (250 with phase 1)", "from": str(r.index[0].date()), "to": str(r.index[-1].date()), "data_check_5day": chk}
    ev, months = events(r)
    res["funnel"] = {"months": months, "events": len(ev), "with_europe": int(sum("europe" in a for a in ev["assets"])), "with_japan": int(sum("japan" in a for a in ev["assets"])),
                     "with_pacific": int(sum("pacific" in a for a in ev["assets"])), "rebal1_not_in_stocks": int((~ev["us_in"]).sum())}
    print(json.dumps(res, indent=1))
    if min(chk.values()) < MIN_CORR:
        res["stopped"] = "data check failed; no event return was computed"
    else:
        rng = np.random.default_rng(SEED)
        df, p = measure(r, ev, COST, rng)
        prim = {**summarize(df), "placebo_p": p, "ci95": year_ci(df, rng)}
        eev, _ = events(etf)
        edf, _ = measure(etf, eev, COST)
        us = measure(r, ev.assign(assets=[("us",)] * len(ev)), COST)[0]
        lead, _ = events(r.assign(**{c: -r[c] for c in REGIONS}, bond=-r["bond"], us=-r["us"]))    # regions that led the bond
        res |= {"primary": prim, "etf_2016_on": summarize(edf), "verdict": verdict(prim, float(edf["net"].mean()), MIN_EVENTS), "cost_round_trip": COST,
                "periods": periods(df), "by_year": {int(y): float(x["excess"].mean()) for y, x in df.groupby("year")},
                "by_region": {c: summarize(measure(r, events(r, (c,))[0], COST)[0]) for c in REGIONS},
                "months_rebal1_was_not_in_stocks": summarize(df[~df["us_in"]]), "months_rebal1_was_in_stocks": summarize(df[df["us_in"]]),
                "corr_with_us_stocks_same_days": float(df["net"].corr(us["net"])), "regions_that_led": summarize(measure(r, lead, COST)[0]),
                "minus_us_stocks_same_days": summarize(df.assign(excess=df["excess"] - us["excess"], net=df["net"] - us["net"])),
                "deflated_sharpe": stats.deflated_sharpe(df["excess"], 250)}
        df.drop(columns="b").assign(assets=df["assets"].map("+".join)).to_csv(out / "REBAL2_events.csv", index=False)
    (out / "REBAL2_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/REBAL2")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
