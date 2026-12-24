"""AUCTION1 (research/prereg/AUCTION1.md): buy long Treasuries at the close of a 10- or 30-year auction, hold five sessions.

Usage: python -m tracks.main.longterm.screen_auction1 [--out research/results/AUCTION1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import stats
from tracks.main.flows import HOLD, measure, periods, summarize, verdict, year_ci
from tracks.main.longterm.screen_widetrend import after_holes, fred, par_bond
from tracks.main.rebal1_study import HOLDOUT, START
from tracks.main.tom1_study import etf_returns

API = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
TERMS = {"10y": (9.4, 10.3), "30y": (29.4, 30.4)}
SEED, COST, MIN_EVENTS, MIN_CORR, CLUSTER_DAYS, MIN_A_YEAR = 20261225, 0.0004, 200, 0.95, 5, 3


def keep_long(rows):
    """Plain 10-year notes and 30-year bonds, new or reopened: one row per auction with its date and term."""
    d = pd.DataFrame(rows)
    d = d[d["security_type"].isin(["Note", "Bond"]) & (d["inflation_index_security"] != "Yes") & (d["floating_rate"] != "Yes")]
    day, end = pd.to_datetime(d["auction_date"], errors="coerce"), pd.to_datetime(d["maturity_date"], errors="coerce")
    years = (end - day).dt.days / 365.25
    out = [pd.DataFrame({"date": day[years.between(a, b)], "term": k}) for k, (a, b) in TERMS.items()]
    return pd.concat(out).drop_duplicates().sort_values(["date", "term"]).reset_index(drop=True)


def events(auctions, days):
    """Auctions at most CLUSTER_DAYS apart are one event, bought at the close of the last one's day. Whole windows only."""
    a = auctions.sort_values("date")
    group = (a["date"].diff().dt.days > CLUSTER_DAYS).cumsum()
    out = []
    for _, g in a.groupby(group):
        d = g["date"].iloc[-1]
        b = days.searchsorted(d)
        if d < START or b >= len(days) or days[b] != d or b + HOLD >= len(days):
            continue
        out.append({"buy": d, "sell": days[b + HOLD], "b": int(b), "terms": "+".join(sorted(set(g["term"]))), "assets": ("bond",), "year": int(d.year)})
    return pd.DataFrame(out)


def fetch():
    q = {"filter": f"auction_date:gte:{START.date()},auction_date:lt:{HOLDOUT.date()}", "page[size]": 10000, "sort": "auction_date"}
    g = requests.get(API, params=q, timeout=120)
    g.raise_for_status()
    j = g.json()
    if j["meta"]["total-pages"] != 1:
        raise RuntimeError("more than one page of auctions")
    return j["data"]


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    us, _ = stats.fetch_french(stats.FF5 + "_daily")
    days = pd.DatetimeIndex(us.index)
    days = days[(days >= START - pd.Timedelta(days=30)) & (days < HOLDOUT)]
    r = par_bond(after_holes(fred("DGS20")), days, 20).rename("bond").to_frame().dropna()
    etf = etf_returns("TLT").rename("bond").to_frame()
    etf = etf[etf.index < HOLDOUT]
    five = r.join(etf, rsuffix="_etf", how="inner").rolling(HOLD).sum().dropna()
    auctions = keep_long(fetch())
    auctions.to_csv(out / "auctions.csv", index=False)
    ev = events(auctions, r.index)
    a_year = ev.groupby("year").size()
    chk = {"bond_5day_corr": float(five.corr().iloc[0, 1]), "auctions": auctions["term"].value_counts().to_dict(), "events": len(ev),
           "events_by_year": {int(k): int(v) for k, v in a_year.items()}, "terms": ev["terms"].value_counts().to_dict()}
    res = {"idea": "AUCTION1", "count": "236 (251 with phase 1)", "data_check": chk}
    print(json.dumps(res, indent=1))
    if chk["bond_5day_corr"] < MIN_CORR or len(ev) < MIN_EVENTS or a_year.reindex(range(1994, 2026)).fillna(0).min() < MIN_A_YEAR:
        res["stopped"] = "data check failed; no event return was computed"
    else:
        rng = np.random.default_rng(SEED)
        df, p = measure(r, ev, COST, rng)
        prim = {**summarize(df), "placebo_p": p, "ci95": year_ci(df, rng)}
        edf, _ = measure(etf, events(auctions, etf.index), COST)
        cum = np.log1p(r["bond"]).cumsum()
        before = (cum - cum.shift(HOLD)).iloc[ev["b"]]                       # the five sessions up to the auction's close
        res |= {"primary": prim, "etf_2016_on": summarize(edf), "verdict": verdict(prim, float(edf["net"].mean()), MIN_EVENTS), "cost_round_trip": COST,
                "periods": periods(df), "by_year": {int(y): float(x["excess"].mean()) for y, x in df.groupby("year")},
                "by_terms": {k: summarize(g) for k, g in df.groupby("terms")},
                "five_sessions_before": {"mean": float(before.mean()), "average_window": float((cum - cum.shift(HOLD)).mean())},
                "deflated_sharpe": stats.deflated_sharpe(df["excess"], 251)}
        df.drop(columns=["b", "assets"]).to_csv(out / "AUCTION1_events.csv", index=False)
    (out / "AUCTION1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/AUCTION1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
