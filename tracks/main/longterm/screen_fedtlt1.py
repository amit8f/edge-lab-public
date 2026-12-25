"""FEDTLT1 (research/prereg/FEDTLT1.md): hold long Treasuries for the three sessions around each scheduled Fed meeting.

Usage: python -m tracks.main.longterm.screen_fedtlt1 [--out research/results/FEDTLT1]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import stats
from tracks.main import flows as F
from tracks.main.longterm.screen_thresh1 import month_end_days
from tracks.main.longterm.screen_widetrend import after_holes, fred, par_bond
from tracks.main.rebal1_study import HOLDOUT
from tracks.main.tom1_study import etf_returns

PAGE = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{}.htm"
FILES = ["research/macro_dates_2019_2023.csv", "research/macro_dates_2024_2025.csv"]
SEED, COST, BEFORE, HOLD, MIN_EVENTS, TRIALS = 20261226, 0.0004, 2, 3, 200, 253
START, SEEN = pd.Timestamp("1994-02-01"), range(2019, 2024)
MONTHS = ("January February March April May June July August September October November December "
          "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Sept").split()
MEETING = re.compile(r"([A-Z][a-z]+)(?:/([A-Z][a-z]+))?\s+(\d{1,2})(?:\s*[-\u2013]\s*(?:([A-Z][a-z]+)\s+)?(\d{1,2}))?\s*,?\s+Meeting\s*[-\u2013]\s*(\d{4})")


def meetings(html):
    """Last day of each scheduled meeting named on one of the Fed's yearly pages ("January 31-February 1 Meeting - 1995")."""
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html).replace("&nbsp;", " ").replace("&ndash;", "-"))
    out = set()
    for m1, slash, d1, m2, d2, year in MEETING.findall(text):
        month = m2 or slash or m1
        if month in MONTHS:
            out.add(pd.Timestamp(f"{month[:3]} {d2 or d1} {year}"))
    return sorted(d for d in out if d + pd.Timedelta(days=1) not in out)        # an extra session the day before the regular one (Amendment 1)


def fed_dates():
    out = []
    for y in range(1994, 2019):
        g = requests.get(PAGE.format(y), timeout=60, headers={"User-Agent": "Mozilla/5.0 (research script)"})
        g.raise_for_status()
        out += [d for d in meetings(g.text) if d.year == y]
    for f in FILES:
        d = pd.read_csv(f)
        out += list(pd.to_datetime(d.loc[(d["event"] == "FOMC") & d["scheduled"], "date"]))
    return pd.DatetimeIndex(sorted(set(out)))


def events(dates, days):
    """Bought at the close BEFORE sessions ahead of the meeting's last day. Whole windows only."""
    out = []
    for d in dates:
        i = days.searchsorted(d)
        if d < START or i >= len(days) or days[i] != d or i < BEFORE or i - BEFORE + HOLD >= len(days):
            continue
        out.append({"meeting": d, "buy": days[i - BEFORE], "sell": days[i - BEFORE + HOLD], "b": int(i - BEFORE), "assets": ("bond",), "year": int(d.year)})
    return pd.DataFrame(out)


def checked(dates, days):
    n = pd.Series(dates.year).value_counts()
    ok = all(n.get(y, 0) == 8 for y in range(1994, 2019)) and all(n.get(y, 0) >= 7 for y in range(2019, 2025)) and n.get(2025, 0) >= 6
    off = [str(d.date()) for d in dates if START <= d <= days[-1] and d not in days]
    return bool(ok and not off), {"by_year": {int(k): int(v) for k, v in n.sort_index().items()}, "not_trading_days": off}


def judge(prim, unseen, etf_own):
    v = F.verdict(prim, etf_own, MIN_EVENTS)
    if v == "PASS" and not (unseen["nw_t"] >= 2 and unseen["own_mean_net"] > 0):
        v = "NEAR-MISS (rule 19)"
    return "FAILED" if v != "FAILED" and unseen["own_mean_net"] <= 0 else v


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    us, _ = stats.fetch_french(stats.FF5 + "_daily")
    days = pd.DatetimeIndex(us.index)
    days = days[(days >= "1993-10-01") & (days < HOLDOUT)]
    r = par_bond(after_holes(fred("DGS20")), days, 20).rename("bond").to_frame().dropna()
    etf = etf_returns("TLT").rename("bond").to_frame()
    etf = etf[etf.index < HOLDOUT]
    five = r.join(etf, rsuffix="_etf", how="inner").rolling(5).sum().dropna()
    dates = fed_dates()
    dates = dates[dates < HOLDOUT]
    ok, chk = checked(dates, r.index)
    chk["bond_5day_corr"] = float(five.corr().iloc[0, 1])
    ev = events(dates, r.index)
    chk["events"] = len(ev)
    res = {"idea": "FEDTLT1", "count": "238 (253 with phase 1)", "data_check": chk}
    print(json.dumps(res, indent=1))
    if not ok or chk["bond_5day_corr"] < 0.95 or len(ev) < MIN_EVENTS:
        res["stopped"] = "data check failed; no event return was computed"
    else:
        rng = np.random.default_rng(SEED)
        df, p = F.measure(r, ev, COST, rng, HOLD)
        prim = {**F.summarize(df), "placebo_p": p, "ci95": F.year_ci(df, rng)}
        edf, _ = F.measure(etf, events(dates, etf.index), COST, hold=HOLD)
        unseen = F.summarize(df[~df["year"].isin(SEEN)])
        me = month_end_days(r.index)
        clear = np.array([not me[b + 1:b + 1 + HOLD].any() for b in ev["b"]])
        x, usual = r["bond"].to_numpy(), float(r["bond"].mean())
        res |= {"primary": prim, "without_2019_2023": unseen, "etf_2016_on": F.summarize(edf), "cost_round_trip": COST,
                "verdict": judge(prim, unseen, float(edf["net"].mean())), "periods": {**F.periods(df), "2022-2025": F.summarize(df[df["year"] >= 2022])},
                "by_year": {int(y): float(g["excess"].mean()) for y, g in df.groupby("year")}, "outside_rebal1_days": F.summarize(df[clear]),
                "each_session": {k: float(x[ev["b"].to_numpy() + i].mean()) for i, k in enumerate(("day_before", "meeting_day", "day_after"), 1)}, "usual_session": usual,
                "deflated_sharpe": stats.deflated_sharpe(df["excess"], TRIALS)}
        df.drop(columns=["b", "assets"]).to_csv(out / "FEDTLT1_events.csv", index=False)
    (out / "FEDTLT1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/FEDTLT1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
