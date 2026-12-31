"""BONDFADE1 (research/prereg/BONDFADE1.md): short long Treasuries for a month's first five sessions after stocks beat bonds.

Usage: python -m tracks.main.longterm.screen_bondfade1 [--out research/results/BONDFADE1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main import flows as F
from tracks.main import rebal1_study as R1
from tracks.main.longterm.screen_widetrend import after_holes, fred, par_bond
from tracks.main.tom1_study import etf_returns

SEED, COST, MIN_EVENTS, TRIALS = 20261231, 0.0005, 180, 258
SOURCE_START = pd.Timestamp("2002-08-01")


def events(r, want=("bond",)):
    """Months whose laggard at REBAL1's signal is in `want`; the trade opens at the month's last close. Whole windows only."""
    ev = R1.events(r)
    ev["b"] += R1.HOLD                                     # REBAL1 sells here, at the month's last close
    ev = ev[ev["asset"].isin(want) & (ev["b"] + F.HOLD < len(r))].reset_index(drop=True)
    ev["open"], ev["close"] = r.index[ev["b"]], r.index[ev["b"] + F.HOLD]
    ev["assets"] = [("bond",)] * len(ev)
    return ev.drop(columns=["buy", "sell", "asset"])


def measure_short(r, ev, rng=None):
    """F.measure's statistics for a short: net is minus the bond's return, minus the cost. Both sides of the excess pay it."""
    df, _ = F.measure(r, ev, 0.0)
    df["net"], df["excess"] = -df["net"] - COST, -df["excess"]
    if rng is None:
        return df, None
    # F.measure's p is for a gain at least as big; a short needs the share of placebo sets that fell at least as much
    w, year = F.windows(r, 0.0)["bond"], r.index.year
    free = np.ones(len(r), bool)
    free[ev["b"].to_numpy()] = False
    tot = np.zeros(F.N_PLACEBO)
    for y in ev["year"]:
        tot += w[year == y].mean() - rng.choice(w[(year == y) & free].dropna().to_numpy(), F.N_PLACEBO)
    return df, float((tot / len(df) >= df["excess"].mean()).mean())


def judge(prim, unseen, etf_own):
    if not (unseen["mean_excess"] > 0 and unseen["own_mean_net"] > 0):
        return "FAILED"
    return F.verdict(prim, etf_own, MIN_EVENTS)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    us, _ = stats.fetch_french(stats.FF5 + "_daily")
    mkt = (us["Mkt-RF"] + us["RF"]).rename("stock")
    mkt.index = pd.DatetimeIndex(mkt.index)
    mkt = mkt[(mkt.index >= R1.START - pd.Timedelta(days=30)) & (mkt.index < R1.HOLDOUT)]
    r = pd.concat([mkt, par_bond(after_holes(fred("DGS20")), mkt.index, 20).rename("bond")], axis=1).dropna()
    etf = pd.concat([etf_returns("SPY").rename("stock"), etf_returns("TLT").rename("bond")], axis=1).dropna()
    etf = etf[etf.index < R1.HOLDOUT]
    j = r.join(etf, rsuffix="_etf", how="inner")
    five = j.rolling(F.HOLD).sum().dropna()
    ev = events(r)
    ev = ev[ev["open"] >= R1.START].reset_index(drop=True)
    chk = {"stock_daily_corr": float(j["stock"].corr(j["stock_etf"])), "bond_5day_corr": float(five["bond"].corr(five["bond_etf"])),
           "events": len(ev), "before_source": int((ev["open"] < SOURCE_START).sum()), "first": str(ev["open"].min().date()), "last": str(ev["close"].max().date())}
    res = {"idea": "BONDFADE1", "count": "243 (258 with phase 1)", "data_check": chk}
    print(json.dumps(res, indent=1))
    if chk["stock_daily_corr"] < 0.98 or chk["bond_5day_corr"] < 0.95 or len(ev) < MIN_EVENTS:
        res["stopped"] = "data check failed; no event return was computed"
    else:
        rng = np.random.default_rng(SEED)
        df, p = measure_short(r, ev, rng)
        prim = {**F.summarize(df), "placebo_p": p, "ci95": F.year_ci(df, rng)}
        edf, _ = measure_short(etf, events(etf))
        early = df["open"] < SOURCE_START
        unseen, x, b = F.summarize(df[early]), r["bond"].to_numpy(), ev["b"].to_numpy()
        stock, _ = F.measure(r, ev.assign(assets=[("stock",)] * len(ev)), 0.0004)
        res |= {"primary": prim, "before_source": unseen, "since_source": F.summarize(df[~early]), "etf_2016_on": F.summarize(edf),
                "verdict": judge(prim, unseen, float(edf["net"].mean())), "cost": COST,
                "periods": {**F.periods(df), "2022-2025": F.summarize(df[df["year"] >= 2022])},
                "by_year": {int(y): float(g["excess"].mean()) for y, g in df.groupby("year")},
                "bond_each_session": [float(x[b + i].mean()) for i in range(1, F.HOLD + 1)], "bond_usual_session": float(r["bond"].mean()),
                "every_month": F.summarize(measure_short(r, events(r, ("bond", "stock")))[0]),
                "months_bonds_won": F.summarize(measure_short(r, events(r, ("stock",)))[0]), "stocks_same_windows": F.summarize(stock),
                "deflated_sharpe": stats.deflated_sharpe(df["excess"], TRIALS)}
        df.drop(columns=["b", "assets"]).to_csv(out / "BONDFADE1_events.csv", index=False)
    (out / "BONDFADE1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/BONDFADE1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
