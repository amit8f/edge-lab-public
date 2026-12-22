"""REBAL1 (research/prereg/REBAL1.md): over a month's last five sessions, hold whichever of stocks and bonds lagged.

One stage, "measure". Stocks: Ken French's daily market return. Bonds: a 20-year par Treasury revalued daily from
FRED's DGS20. SPY and TLT (Alpaca SIP, adjustment=all, 2016 on) are the data check and the tradability check.

Usage: python -m tracks.main.rebal1_study --stage measure --out research/results/REBAL1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import stats
from tracks.main.longterm.stats import nw_tstat
from tracks.main.sector2_study import FRED, parse_fred
from tracks.main.tom1_study import etf_returns

SEED, N_PLACEBO, N_BOOT, LAGS, COST = 20261222, 10_000, 10_000, 3, 0.0004
HOLD, SIGNAL_DAYS = 5, 15
START, HOLDOUT = pd.Timestamp("1993-11-01"), pd.Timestamp("2025-10-01")
MIN_EVENTS = 300


def bond_returns(y, days):
    """Daily total return of a 20-year bond bought at par at the last close. y: yields in percent by date."""
    y = (y.reindex(y.index.union(days)).ffill().reindex(days) / 100).to_numpy()
    y0, y1 = y[:-1], y[1:]
    disc = (1 + y1 / 2) ** -40
    price = y0 / y1 * (1 - disc) + disc
    gap = np.diff(days.to_numpy()) / np.timedelta64(1, "D")
    return pd.Series(price - 1 + y0 * gap / 365, index=days[1:])


def events(r):
    """One row per whole month of the two-column return frame r (stock, bond): the lagging asset and its window."""
    logr, days = np.log1p(r[["stock", "bond"]].to_numpy()), r.index
    per = days.to_period("M")
    out = []
    for m in per.unique()[1:]:                  # the first month has no previous close to start from
        ix = np.flatnonzero(per == m)
        n = len(ix)
        if n < HOLD + 8:                        # a cut-off month
            continue
        k = min(SIGNAL_DAYS, n - HOLD - 1)
        s = logr[ix[:k]].sum(axis=0)
        out.append({"month": str(m), "signal": days[ix[k - 1]], "buy": days[ix[n - HOLD - 1]], "sell": days[ix[-1]],
                    "b": int(ix[n - HOLD - 1]), "asset": "stock" if s[0] < s[1] else "bond", "year": int(m.year)})
    return pd.DataFrame(out)


def windows(r):
    """Net return of buying each asset at each day's close and selling HOLD sessions later (NaN past the end)."""
    cum = np.log1p(r[["stock", "bond"]]).cumsum()
    return np.expm1(cum.shift(-HOLD) - cum) - COST


def measure(r, ev, rng=None):
    """Per-event net and same-asset same-year excess; with rng also the placebo p-value."""
    w = windows(r)
    year = r.index.year
    is_buy = np.zeros(len(r), bool)
    is_buy[ev["b"].to_numpy()] = True
    df = ev.copy()
    df["net"] = [w[a].iloc[b] for a, b in zip(ev["asset"], ev["b"])]
    base = {(y, a): w[a][year == y].mean() for y in df["year"].unique() for a in ("stock", "bond")}
    df["excess"] = df["net"] - [base[k] for k in zip(df["year"], df["asset"])]
    p = None
    if rng is not None:
        tot = np.zeros(N_PLACEBO)
        for y, a in zip(df["year"], df["asset"]):
            pool = w[a][(year == y) & ~is_buy].dropna().to_numpy()
            tot += rng.choice(pool, N_PLACEBO) - base[(y, a)]
        p = float((tot / len(df) >= df["excess"].mean()).mean())
    return df, p


def summarize(df):
    if len(df) < 5:
        return {"n": int(len(df))}
    m, _, t = nw_tstat(df["excess"].to_numpy(), LAGS)
    return {"n": int(len(df)), "mean_excess": float(m), "nw_t": float(t), "own_mean_net": float(df["net"].mean()),
            "hit_rate": float((df["net"] > 0).mean())}


def year_ci(df, rng):
    """95% CI of the mean excess from resampling whole calendar years."""
    g = df.groupby("year")["excess"].agg(["sum", "count"]).to_numpy()
    d = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(axis=1)
    return [float(x) for x in np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5])]


def verdict(prim, etf_own):
    core = prim["mean_excess"] > 0 and prim["own_mean_net"] > 0
    if (core and prim["n"] >= MIN_EVENTS and prim["nw_t"] >= 3 and prim["placebo_p"] < 0.01 and prim["ci95"][0] > 0
            and etf_own > 0):
        return "PASS"
    return "NEAR-MISS (rule 19)" if core and prim["nw_t"] >= 1.5 else "FAIL"


def variant(r, ev, asset):
    """The same windows with another asset choice (exploratory)."""
    e = ev.copy()
    e["asset"] = asset
    return summarize(measure(r, e)[0])


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    ffd, sha = stats.fetch_french(stats.FF5 + "_daily")
    mkt = ffd["Mkt-RF"] + ffd["RF"]
    mkt.index = pd.DatetimeIndex(mkt.index)
    mkt = mkt[(mkt.index >= START - pd.Timedelta(days=30)) & (mkt.index < HOLDOUT)]
    g = requests.get(FRED.format("DGS20"), timeout=60)
    g.raise_for_status()
    bond = bond_returns(parse_fred(g.text, "DGS20").dropna(), mkt.index)
    r = pd.concat([mkt.rename("stock"), bond.rename("bond")], axis=1).dropna()
    etf = pd.concat([etf_returns("SPY").rename("stock"), etf_returns("TLT").rename("bond")], axis=1).dropna()
    etf = etf[etf.index < HOLDOUT]

    j = r.join(etf, rsuffix="_etf", how="inner")
    five = j.rolling(HOLD).sum().dropna()
    chk = {"stock_daily": float(j["stock"].corr(j["stock_etf"])), "bond_daily": float(j["bond"].corr(j["bond_etf"])),
           "bond_5day": float(five["bond"].corr(five["bond_etf"])), "days": int(len(j))}
    print("data check:", json.dumps(chk))
    res = {"idea": "REBAL1", "french_sha256": sha, "data_check": chk}
    if chk["stock_daily"] < 0.98 or chk["bond_daily"] < 0.90 or chk["bond_5day"] < 0.95:
        res["stopped"] = "data check failed; no event return was computed"
        (out / "REBAL1_result.json").write_text(json.dumps(res, indent=2))
        print(res["stopped"])
        return

    ev = events(r)
    ev = ev[ev["buy"] >= START].reset_index(drop=True)
    print(f"funnel: {len(ev)} months {ev['month'].iloc[0]}..{ev['month'].iloc[-1]}, "
          f"{(ev['asset'] == 'bond').sum()} bond, {(ev['asset'] == 'stock').sum()} stock")
    rng = np.random.default_rng(SEED)
    df, p = measure(r, ev, rng)
    prim = {**summarize(df), "placebo_p": p, "ci95": year_ci(df, rng)}
    eev = events(etf)
    edf, _ = measure(etf, eev)
    es = summarize(edf)
    other = ev["asset"].map({"stock": "bond", "bond": "stock"})
    res.update({
        "primary": prim, "etf_2016_on": es, "verdict": verdict(prim, es["own_mean_net"]), "cost_round_trip": COST,
        "by_asset": {a: summarize(df[df["asset"] == a]) for a in ("bond", "stock")},
        "by_year": {int(y): float(x["excess"].mean()) for y, x in df.groupby("year")},
        "periods": {"1993-2009": summarize(df[df["year"] <= 2009]), "2010-2025": summarize(df[df["year"] >= 2010]),
                    "2015-2025": summarize(df[df["year"] >= 2015])},
        "bond_every_month": variant(r, ev, "bond"), "leader": variant(r, ev, other)})
    df.drop(columns="b").to_csv(out / "REBAL1_events.csv", index=False)
    edf.drop(columns="b").to_csv(out / "REBAL1_events_ETF.csv", index=False)
    (out / "REBAL1_result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["measure"], default="measure")
    ap.add_argument("--out", default="research/results/REBAL1")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
