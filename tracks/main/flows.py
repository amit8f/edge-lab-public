"""Shared by REBAL2, AUCTION1 and FEDTLT1: short holds on dates when big investors have to trade. Same statistics as REBAL1.

An event is one row with `b` (position of the buying close), `assets` (a tuple, held in equal parts) and `year`.
"""
import numpy as np
import pandas as pd

from tracks.main.longterm.stats import nw_tstat

HOLD, LAGS, N_PLACEBO, N_BOOT = 5, 3, 10_000, 10_000


def windows(r, cost, hold=HOLD):
    """Net return of buying each asset at each day's close and selling `hold` sessions later (NaN past the end)."""
    cum = np.log1p(r).cumsum()
    return np.expm1(cum.shift(-hold) - cum) - cost


def measure(r, ev, cost, rng=None, hold=HOLD):
    """Per-event net and excess over the same assets' average window that year; with rng also the placebo p-value.
    A placebo event holds the same assets over one random window that starts on a non-event day of the same year."""
    w, year = windows(r, cost, hold), r.index.year
    is_buy = np.zeros(len(r), bool)
    is_buy[ev["b"].to_numpy()] = True
    avg = w.groupby(year).mean()
    df = ev.copy()
    df["net"] = [w[list(a)].iloc[b].mean() for a, b in zip(ev["assets"], ev["b"])]
    df["excess"] = df["net"] - [avg.loc[y, list(a)].mean() for a, y in zip(ev["assets"], ev["year"])]
    p = None
    if rng is not None:
        tot = np.zeros(N_PLACEBO)
        for a, y in zip(ev["assets"], ev["year"]):
            pool = w.loc[(year == y) & ~is_buy, list(a)].dropna().mean(axis=1).to_numpy()
            tot += rng.choice(pool, N_PLACEBO) - avg.loc[y, list(a)].mean()
        p = float((tot / len(df) >= df["excess"].mean()).mean())
    return df, p


def summarize(df):
    if len(df) < 5:
        return {"n": int(len(df))}
    m, _, t = nw_tstat(df["excess"].to_numpy(), LAGS)
    return {"n": int(len(df)), "mean_excess": m, "nw_t": t, "own_mean_net": float(df["net"].mean()), "hit_rate": float((df["net"] > 0).mean()),
            "worst": float(df["net"].min()), "swing": float(df["net"].std())}


def year_ci(df, rng):
    """95% CI of the mean excess from resampling whole calendar years."""
    g = df.groupby("year")["excess"].agg(["sum", "count"]).to_numpy()
    d = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(axis=1)
    return [float(x) for x in np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5])]


def verdict(prim, etf_own, min_events):
    core = prim["mean_excess"] > 0 and prim["own_mean_net"] > 0
    if core and prim["n"] >= min_events and prim["nw_t"] >= 3 and prim["placebo_p"] < 0.01 and prim["ci95"][0] > 0 and etf_own > 0:
        return "PASS"
    return "NEAR-MISS (rule 19)" if core and prim["nw_t"] >= 1.5 else "FAILED"


def periods(df):
    return {k: summarize(df[(df["year"] >= a) & (df["year"] <= b)]) for k, (a, b) in
            {"1993-2009": (1993, 2009), "2010-2025": (2010, 2025), "2015-2025": (2015, 2025)}.items()}
