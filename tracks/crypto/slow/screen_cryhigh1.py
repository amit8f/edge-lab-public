"""CRYHIGH1 (research/prereg/CRYHIGH1.md): hold each of the 20 most traded coins while its last 20-day closing high is at most 5 days old.

Usage: python -m tracks.crypto.slow.screen_cryhigh1 [--cache cache/m4] [--out research/results/CRYHIGH1]
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import stats
from tracks.crypto import cdata as C
from tracks.crypto.xs_study import daily_grid, universe
from tracks.main import timing as T

TOP, WINDOW, KEEP, COST, LAGS, SEED, TRIALS = 20, 20, 5, 0.0025, 5, 20261229, 257
START, END = pd.Timestamp("2020-07-01"), pd.Timestamp("2025-10-01")
BTC_YEARS = {2021: 0.60, 2022: -0.64, 2023: 1.56, 2024: 1.21}


def near_high(c, window=WINDOW, keep=KEEP):
    """True at the close of days whose last `window`-day closing high was at most `keep` days ago."""
    high = (c >= c.rolling(window).max()).astype(float).where(c.rolling(window).count() == window, 0.0)
    return high.rolling(keep + 1, min_periods=1).max() > 0


def members(uni, days, coins):
    """Day x coin: in that month's universe. The universe of a month is known at the end of the month before."""
    m = days.to_period("M").astype(str)
    return pd.DataFrame({s: [s in uni.get(k, ()) for k in m] for s in coins}, index=days)


def weights(signal, member, x):
    """1/TOP in every coin that signalled at the previous day's close, is in the universe today and still trades."""
    return (signal.shift(1, fill_value=False) & member & x.notna()).astype(float) / TOP


def net(w, x, cost=COST):
    return (w * x.fillna(0.0)).sum(axis=1) - cost * T.turnover(w).sum(axis=1)


def alpha(d, avg, btc):
    a = stats.ols_hac(d.to_numpy(), np.column_stack([avg, btc]), LAGS)
    return {"alpha_a_day": a["alpha"], "t": a["t"], "betas": [float(b) for b in a["betas"]]}


def verdict(a, p, book, hold, late, late_hold, late_mean):
    better = lambda b, h: b["sharpe"] > h["sharpe"] and b["largest_fall"] < h["largest_fall"]
    c = {"1_alpha_t3": a["alpha_a_day"] > 0 and a["t"] >= 3, "2_shifts": p < 0.01, "3_beats_holding": better(book, hold) and better(late, late_hold), "4_since_2022": late_mean > 0}
    near = a["alpha_a_day"] > 0 and a["t"] >= 1.5 and c["3_beats_holding"] and c["4_since_2022"]
    return c, "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"


def load(cache):
    folder = C.cdir(cache) / "um1d"
    syms = C.list_symbols()

    def get(s):
        for wait in (5, 20, 60, None):
            try:
                return C.download("futures/um", s, "1d", C.FIRST, folder / f"{s}.parquet")
            except RuntimeError:
                return                              # listed after the study period
            except requests.RequestException:       # a dropped connection
                if wait is None:
                    raise
                time.sleep(wait)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(get, syms))
    bars = {f.stem: pd.read_parquet(f) for f in sorted(folder.glob("*.parquet"))}
    vol = pd.DataFrame({s: b.groupby(pd.PeriodIndex(b["t"], freq="M"))["qv"].sum() for s, b in bars.items()}).fillna(0.0)
    uni = universe(vol, {s: b["t"].iat[0] for s, b in bars.items()}, TOP)
    coins = sorted({s for v in uni.values() for s in v} | {"BTCUSDT"})
    grid = {s: daily_grid(bars[s]).set_index("t") for s in coins}
    o, c = (pd.DataFrame({s: g[k] for s, g in grid.items()}) for k in "oc")
    return uni, o, c, len(syms)


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    uni, o, c, listed = load(cache)
    x = (o.shift(-1) / o - 1)
    keep = (x.index >= START) & (x.index < END - pd.Timedelta(days=1))
    mem = members(uni, x.index, x.columns)
    btc = {y: float(o["BTCUSDT"].asof(pd.Timestamp(f"{y + 1}-01-01")) / o["BTCUSDT"].asof(pd.Timestamp(f"{y}-01-01")) - 1) for y in BTC_YEARS}
    chk = {"symbols_listed": listed, "coins_ever_in": int(mem[keep].any().sum()), "days": int(keep.sum()), "share_of_days_with_20": float(((mem & x.notna())[keep].sum(axis=1) == TOP).mean()),
           "btc_years": btc, "last_day": str(x.index[keep][-1].date())}
    res = {"idea": "CRYHIGH1", "count": "242 (257 with phase 1)", "data_check": chk}
    print(json.dumps(res, indent=1), flush=True)
    if chk["share_of_days_with_20"] < 0.95 or any(abs(btc[y] - v) > 0.02 for y, v in BTC_YEARS.items()):
        res["stopped"] = "data check failed; no strategy return was computed"
    else:
        high = c.apply(near_high) & c.notna()
        trend = c > c.shift(28)
        W = {k: w[keep] for k, w in {"book": weights(high, mem, x), "hold": weights(mem | True, mem, x), "trend": weights(trend, mem, x)}.items()}
        x = x[keep]
        avg, b = (W["hold"] * x.fillna(0.0)).sum(axis=1), x["BTCUSDT"]
        d = {k: net(w, x) for k, w in W.items()}
        line = lambda s: {**T.curve(s, a_year=365), "mean_a_day": float(s.mean())}
        late = {k: s["2022-01-01":] for k, s in d.items()}
        a = alpha(d["book"], avg, b)
        p = T.shift_p(W["book"], x.fillna(0.0), np.random.default_rng(SEED))
        cond, v = verdict(a, p, line(d["book"]), line(d["hold"]), line(late["book"]), line(late["hold"]), float(late["book"].mean()))
        res |= {"verdict": v, "conditions": cond, "alpha": a, "shift_p": p, "lines": {k: line(s) for k, s in d.items()} | {"bitcoin": line(b)},
                "since_2022": {k: line(s) for k, s in late.items()} | {"bitcoin": line(b["2022-01-01":])}, "alpha_since_2022": alpha(late["book"], avg["2022-01-01":], b["2022-01-01":]),
                "trend_alpha": alpha(d["trend"], avg, b), "corr_with_trend": float(d["book"].corr(d["trend"])),
                "costs": {str(k): {"line": line(net(W["book"], x, k)), "alpha": alpha(net(W["book"], x, k), avg, b)} for k in (0.0, 0.001, 0.008)},
                "average_invested": float(W["book"].sum(axis=1).mean()), "times_the_book_is_traded_a_year": float(T.turnover(W["book"]).sum().sum() / 2 / (len(x) / 365)),
                "by_year": {k: {int(y): float((1 + g).prod() - 1) for y, g in s.groupby(s.index.year)} for k, s in (d | {"bitcoin": b}).items()},
                "deflated_sharpe": stats.deflated_sharpe(d["book"], TRIALS)}
    (out / "CRYHIGH1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/CRYHIGH1")
    ap.add_argument("--cache", default="cache/m4")
    ap.add_argument("--budget-min")
    a = ap.parse_args()
    run(Path(a.cache), Path(a.out))


if __name__ == "__main__":
    main()
