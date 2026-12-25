"""THRESH1 (research/prereg/THRESH1.md): hold US stocks on days when simulated 60/40 funds are short of them, away from month end.

Usage: python -m tracks.main.longterm.screen_thresh1 [--out research/results/THRESH1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main.longterm.screen_widetrend import after_holes, fred, par_bond
from tracks.main.longterm.stats import nw_tstat
from tracks.main.rebal1_study import HOLD, HOLDOUT
from tracks.main.tom1_study import etf_returns

BANDS = np.arange(26) / 1000
TARGET, LOW, MIN_HISTORY, COST, LAGS, SEED, SHIFTS, TRIALS = 0.6, 0.2, 1250, 0.0002, 10, 20261225, 5000, 252
MAIN, EARLY = ("1998-01-01", "2025-09-30"), ("1969-01-01", "1997-12-31")


def fund_drift(stock, bond, bands=BANDS):
    """Average over the funds of stock weight minus target at each close, before that close's trades."""
    s, b, w, out = stock.to_numpy(), bond.to_numpy(), np.full(len(bands), TARGET), np.empty(len(stock))
    for i in range(len(s)):
        a = w * (1 + s[i])
        w = a / (a + (1 - w) * (1 + b[i]))
        off = w - TARGET
        out[i] = off.mean()
        w = np.where(np.abs(off) >= bands - 1e-12, TARGET, w)
    return pd.Series(out, index=stock.index)


def extreme(x, q=LOW, high=False):
    """True where x is in the lowest (or highest) q of its own values up to and including that day."""
    e = x.expanding(MIN_HISTORY)
    return x >= e.quantile(1 - q) if high else x <= e.quantile(q)


def month_end_days(index):
    """True on each month's last HOLD sessions, whose returns REBAL1 trades."""
    per = pd.Series(index.to_period("M"), index=index)
    return per.groupby(per).cumcount(ascending=False).to_numpy() < HOLD


def holding(flag, lag=2, skip=None):
    """Held during a day because the flag was up `lag` closes before that day's close."""
    h = flag.astype(float).shift(lag).fillna(0.0)
    return h.where(~skip, 0.0) if skip is not None else h


def round_trips(h):
    """Cost of a holding's buy and sale, both charged on its first held day."""
    return 2 * COST * ((h > 0) & (h.shift(1).fillna(0.0) == 0)).astype(float)


def value_added(h, x, skip):
    """Held days' return x minus the average of days not held, after costs; zero when not held. Skipped days leave the sample."""
    use = ~skip
    base = x[use & (h == 0)].mean()
    return (h * (x - base) - round_trips(h))[use], float(base)


def test(h, x, skip, span, rng=None):
    a, b = span
    cut = (x.index >= a) & (x.index <= b)
    h, x, skip = h[cut], x[cut], pd.Series(skip, index=h.index)[cut]
    z, base = value_added(h, x, skip)
    m, _, t = nw_tstat(z.to_numpy(), LAGS)
    on, cost = h > 0, float(round_trips(h).sum())
    years = len(x) / 252
    out = {"days": int(len(z)), "held_days": int(on.sum()), "trades_a_year": cost / (2 * COST) / years, "added_a_day_held": float(z.sum() / max(on.sum(), 1)), "nw_t": t,
           "own_net_a_day_held": float((x[on].sum() - cost) / max(on.sum(), 1)), "other_days": base, "added_a_year": float(z.sum() / years)}
    if rng is not None:
        hu, xu = h[~skip].to_numpy(), x[~skip].to_numpy()
        n, tot, on_n = len(hu), xu.sum(), hu.sum()
        off = rng.integers(60, n - 60, SHIFTS)
        held = np.array([np.roll(hu, k) @ xu for k in off])
        got = held - on_n * (tot - held) / (n - on_n)
        real = hu @ xu
        out["shift_p"] = float((got >= real - on_n * (tot - real) / (n - on_n)).mean())
    return out, z


def verdict(main, early, spy_own, alpha):
    c = {"1_t3": main["added_a_day_held"] > 0 and main["nw_t"] >= 3, "2_shifts": main["shift_p"] < 0.01,
         "3_own_return": main["own_net_a_day_held"] > 0 and spy_own > 0, "4_factor_alpha": alpha["alpha"] > 0 and alpha["t"] >= 2,
         "5_nothing_before_1998": early["nw_t"] < 2}
    near = main["nw_t"] >= 1.5 and c["3_own_return"] and c["5_nothing_before_1998"]
    return c, "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"


def load():
    us, sha = stats.fetch_french(stats.FF5 + "_daily")
    us.index = pd.DatetimeIndex(us.index)
    us = us[us.index < HOLDOUT]
    bond = par_bond(after_holes(fred("DGS10")), us.index, 10)
    r = pd.concat([(us["Mkt-RF"] + us["RF"]).rename("stock"), bond.rename("bond"), us["RF"].rename("rf")], axis=1).iloc[1:]
    return r, sha


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    r, sha = load()
    spy, ief = etf_returns("SPY"), etf_returns("IEF")
    j = pd.concat([r, spy.rename("spy"), ief.rename("ief")], axis=1, join="inner")
    five = j.rolling(5).sum().dropna()
    chk = {"from": str(r.index[0].date()), "to": str(r.index[-1].date()), "missing": int(r.isna().sum().sum()),
           "stock_daily_corr": float(j["stock"].corr(j["spy"])), "bond_5day_corr": float(five["bond"].corr(five["ief"]))}
    res = {"idea": "THRESH1", "count": "237 (252 with phase 1)", "sha256": sha, "data_check": chk}
    print(json.dumps(res, indent=1))
    if chk["missing"] or chk["stock_daily_corr"] < 0.98 or chk["bond_5day_corr"] < 0.95:
        res["stopped"] = "data check failed; no strategy return was computed"
    else:
        rng = np.random.default_rng(SEED)
        x, xb, skip = r["stock"] - r["rf"], r["bond"] - r["rf"], pd.Series(month_end_days(r.index), index=r.index)
        drift = fund_drift(r["stock"], r["bond"])
        low = extreme(drift)
        h = holding(low, skip=skip)
        main, _ = test(h, x, skip, MAIN, rng)
        early, _ = test(h, x, skip, EARLY)
        hs = h.reindex(spy.index).fillna(0.0)[spy.index < HOLDOUT]
        spy_x = (spy - r["rf"].reindex(spy.index)).reindex(hs.index)
        etf, _ = test(hs, spy_x, skip.reindex(hs.index).fillna(False), ("2016-01-01", MAIN[1]))
        (ff5, s1), (umd, s2) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
        net = (h * x - round_trips(h))[MAIN[0]:MAIN[1]]
        m = net.groupby(net.index.to_period("M")).sum()
        alpha = stats.factor_alpha(m, m.index, ff5, umd, 6)
        c, v = verdict(main, early, etf["own_net_a_day_held"], alpha)
        none = pd.Series(False, index=r.index)
        dip = extreme((np.log1p(r["stock"]) - np.log1p(r["bond"])).rolling(21).sum().dropna()).reindex(r.index).fillna(False)
        res |= {"primary": main, "before_1998": early, "spy_2016_on": etf, "factor_alpha": alpha, "conditions": c, "verdict": v,
                "since_2010": test(h, x, skip, ("2010-01-01", MAIN[1]))[0], "after_the_paper": test(h, x, skip, ("2023-04-01", MAIN[1]))[0],
                "same_close": test(holding(low, 1, skip), x, skip, MAIN)[0], "with_month_end": test(holding(low), x, none, MAIN)[0],
                "bonds_when_high": test(holding(extreme(drift, high=True), skip=skip), xb, skip, MAIN)[0],
                "plain_dip": {"main": test(holding(dip, skip=skip), x, skip, MAIN)[0], "before_1998": test(holding(dip, skip=skip), x, skip, EARLY)[0]},
                "dollars_a_year_on_5000": 5000 * float(net.sum()) / (len(net) / 252), "deflated_sharpe": stats.deflated_sharpe(m, TRIALS),
                "by_year": {int(y): float(g.sum()) for y, g in net.groupby(net.index.year)}, "sha256_factors": [s1, s2]}
    (out / "THRESH1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/THRESH1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
