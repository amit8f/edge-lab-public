"""VRP1 (research/prereg/VRP1.md): hold SVXY when crash insurance is dear, VIXY in panics, T-bills otherwise.

Usage: python -m tracks.main.longterm.screen_vrp1 [--out research/results/VRP1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import stats
from tracks.main import timing as T
from tracks.main.longterm.screen_slowmix import after_tax
from tracks.main.longterm.screen_widetrend import fred
from tracks.main.rebal1_study import HOLDOUT
from tracks.main.tom1_study import etf_returns

HALF_FROM, START = pd.Timestamp("2018-02-28"), pd.Timestamp("2016-02-01")
COST, BAND, SEED, LAGS, TRIALS = 0.0010, 0.02, 20261227, 6, 254
FUNDS = ["SVXY", "VIXY"]


def targets(vix, vix3m, spy, sized=True):
    """Exposure wanted at each close: positive = short volatility (before SVXY's strength), negative = long volatility."""
    rv = spy.rolling(10).std() * np.sqrt(252) * 100
    gap = (vix - rv).dropna()
    v, m = vix.reindex(gap.index), vix3m.reindex(gap.index)
    size = v / 100
    out = pd.Series(0.0, index=gap.index)
    out[(gap > 0) & (v < m)] = 1.0
    out[(gap <= 0) & (v < m)] = 0.5
    out[(gap <= 0) & (v > m)] = -1.0
    return out * size if sized else out


def fund_weights(target, days, lag=1):
    """Fund weights wanted for each day's return: the target seen lag + 1 closes earlier, traded lag closes after it was seen."""
    t = target.reindex(days).shift(lag + 1)
    strength = np.where(days >= HALF_FROM, 2.0, 1.0)
    return pd.DataFrame({"SVXY": np.minimum(t.clip(lower=0) * strength, 1.0), "VIXY": (-t).clip(lower=0)}, index=days).fillna(0.0)


def agreement(r):
    """SVXY against minus VIXY (Amendment 1): daily correlation on each side of the strength change, and the days they disagree most."""
    r = r[~r.index.isin(pd.to_datetime(["2018-02-05", "2018-02-06"]))]
    early = r.index < HALF_FROM
    miss = (r["SVXY"] + r["VIXY"] * np.where(early, 1.0, 0.5)).abs().nlargest(5)
    return {"before": float(r["SVXY"][early].corr(-r["VIXY"][early])), "after": float(r["SVXY"][~early].corr(-r["VIXY"][~early])),
            "largest_gaps": {str(d.date()): [float(r.at[d, "SVXY"]), float(r.at[d, "VIXY"])] for d in miss.index}}


def simulate(want, x, rf, cost=COST, band=BAND):
    """(daily total return, weights held). Weights drift; a fund is traded when it is over `band` from target, or has to be entered or left."""
    W, X, f = want.to_numpy(), x.to_numpy(), rf.to_numpy()
    w, ret, held = np.zeros(W.shape[1]), [], []
    for i in range(len(W)):
        go = (np.abs(W[i] - w) > band) | ((W[i] == 0) != (w == 0))
        new = np.where(go, W[i], w)
        c = cost * np.abs(new - w).sum()
        r = float(new @ X[i] + (1 - new.sum()) * f[i] - c)
        ret.append(r)
        held.append(new)
        w = new * (1 + X[i]) / (1 + r)
    return pd.Series(ret, index=want.index), pd.DataFrame(held, index=want.index, columns=want.columns)


def verdict(m, alpha, p, fall, spy_fall, rng):
    a, ci = T.mean_t(m, LAGS), T.boot(m, rng)
    c = {"1_t3": a["mean"] > 0 and a["t"] >= 3 and ci[0] > 0, "2_factor_alpha": alpha["alpha"] > 0 and alpha["t"] >= 2,
         "3_shifts": p < 0.01, "4_fall": fall <= spy_fall}
    near = a["mean"] > 0 and a["t"] >= 1.5 and alpha["alpha"] > 0 and c["4_fall"]
    return {**a, "ci95": ci, "shift_p": p, "conditions": c, "verdict": "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    vix, vix3m = fred("VIXCLS"), fred("VXVCLS")
    r = pd.concat([etf_returns(s).rename(s) for s in ["SPY", *FUNDS]], axis=1).dropna()
    r = r[r.index < HOLDOUT]
    ff, sha = stats.fetch_french(stats.FF5 + "_daily")
    rf = pd.Series(ff["RF"].to_numpy(), index=pd.DatetimeIndex(ff.index)).reindex(r.index)
    v = pd.concat([vix, vix3m], axis=1, keys=["vix", "vix3m"])[lambda d: (d.index >= r.index[0]) & (d.index < HOLDOUT)].dropna()
    gap = lambda ix: int(ix.to_series().diff().dt.days.max())
    chk = {"days": len(r), "from": str(r.index[0].date()), "to": str(r.index[-1].date()), "longest_gap": {"funds": gap(r.index), "vix": gap(v.index)},
           "funds_days_without_vix": int(len(r.index.difference(v.index))), "missing_tbill_days": int(rf.isna().sum()),
           "svxy_vs_minus_vixy": agreement(r)}
    res = {"idea": "VRP1", "count": "239 (254 with phase 1)", "sha256": sha, "data_check": chk}
    print(json.dumps(res, indent=1))
    if max(chk["longest_gap"].values()) > 5 or min(chk["svxy_vs_minus_vixy"][k] for k in ("before", "after")) < 0.95 or chk["missing_tbill_days"]:
        res["stopped"] = "data check failed; no strategy return was computed"
    else:
        vx = v.reindex(v.index.union(r.index)).ffill(limit=2).reindex(r.index)
        tg = targets(vx["vix"], vx["vix3m"], r["SPY"])
        cut = r.index >= START
        x, f, spy = r.loc[cut, FUNDS], rf[cut], r.loc[cut, "SPY"]
        go = lambda t, lag=1, cost=COST: simulate(fund_weights(t, r.index, lag)[cut], x, f, cost)
        d, w = go(tg)
        (ff5, s1), (umd, s2) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
        m = T.by_month(d - f)
        alpha = stats.factor_alpha(m, m.index, ff5, umd, LAGS)
        rng = np.random.default_rng(SEED)
        res |= verdict(m, alpha, T.shift_p(w, x.sub(f, axis=0), rng), T.curve(d)["largest_fall"], T.curve(spy)["largest_fall"], rng)
        res["factor_alpha"] = alpha
        line = lambda s: {**T.curve(s, f.reindex(s.index)), "monthly_t": T.mean_t(T.by_month(s - f.reindex(s.index)), LAGS)["t"]}
        flat = pd.Series(float(tg.clip(lower=0)[START:].mean()), index=tg.index)
        slope = targets(vx["vix"], vx["vix3m"], r["SPY"] * 0)            # gap always positive: only the slope decides
        eq = (1 + d).cumprod()
        res["reported"] = {"book": line(d), "spy": line(spy), "same_close": line(go(tg, lag=0)[0]), "cost_0.05": line(go(tg, cost=0.0005)[0]),
                           "cost_0.15": line(go(tg, cost=0.0015)[0]), "short_side": line(go(tg.clip(lower=0))[0]), "long_side": line(go(tg.clip(upper=0))[0]),
                           "from_march_2018": line(d["2018-03-01":]), "spy_from_march_2018": line(spy["2018-03-01":]),
                           "always_short_same_size": line(go(flat)[0]), "slope_alone": line(go(slope)[0]),
                           "tenth_beside_spy": line(0.9 * spy + 0.1 * d),
                           "episodes": {k: float((1 + d[a:b]).prod() - 1) for k, (a, b) in {"feb_2018": ("2018-02-01", "2018-02-28"),
                                        "mar_2020": ("2020-02-20", "2020-03-31"), "aug_2024": ("2024-08-01", "2024-08-30")}.items()},
                           "worst_day": [str(d.idxmin().date()), float(d.min())], "trades_a_year": float((w.diff().abs() > BAND).any(axis=1).sum() / (len(w) / 252)),
                           "days_held": {c: float((w[c] > 0).mean()) for c in w}, "average_weight": {c: float(w[c].mean()) for c in w},
                           "after_tax_growth": {"book": after_tax(eq, True), "spy": after_tax((1 + spy).cumprod(), False)},
                           "by_year": {int(y): float((1 + g).prod() - 1) for y, g in d.groupby(d.index.year)}}
        res["deflated_sharpe"], res["sha256_factors"] = stats.deflated_sharpe(m, TRIALS), [s1, s2]
    (out / "VRP1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/VRP1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
