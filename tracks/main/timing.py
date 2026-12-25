"""Shared by VRP1, IBS1 and CRYHIGH1: tests of books whose weights change over time. Weights and returns are day x asset frames
on the same rows; a row's weight is what was held while that row's return was earned."""
import numpy as np
import pandas as pd

from tracks.main.longterm.stats import nw_tstat


def turnover(w):
    """Sum over assets of the change in weight, counting the first purchase."""
    d = w.diff().abs()
    d.iloc[0] = w.iloc[0].abs()
    return d


def added(w, x):
    """Daily gross value added over holding each asset at its average weight: sum of (weight - mean weight) * return."""
    return ((w - w.mean()) * x).sum(axis=1)


def shift_p(w, x, rng, draws=5000, edge=60):
    """Share of circular shifts of the whole weight pattern that earn at least as much as the real one."""
    W, X = w.to_numpy(float), x.to_numpy(float)
    real = float((W * X).sum())
    got = [(np.roll(W, k, axis=0) * X).sum() for k in rng.integers(edge, len(W) - edge, draws)]
    return float((np.array(got) >= real).mean())


def by_month(d):
    return d.groupby(d.index.to_period("M")).sum()


def boot(v, rng, draws=5000):
    v = np.asarray(v, float)
    return [float(q) for q in np.quantile(v[rng.integers(0, len(v), (draws, len(v)))].mean(1), [0.025, 0.975])]


def curve(d, rf=0.0, a_year=252):
    """Growth, swing, Sharpe and largest fall of a daily return series d (total returns); rf: daily cash return."""
    e = np.r_[1.0, (1 + d).cumprod().to_numpy()]
    x = d - rf
    return {"growth_a_year": float(e[-1] ** (a_year / len(d)) - 1), "swing_a_year": float(d.std() * np.sqrt(a_year)),
            "sharpe": float(x.mean() / x.std() * np.sqrt(a_year)), "largest_fall": float((1 - e / np.maximum.accumulate(e)).max())}


def mean_t(d, lags):
    m, _, t = nw_tstat(np.asarray(d, float), lags)
    return {"n": int(len(d)), "mean": m, "t": t}
