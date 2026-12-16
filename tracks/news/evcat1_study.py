"""EVCAT1 (research/prereg/EVCAT1.md): does "how stocks did after this kind of news recently" help NX3?

    python -m tracks.news.evcat1_study --cache cache/nx1 --out research/results/EVCAT1

Adds two point-in-time inputs to NX3's news model: cat_ret, the mean next-close return minus SPY's (NX3's mret)
of real events with the same headline flags over the previous 250 trading days (exits before the event's day),
averaged over the event's flags (no flag: all real events), and cat_n, the events behind it. The no-news copy x0
gets the no-flag values. NX3's walk-forward 2019..Sep 2025 runs once with NX3's 37 inputs and once with 39; same
XGBoost settings, placebo baseline, firing line, 3+3 book, costs and entry. One look; only summary numbers written.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

WINDOW = 250
FLAG_COLS = [f"f_{k}" for k in N.FLAGS]
CAT = ["cat_ret", "cat_n"]
CAT0 = ["cat_ret0", "cat_n0"]
PASS_T, NEAR_T = 2.0, 1.5
ARMS = ("NX3", "NX3_EVCAT")


def window_sums(days, d_j, next_j, y, w, caldates, window=WINDOW):
    """For each day in `days`: sum of w*y and of w over rows j with d_j in the `window` trading days before the
    day and next_j before the day (the label known by its open). d_j sorted ascending."""
    cs_y = np.concatenate([[0.0], np.cumsum(w * y)])
    cs_w = np.concatenate([[0.0], np.cumsum(w)])
    pos = caldates.searchsorted(days)
    lo_day = caldates[np.clip(pos - window, 0, len(caldates) - 1)]
    lo = d_j.searchsorted(lo_day, side="left")
    hi = d_j.searchsorted(days, side="left")
    sy, sw = cs_y[hi] - cs_y[lo], cs_w[hi] - cs_w[lo]
    # rows that started before the day but exit on or after it are not known yet: take them back out
    span = (next_j - d_j.to_numpy("datetime64[ns]")).max() if len(d_j) else np.timedelta64(0, "ns")
    tail = d_j.searchsorted(days - span, side="left")
    for i, d in enumerate(days.to_numpy("datetime64[ns]")):
        k = slice(max(lo[i], tail[i]), hi[i])
        late = next_j[k] >= d
        if late.any():
            sy[i] -= float((w[k] * y[k])[late].sum())
            sw[i] -= float(w[k][late].sum())
    return sy, sw


def add_cat(ev, cal):
    """cat_ret / cat_n for every row, and cat_ret0 / cat_n0 (the no-flag values) for the no-news copy."""
    caldates = pd.DatetimeIndex(pd.to_datetime(cal["date"])).sort_values()
    re = ev[(ev["kind"] == "real") & np.isfinite(ev["mret"])].sort_values("d", kind="stable")
    d_j = pd.DatetimeIndex(re["d"])
    next_j = re["next"].to_numpy("datetime64[ns]")
    y = re["mret"].to_numpy(float)
    days = pd.DatetimeIndex(np.sort(ev["d"].unique()))
    all_y, all_n = window_sums(days, d_j, next_j, y, np.ones(len(re)), caldates)
    per = {}
    for c in FLAG_COLS:
        sy, sn = window_sums(days, d_j, next_j, y, (re[c].to_numpy(float) > 0).astype(float), caldates)
        per[c] = (sy, sn)
    di = days.searchsorted(pd.DatetimeIndex(ev["d"]))
    flags = ev[FLAG_COLS].to_numpy(float) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        m_all = np.where(all_n > 0, all_y / all_n, np.nan)
        means = np.column_stack([np.where(per[c][1] > 0, per[c][0] / per[c][1], np.nan)[di] for c in FLAG_COLS])
    counts = np.column_stack([per[c][1][di] for c in FLAG_COLS])
    has = flags & np.isfinite(means)
    with np.errstate(invalid="ignore"):
        cat_ret = np.where(has.any(axis=1), np.nansum(np.where(has, means, 0.0), axis=1) / has.sum(axis=1), np.nan)
    cat_n = np.where(flags.any(axis=1), (counts * flags).sum(axis=1), all_n[di])
    no_flag = ~flags.any(axis=1)
    cat_ret[no_flag] = m_all[di][no_flag]
    return ev.assign(cat_ret=cat_ret, cat_n=cat_n, cat_ret0=m_all[di], cat_n0=all_n[di])


class Model:
    """X.Model's design (placebo baseline, news model on z - B, e = N(x) - N(x0), firing line), with extra news
    inputs whose no-news values come from columns `zero` of the same rows."""

    def __init__(self, tr, extra=(), zero=()):
        self.inputs, self.extra, self.zero = X.INPUTS + list(extra), list(extra), list(zero)
        tr = tr.assign(z=X.zlabel(tr))
        tr = tr[np.isfinite(tr["z"])]
        pl, re = tr[tr["kind"] == "placebo"], tr[tr["kind"] == "real"]
        self.base = X.fit(pl[X.BASE_INPUTS].to_numpy(float), pl["z"].to_numpy(float))
        self.news = X.fit(re[self.inputs].to_numpy(float),
                          re["z"].to_numpy(float) - self.base.predict(re[X.BASE_INPUTS].to_numpy(float)))
        self.cut = float(np.quantile(np.abs(self.effect(re)), X.FIRE_Q))

    def effect(self, df):
        x = df[self.inputs].to_numpy(float, copy=True)
        x0 = x.copy()
        x0[:, :len(X.INPUTS)] = X.no_news(x[:, :len(X.INPUTS)])
        for i, z in enumerate(self.zero):
            x0[:, len(X.INPUTS) + i] = df[z].to_numpy(float)
        return self.news.predict(x) - self.news.predict(x0)

    def fires(self, e):
        return (np.abs(e) >= self.cut) & (np.abs(e) > 0)


def book(te, model, seed, hi=1.0):
    """The 3+3 book's trades on the test rows: (trades with net, random control trades with net)."""
    real = te[te["kind"] == "real"]
    e = model.effect(real)
    real = real.assign(e=e, fired=model.fires(e))
    rng = np.random.default_rng(seed)
    out, ctl = [], []
    for d, day in real.groupby("d", sort=True):
        p, c = X.picks(day, rng, cap=X.PICKS, hi=hi, cut=model.cut)
        if p.empty:
            continue
        out.append(p.assign(net=N.net(p).to_numpy(float))[["symbol", "d", "side", "e", "net"]])
        if len(c):
            ctl.append(c.assign(net=N.net(c).to_numpy(float))[["d", "net"]])
    cols = ["symbol", "d", "side", "e", "net"]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols),
            pd.concat(ctl, ignore_index=True) if ctl else pd.DataFrame(columns=["d", "net"]))


def daily(trades, days):
    """Book P&L per day: the sum of the day's trade returns (equal size), 0 on days without a trade."""
    s = trades.groupby("d")["net"].sum() if len(trades) else pd.Series(dtype=float)
    return s.reindex(days, fill_value=0.0)


def run(ev, cal, years=N.TEST_YEARS):
    ev = add_cat(ev, cal)
    caldates = pd.DatetimeIndex(pd.to_datetime(cal["date"]))
    books = {a: {"trades": [], "control": []} for a in ARMS}
    hib = {a: [] for a in ARMS}
    test_days = []
    for yr in years:
        start = pd.Timestamp(f"{yr}-01-01")
        cut = caldates[max(caldates.searchsorted(start) - N.PURGE - 1, 0)]
        tr = ev[ev["d"] <= cut]
        te = ev[(ev["d"] >= start) & (ev["d"] < pd.Timestamp(f"{yr + 1}-01-01"))]
        if tr.empty or te.empty:
            continue
        test_days.append(np.sort(te.loc[te["kind"] == "real", "d"].unique()))
        for a in ARMS:
            m = Model(tr, CAT, CAT0) if a == "NX3_EVCAT" else Model(tr)
            t, c = book(te, m, X.SEED + yr)
            books[a]["trades"].append(t.assign(year=yr))
            books[a]["control"].append(c)
            h, _ = book(te, m, X.SEED + yr, hi=1.5)
            hib[a].append(h)
    days = pd.DatetimeIndex(np.concatenate(test_days)) if test_days else pd.DatetimeIndex([])
    tr_all = {a: pd.concat(books[a]["trades"], ignore_index=True) for a in ARMS}
    ctl_all = {a: pd.concat(books[a]["control"], ignore_index=True) for a in ARMS}
    hi_all = {a: pd.concat(hib[a], ignore_index=True) for a in ARMS}
    pl = {a: daily(tr_all[a], days) for a in ARMS}
    diff = (pl["NX3_EVCAT"] - pl["NX3"]).to_numpy(float)
    prim = X.tstat(diff)
    own = X.tstat(pl["NX3_EVCAT"].to_numpy(float))
    rep = {"window_trading_days": WINDOW, "test_days": int(len(days)),
           "cat_ret_coverage_real": float(np.isfinite(ev.loc[ev["kind"] == "real", "cat_ret"]).mean()),
           "primary_daily_evcat_minus_nx3": prim, "own_daily_evcat": own, "arms": {}}
    for a in ARMS:
        t = tr_all[a]
        hd = daily(hi_all[a], days).to_numpy(float)
        rep["arms"][a] = {"trades": int(len(t)), "net_per_trade": float(t["net"].mean()) if len(t) else None,
                          "daily": X.tstat(pl[a].to_numpy(float)),
                          "control_net_per_trade": float(ctl_all[a]["net"].mean()) if len(ctl_all[a]) else None,
                          "per_year": {int(y): {"trades": int(len(g)), "net_per_trade": float(g["net"].mean())}
                                       for y, g in t.groupby("year")},
                          "hi15_trades": int(len(hi_all[a])),
                          "hi15_net_per_trade": float(hi_all[a]["net"].mean()) if len(hi_all[a]) else None,
                          "hi15_daily": X.tstat(hd)}
    a, b = tr_all["NX3"], tr_all["NX3_EVCAT"]
    k = ["symbol", "d", "side"]
    both = a.merge(b, on=k, suffixes=("", "_ev"))
    rep["trades_changed"] = {"same": int(len(both)), "only_nx3": int(len(a) - len(both)),
                             "only_evcat": int(len(b) - len(both)),
                             "only_nx3_net": float(a.merge(b[k], on=k, how="left", indicator=True)
                                                   .query("_merge == 'left_only'")["net"].mean()) if len(a) > len(both) else None,
                             "only_evcat_net": float(b.merge(a[k], on=k, how="left", indicator=True)
                                                     .query("_merge == 'left_only'")["net"].mean()) if len(b) > len(both) else None}
    passed = prim["mean"] > 0 and prim["t_nw"] >= PASS_T and own["mean"] > 0
    near = (not passed) and prim["mean"] > 0 and prim["t_nw"] >= NEAR_T and own["mean"] > 0
    rep["verdict"] = "passed" if passed else ("near miss" if near else "failed")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/EVCAT1")
    a = ap.parse_args()
    d3 = X.nx3dir(a.cache)
    ev = pd.concat([pd.read_parquet(f) for f in sorted((d3 / X.TRADES).glob("t_*.parquet"))], ignore_index=True)
    ev = ev[np.isfinite(ev["mret"]) & (ev["next"] <= N.LAST_EXIT)].reset_index(drop=True)
    rep = run(ev, X.calendar(a.cache))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "EVCAT1_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
