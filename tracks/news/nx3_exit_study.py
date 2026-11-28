"""NX3-EXIT (research/prereg/DIRECTION2.md): when should an NX3 long be sold?

NX3's walk-forward picks (3 + 3 a day, same models and seeds as `dir_gate.nx3_longs`), 2019 to Sep 2025. Same entry as
NX3: the open of the first 1-minute bar at or after its entry time (within 5 minutes). Exits: +15 / +30 / +60 minutes,
the session's last bar, the next session's open, and the next session's close (the baseline). Raw SIP 1-minute bars
for the entry session and the next one. Costs: `nx1_study.cost_frac`, 0 days held for same-day exits, 1 for the
next-open and next-close exits. Primary (longs): each alternative minus the baseline per trade, day-clustered bootstrap
(2,000 draws, seed 0), Holm across the five; pass = gain >= +0.05% and Holm lower bound > 0. Writes summaries only.

    python -m tracks.news.nx3_exit_study --cache cache/nx1 --out research/results/NX3EXIT [--minutes 300]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core.env import alpaca_headers
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X
from tracks.news import s0_study as S

HOLDOUT = pd.Timestamp("2025-10-01")
ALTS = ("t15", "t30", "t60", "close", "next_open")
BASE = "next_close"
SAME_DAY = ("t15", "t30", "t60", "close")
MIN_GAIN, MIN_TRADES, BOOT, ALPHA = 0.0005, 1000, 2000, 0.05
MAX_LAG = pd.Timedelta(minutes=5)
SPLIT_GUARD = 0.5            # next open vs last close moving more than 50% on raw bars = a split, trade dropped


# ---------- pure helpers (tested) ----------

def exit_prices(day_bars, next_bars, entry_t):
    """day_bars / next_bars: raw 1-minute bars (t, o, h, l, c) of the entry session and the next one. Returns the
    entry price, each exit's price, and the best / worst price seen on the entry session after entry, or None."""
    if day_bars is None or day_bars.empty or next_bars is None or next_bars.empty:
        return None
    b = day_bars[day_bars["t"] >= entry_t]
    if b.empty or b["t"].iloc[0] > entry_t + MAX_LAG:
        return None
    start, entry = b["t"].iloc[0], float(b["o"].iloc[0])
    last_c, n_open, n_close = float(b["c"].iloc[-1]), float(next_bars["o"].iloc[0]), float(next_bars["c"].iloc[-1])
    if not (entry > 0 and last_c > 0 and n_open > 0 and n_close > 0) or abs(n_open / last_c - 1) > SPLIT_GUARD:
        return None
    out = {"entry": entry, "close": last_c, "next_open": n_open, "next_close": n_close,
           "hi": float(b["h"].max()), "lo": float(b["l"].min())}
    for h in (15, 30, 60):
        w = b[b["t"] < start + pd.Timedelta(minutes=h)]
        out[f"t{h}"] = float(w["c"].iloc[-1])
    return out


def nets(px, side, price):
    """Signed net return of every exit after NX3's costs (same day = 0 days held)."""
    out = {}
    for k in ALTS + (BASE,):
        days = 0 if k in SAME_DAY else 1
        out[k] = side * (px[k] / px["entry"] - 1) - float(N.cost_frac([price], [side < 0], [days])[0])
    return out


def boot_days(diff, day, n=BOOT, seed=0):
    """Day-clustered bootstrap draws of the mean per-trade difference."""
    x, d = np.asarray(diff, float), np.asarray(day)
    days, inv = np.unique(d, return_inverse=True)
    s, c = np.bincount(inv, weights=x), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(n, len(days)))
    return s[idx].sum(axis=1) / c[idx].sum(axis=1)


def holm(results, alpha=ALPHA):
    """results: {name: (mean, draws)}. One-sided p = share of draws <= 0; Holm step-down sets each test's level, its
    lower bound is that quantile of its draws. Returns {name: dict(mean, p, level, lower, passes)}."""
    p = {k: float((v[1] <= 0).mean()) for k, v in results.items()}
    order = sorted(p, key=p.get)
    out, stop = {}, False
    for i, k in enumerate(order):
        level = alpha / (len(order) - i)
        lower = float(np.quantile(results[k][1], level))
        ok = (not stop) and lower > 0 and results[k][0] >= MIN_GAIN
        stop = stop or not (lower > 0)
        out[k] = {"mean_gain": float(results[k][0]), "p": p[k], "level": level, "lower": lower, "passes": bool(ok)}
    return out


# ---------- job ----------

def nx3_picks(cache):
    """NX3's walk-forward picks (both sides), exactly as `dir_gate.nx3_longs` builds them."""
    d3 = X.nx3dir(cache)
    ev = pd.concat([pd.read_parquet(f) for f in sorted((d3 / X.TRADES).glob("t_*.parquet"))], ignore_index=True)
    ev = ev[np.isfinite(ev["mret"]) & (ev["next"] <= N.LAST_EXIT)].reset_index(drop=True)
    caldates = pd.DatetimeIndex(X.calendar(cache)["date"])
    out = []
    for yr in N.TEST_YEARS:
        start = pd.Timestamp(f"{yr}-01-01")
        cut_d = caldates[max(caldates.searchsorted(start) - N.PURGE - 1, 0)]
        tr = ev[ev["d"] <= cut_d]
        te = ev[(ev["d"] >= start) & (ev["d"] < pd.Timestamp(f"{yr + 1}-01-01")) & (ev["d"] < HOLDOUT)]
        if tr.empty or te.empty:
            continue
        _, pk, _, _ = X.evaluate(te, X.Model(tr), X.SEED + yr)
        out.append(pk.assign(year=yr))
    return pd.concat(out, ignore_index=True)


def stage_bars(cache, deadline):
    """Per day, the entry session's and next session's bars for that day's picks -> per-trade exit prices, one
    parquet per month (resumes from finished months)."""
    pk = nx3_picks(cache)
    ses = X.sessions(X.calendar(cache)).set_index("date")
    odir = X.nx3dir(cache) / "exit"
    odir.mkdir(parents=True, exist_ok=True)
    headers = alpaca_headers()
    for m, g in pk.groupby(pk["d"].dt.to_period("M")):
        f = odir / f"x_{m}.parquet"
        if f.exists():
            continue
        if time.monotonic() > deadline:
            print("[nx3exit] out of time; rerun to continue", flush=True)
            return False
        rows = []
        for d, day in g.groupby("d"):
            if d not in ses.index:
                continue
            s, nxt = ses.loc[d], ses.loc[d, "next"]
            if nxt not in ses.index:
                continue
            syms = sorted(day["symbol"].unique())
            b0 = S.day_bars_hl(syms, d, s["open_t"], s["close_t"], headers)
            b1 = S.day_bars_hl(syms, nxt, ses.loc[nxt, "open_t"], ses.loc[nxt, "close_t"], headers)
            for r in day.itertuples(index=False):
                px = exit_prices(b0.get(r.symbol), b1.get(r.symbol), max(r.entry_t, s["open_t"]))
                if px is not None:
                    rows.append({"d": d, "year": r.year, "symbol": r.symbol, "side": int(r.side), "price": r.price,
                                 "nx3_net": float(r.side * r.ret - N.cost_frac([r.price], [r.side < 0], [r.days])[0]),
                                 **px})
        tmp = f.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp)
        tmp.replace(f)
        print(f"[nx3exit] {m}: {len(rows)} of {len(g)} picks", flush=True)
    return True


def table(t):
    n = pd.DataFrame([nets(r, r["side"], r["price"]) for r in t.to_dict("records")], index=t.index)
    return n


def stage_run(cache, out):
    t = pd.concat([pd.read_parquet(f) for f in sorted((X.nx3dir(cache) / "exit").glob("x_*.parquet"))],
                  ignore_index=True)
    rep = {"picks_with_bars": len(t)}
    for side, name in ((1, "longs"), (-1, "shorts")):
        s = t[t["side"] == side].reset_index(drop=True)
        n = table(s)
        res = {k: (float((n[k] - n[BASE]).mean()), boot_days(n[k] - n[BASE], s["d"])) for k in ALTS}
        side_rep = {"n": len(s), "days": int(s["d"].nunique()), "mean_net": {k: float(n[k].mean()) for k in ALTS + (BASE,)},
                    "nx3_own_next_close": float(s["nx3_net"].mean()), "vs_next_close": holm(res),
                    "day_leg_gross": float((side * (s["close"] / s["entry"] - 1)).mean()),
                    "overnight_leg_gross": float((side * (s["next_open"] / s["close"] - 1)).mean()),
                    "next_day_leg_gross": float((side * (s["next_close"] / s["next_open"] - 1)).mean()),
                    "mfe_same_day": float(((s["hi"] if side > 0 else s["lo"]) / s["entry"] - 1).mul(side).mean()),
                    "mae_same_day": float(((s["lo"] if side > 0 else s["hi"]) / s["entry"] - 1).mul(side).mean()),
                    "by_year_next_open_minus_base": {str(y): float((n.loc[g.index, "next_open"] - n.loc[g.index, BASE]).mean())
                                                     for y, g in s.groupby("year")}}
        if side > 0:
            side_rep["too_few"] = len(s) < MIN_TRADES
            side_rep["passing_exits"] = [k for k, v in side_rep["vs_next_close"].items() if v["passes"]] if len(s) >= MIN_TRADES else []
        rep[name] = side_rep
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    tmp = o / "NX3EXIT.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(o / "NX3EXIT.json")
    print(json.dumps({k: rep["longs"][k] for k in ("n", "passing_exits", "mean_net")}, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/NX3EXIT")
    ap.add_argument("--minutes", type=float, default=300)
    a = ap.parse_args()
    if stage_bars(a.cache, time.monotonic() + 60 * a.minutes):
        stage_run(a.cache, a.out)


if __name__ == "__main__":
    main()
