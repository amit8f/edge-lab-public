"""IBS1 (research/prereg/IBS1.md): buy index funds near their low of the day at 15:45, sell at the next close. Spreads are measured first.

Usage: python -m tracks.main.shortterm.screen_ibs1 [--cache cache/m4] [--out research/results/IBS1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca, costs, stats
from core.bars import BARS_URL, fetch_daily_bars, to_frames
from core.env import alpaca_headers
from tracks.main import timing as T
from tracks.main.rebal1_study import HOLDOUT

FUNDS = "QQQ IWM EWJ EWH FXI EWU EWG EWQ EWP EWA EPI EWD EWS EWI EWY".split()
FIRST, LAST = pd.Timestamp("2016-01-04"), pd.Timestamp("2025-09-30")
CUT, EXTRA, MAX_COST, SAMPLE_DAYS, SEED, LAGS, TRIALS = 0.10, 0.0001, 0.0005, 60, 20261228, 5, 256


def day_points(b):
    """15-minute bars of one fund (t in UTC) -> per New York day: high, low and price at 15:45, from regular-hours bars that have ended by then."""
    t = pd.to_datetime(b["t"], utc=True).dt.tz_convert("America/New_York")
    m = t.dt.hour * 60 + t.dt.minute
    b = b.assign(day=t.dt.tz_localize(None).dt.normalize(), m=m)[(m >= 570) & (m <= 930) & (b["v"] > 0)].sort_values(["day", "m"])
    g = b.groupby("day")
    out = pd.DataFrame({"high": g["h"].max(), "low": g["l"].min(), "price": g["c"].last(), "last": g["m"].last(), "first": g["m"].first()})
    return out[(out["last"] == 930) & (out["first"] == 570)][["high", "low", "price"]]


def ibs(p):
    span = p["high"] - p["low"]
    return ((p["price"] - p["low"]) / span).where(span > 0)


def held(signal, lag=1):
    """Weights during each day's close-to-close return: 1/n in each fund that signalled at the close `lag` days before."""
    return signal.shift(lag, fill_value=False).astype(float) / signal.shape[1]


def net_parts(w, x, cost):
    """Daily cost: half a fund's round trip on every change in its weight."""
    return (T.turnover(w) * cost / 2).sum(axis=1)


def fetch15(sym, year, cache, h):
    f = cache / "etf15m" / f"{sym}_{year}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    rows, tok = [], None
    while True:
        p = {"symbols": sym, "timeframe": "15Min", "start": f"{year}-01-01T00:00:00Z", "end": f"{min(pd.Timestamp(f'{year}-12-31'), LAST):%Y-%m-%d}T23:59:59Z", "feed": "sip",
             "adjustment": "raw", "limit": 10000}
        if tok:
            p["page_token"] = tok
        js = alpaca.get(BARS_URL, p, headers=h)
        rows += (js.get("bars") or {}).get(sym, []) or []
        tok = js.get("next_page_token")
        if not tok:
            break
    d = pd.DataFrame(rows)[["t", "h", "l", "c", "v"]]
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    d.to_parquet(tmp)
    tmp.replace(f)
    return d


def spreads(full_days, h):
    """Median full quoted spread at 15:59 per fund, over random full trading days."""
    pick = np.random.default_rng(SEED).choice(len(full_days), SAMPLE_DAYS, replace=False)
    was, costs.INSTANTS = costs.INSTANTS, ["15:59"]
    try:
        rows = [x for i in sorted(pick) for x in costs.measure_day(full_days[i], FUNDS, h)]
    finally:
        costs.INSTANTS = was
    d = pd.DataFrame(rows)
    return 2 * d.groupby("symbol")["half_spread"].median().reindex(FUNDS), d.groupby("symbol")["half_spread"].count().reindex(FUNDS)


def verdict(m, p, own, alpha):
    c = {"1_t3": m["mean"] > 0 and m["t"] >= 3, "2_shifts": p < 0.01, "3_own_return": own > 0, "4_factor_alpha": alpha["alpha"] > 0 and alpha["t"] >= 2}
    return c, "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if m["mean"] > 0 and m["t"] >= 1.5 and own > 0 else "FAILED"


def book(w, x, cost, rf):
    """(value added after costs, return over T-bills after costs), daily."""
    c = net_parts(w, x, cost)
    over = x.sub(rf, axis=0)
    return T.added(w, over) - c, (w * over).sum(axis=1) - c


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    h = alpaca_headers()
    cal = alpaca.trading_calendar(FIRST.date(), LAST.date())
    cal["date"] = pd.to_datetime(cal["date"])
    full = pd.DatetimeIndex(cal.loc[cal["close"].astype(str).str[:5] == "16:00", "date"])
    res = {"idea": "IBS1", "count": "241 (256 with phase 1)"}
    sp, n = spreads(full, h)
    cost = sp + EXTRA
    res["costs"] = {"round_trip": cost.to_dict(), "average": float(cost.mean()), "quotes": n.to_dict()}
    print(json.dumps(res, indent=1, default=float), flush=True)
    daily = to_frames(fetch_daily_bars(FUNDS, f"{FIRST:%Y-%m-%d}", f"{LAST:%Y-%m-%d}", "all", h))
    days = pd.DatetimeIndex(cal["date"])
    close = pd.DataFrame({s: daily[s]["c"] for s in FUNDS}).reindex(days)
    open_ = pd.DataFrame({s: daily[s]["o"] for s in FUNDS}).reindex(days)
    pts = {s: day_points(pd.concat([fetch15(s, y, cache, h) for y in range(FIRST.year, LAST.year + 1)], ignore_index=True)) for s in FUNDS}
    score = pd.DataFrame({s: ibs(p) for s, p in pts.items()}).reindex(days)
    score.loc[~days.isin(full)] = np.nan
    cover = score.reindex(full).notna().mean()
    res["data_check"] = {"days": len(days), "full_days": len(full), "coverage": cover.to_dict(), "missing_closes": int(close.isna().sum().sum())}
    if cost.isna().any() or res["costs"]["average"] > MAX_COST:
        res["stopped"] = "costs above the registered limit; no return was computed"
    elif cover.min() < 0.95 or res["data_check"]["missing_closes"] > 15:
        res["stopped"] = "data check failed; no return was computed"
    else:
        x = close.ffill().pct_change(fill_method=None).iloc[1:]
        ff, sha = stats.fetch_french(stats.FF5 + "_daily")
        rf = pd.Series(ff["RF"].to_numpy(), index=pd.DatetimeIndex(ff.index)).reindex(x.index).ffill()
        sig = score < CUT
        w = held(sig).reindex(x.index)
        add, net = book(w, x, cost, rf)
        over, on = x.sub(rf, axis=0), w > 0
        own = float((over.where(on).sum().sum() - (T.turnover(w) * cost / 2).sum().sum() * len(FUNDS)) / on.sum().sum())
        (ff5, s1), (umd, s2) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
        m = T.by_month(net)
        alpha = stats.factor_alpha(m, m.index, ff5, umd, 6)
        p = T.shift_p(w, over, np.random.default_rng(SEED))
        c, v = verdict(T.mean_t(add, LAGS), p, own, alpha)
        line = lambda ww, xx=x, cc=cost: {"added": T.mean_t(book(ww, xx, cc, rf)[0], LAGS), "over_tbills_a_year": float(book(ww, xx, cc, rf)[1].mean() * 252)}
        only = lambda names: line(w.where(w.columns.isin(names), 0.0))
        hi, lo = (pd.DataFrame({s: daily[s][k] for s in FUNDS}).reindex(days) for k in "hl")
        final = ((close - lo) / (hi - lo)).where(hi > lo)
        final.loc[~days.isin(full)] = np.nan
        o2o = (open_.shift(-1) / open_ - 1).iloc[1:].fillna(0.0)
        res |= {"verdict": v, "conditions": c, "primary": T.mean_t(add, LAGS), "shift_p": p, "own_net_a_fund_day": own, "factor_alpha": alpha,
                "book": T.curve(net + rf, rf), "over_tbills_a_year": float(net.mean() * 252), "dollars_a_year_on_5000": 5000 * float(net.mean() * 252),
                "share_of_days_held": float(on.mean().mean()), "round_trips_a_year": float((T.turnover(w).sum().sum() * len(FUNDS) / 2) / (len(w) / 252)),
                "before_costs": line(w, cc=cost * 0), "signal_from_the_final_close": line(held(final < CUT).reindex(x.index)), "bought_at_the_next_open": line(w, o2o),
                "us_funds": only(["QQQ", "IWM"]), "country_funds": only([s for s in FUNDS if s not in ("QQQ", "IWM")]), "each_fund": {s: only([s])["added"] for s in FUNDS},
                "since_2020": T.mean_t(add["2020-01-01":], LAGS), "by_year": {int(y): float(g.sum()) for y, g in net.groupby(net.index.year)},
                "deflated_sharpe": stats.deflated_sharpe(m, TRIALS), "sha256": [sha, s1, s2]}
    (out / "IBS1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/IBS1")
    ap.add_argument("--cache", default="cache/m4")
    ap.add_argument("--budget-min")
    a = ap.parse_args()
    run(Path(a.cache), Path(a.out))


if __name__ == "__main__":
    main()
