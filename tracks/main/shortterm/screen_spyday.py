"""SPYDAY1 (research/prereg/SPYDAY1.md): follow SPY when it leaves its normal range for the time of day, out by the close.

Usage: python -m tracks.main.shortterm.screen_spyday [--cache cache/m4] [--out research/results/SPYDAY1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca, stats
from core.env import alpaca_headers

ET = "America/New_York"
FIRST, LAST = "2016-01-04", "2025-09-30"
LOOK, COST, LAGS, SEED, DRAWS, TRIALS, TAX = 14, 0.0001, 5, 231, 200, 246, 0.25
PAPER_SHARE_COST = 0.0045
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"


# ---------- rule (tested) ----------

def grid(bars, cal):
    """Regular-session minutes of each day: {date: dict(o, c, v, vw)} arrays, one row a minute from 9:30 to the close.
    A missing minute takes the last price (or the next one, before the first trade) and no volume."""
    out = {}
    by = dict(tuple(bars[bars["v"] > 0].groupby("date")))
    for d, close in cal:
        n = (pd.Timestamp(close) - pd.Timestamp("09:30")) // pd.Timedelta(minutes=1)
        g = by.get(d)
        if g is None:
            continue
        g = g[(g["m"] >= 0) & (g["m"] < n)].set_index("m").reindex(range(n))
        if g["c"].notna().sum() < 0.9 * n:
            continue
        c = g["c"].ffill()
        o = g["o"].fillna(c.shift(1)).bfill()
        c = c.fillna(o)
        out[d] = {"o": o.to_numpy(), "c": c.to_numpy(), "v": g["v"].fillna(0).to_numpy(), "vw": g["vw"].fillna(c).to_numpy()}
    return out


def day_trades(day, prev_close, sigma, delay=1):
    """Trades of one session: list of (side, entry, exit, entry minute). sigma[i] = normal move at minute i."""
    o, c, n = day["o"], day["c"], len(day["c"])
    cv = np.cumsum(day["v"])
    vwap = np.cumsum(day["v"] * day["vw"]) / np.where(cv > 0, cv, np.nan)
    hi, lo = max(o[0], prev_close), min(o[0], prev_close)
    pos, out, ent, at = 0, [], None, None
    for i in range(30, n - 29, 30):
        p, vw, s = c[i - 1], vwap[i - 1], sigma[i - 1]
        if not (np.isfinite(s) and np.isfinite(vw)):
            continue
        up, dn, fill = hi * (1 + s), lo * (1 - s), o[i + delay]
        if (pos > 0 and p < max(up, vw)) or (pos < 0 and p > min(dn, vw)):
            out.append((pos, ent, fill, at))
            pos = 0
        if pos == 0:
            pos = 1 if p > max(up, vw) else -1 if p < min(dn, vw) else 0
            if pos:
                ent, at = fill, i
    if pos:
        out.append((pos, ent, c[-1], at))
    return out


def trades(days, delay=1):
    """All trades and the list of scored sessions. The range uses the previous LOOK sessions only."""
    keys, rows, scored = list(days), [], []
    full = max(len(d["c"]) for d in days.values())
    mv = np.full((len(keys), full), np.nan)
    for k, d in enumerate(keys):
        c = days[d]["c"]
        mv[k, :len(c)] = np.abs(c / days[d]["o"][0] - 1)
    for k in range(LOOK, len(keys)):
        past = mv[k - LOOK:k]
        have = np.isfinite(past).sum(0)
        sigma = np.where(have > 0, np.nansum(past, axis=0) / np.maximum(have, 1), np.nan)
        d = keys[k]
        scored.append(d)
        for side, a, b, at in day_trades(days[d], days[keys[k - 1]]["c"][-1], sigma, delay):
            rows.append((d, side, a, b, at, days[d]["o"][0]))
    return pd.DataFrame(rows, columns=["date", "side", "entry", "exit", "minute", "open"]), pd.DatetimeIndex(scored)


def daily(tr, scored, cost=COST, per_share=0.0, size=None):
    """Net return on the account of each scored session; `size` scales a day's exposure (1 = the whole account)."""
    gross = tr["side"] * (tr["exit"] - tr["entry"]) / tr["open"]
    fee = (cost * (tr["entry"] + tr["exit"]) + 2 * per_share) / tr["open"]
    r = (gross - fee).groupby(tr["date"]).sum().reindex(scored, fill_value=0.0)
    return r if size is None else r * size.reindex(scored)


def random_side(tr, scored, cost=COST):
    """Same trades, each with a random side: mean of DRAWS draws a day."""
    rng = np.random.default_rng(SEED)
    flip = rng.choice([-1.0, 1.0], size=(DRAWS, len(tr))).mean(0)
    return daily(tr.assign(side=flip), scored, cost)


def vol_size(days, scored, cap):
    """Exposure for a 2% daily swing from the previous 14 daily returns, at most `cap`."""
    c = pd.Series({d: v["c"][-1] for d, v in days.items()})
    return (0.02 / c.pct_change().rolling(LOOK).std().shift(1)).clip(upper=cap).reindex(scored)


# ---------- numbers ----------

def nw(x, lags=LAGS):
    r = stats.ols_hac(np.asarray(x, float), np.zeros((len(x), 0)), lags)
    return {"mean": r["alpha"], "t": r["t"], "n": r["n"]}


def boot(x, draws=2000):
    x, rng = np.asarray(x, float), np.random.default_rng(SEED)
    return [float(q) for q in np.quantile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(draws)], [0.025, 0.975])]


def after_tax(r, yearly):
    """Growth a year after 25% tax: on each year's gain with losses carried forward, or once at the end."""
    years = len(r) / 252
    if not yearly:
        g = float((1 + r).prod()) - 1
        return float((1 + g - TAX * max(g, 0)) ** (1 / years) - 1)
    val, carry = 1.0, 0.0
    for _, y in r.groupby(r.index.year):
        gain = val * (float((1 + y).prod()) - 1)
        base = gain + carry
        val, carry = val + gain - TAX * max(base, 0), min(base, 0)
    return float(val ** (1 / years) - 1)


def describe(r):
    r = r.dropna()                                  # a sized version has no size on its first session
    eq = np.r_[1.0, (1 + r).cumprod()]
    return {"growth_a_year": float(eq[-1] ** (252 / len(r)) - 1), "swing_a_year": float(r.std() * np.sqrt(252)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)), "largest_fall": float((1 - eq / np.maximum.accumulate(eq)).max())}


def replication(days):
    """The paper's own settings on 2020-07 to 2024-12, against a published copy of it."""
    tr, sc = trades(days, delay=0)
    r = daily(tr, sc, 0.0, PAPER_SHARE_COST, vol_size(days, sc, 4))
    r = r[(r.index >= "2020-07-01") & (r.index <= "2024-12-31")]
    n = tr["date"].between("2020-07-01", "2024-12-31").sum()
    out = {"sharpe": describe(r)["sharpe"], "trades_a_day": float(n / len(r)), "days": len(r)}
    return {**out, "ok": bool(out["sharpe"] >= 1.0 and 0.7 <= out["trades_a_day"] <= 1.2)}


def primary(tr, sc, ff5, umd):
    r = daily(tr, sc)
    m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    res = {"net": nw(r), "ci95": boot(r), "vs_random": nw(r - random_side(tr, sc)),
           "alpha": stats.factor_alpha(m.to_numpy(), m.index, ff5, umd, 3), "since_2021": nw(r[r.index >= "2021-01-01"]),
           "deflated_sharpe": stats.deflated_sharpe(r, TRIALS)}
    c = {"1_net_t3": res["net"]["mean"] > 0 and res["net"]["t"] >= 3 and res["ci95"][0] > 0,
         "2_beats_random": res["vs_random"]["mean"] > 0 and res["vs_random"]["t"] >= 2,
         "3_factor_alpha": res["alpha"]["alpha"] > 0 and res["alpha"]["t"] >= 2,
         "4_since_2021": res["since_2021"]["mean"] > 0}
    near = res["net"]["mean"] > 0 and res["vs_random"]["t"] >= 1.5
    return {**res, "conditions": c, "verdict": "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"}


# ---------- data ----------

def bars(sym, h, timeframe, adjustment, start, end):
    rows, tok = [], None
    while True:
        p = {"symbols": sym, "timeframe": timeframe, "start": start, "end": end, "feed": "sip", "adjustment": adjustment,
             "limit": 10000, **({"page_token": tok} if tok else {})}
        j = alpaca.get(BARS_URL, p, headers=h)
        rows += [(b["t"], b["o"], b["c"], b["v"], b["vw"]) for b in (j.get("bars") or {}).get(sym, [])]
        tok = j.get("next_page_token")
        if not tok:
            break
    d = pd.DataFrame(rows, columns=["t", "o", "c", "v", "vw"])
    t = pd.to_datetime(d.pop("t"), utc=True).dt.tz_convert(ET).dt.tz_localize(None)
    d["date"] = t.dt.normalize()
    d["m"] = t.dt.hour * 60 + t.dt.minute - 570
    return d


def minutes(sym, cache, h):
    """One-minute raw bars, cached a year at a time."""
    d = Path(cache) / "spyday"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for y in range(int(FIRST[:4]), int(LAST[:4]) + 1):
        f = d / f"{sym}_{y}.parquet"
        if not f.exists():
            a, b = max(f"{y}-01-01", FIRST), min(f"{y}-12-31", LAST)
            u = bars(sym, h, "1Min", "raw", f"{a}T05:00:00Z", f"{b}T23:59:00Z")
            u = u[(u["m"] >= 0) & (u["m"] < 390)]
            u.to_parquet(f.with_suffix(".tmp"))
            f.with_suffix(".tmp").replace(f)
            print(f"{sym} {y}: {len(u)} minutes")
        out.append(pd.read_parquet(f))
    return pd.concat(out, ignore_index=True)


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    h = alpaca_headers()
    cal = alpaca.trading_calendar(FIRST, LAST)
    cal = list(zip(cal["date"], cal["close"]))
    days = grid(minutes("SPY", cache, h), cal)
    rep = replication(days)
    res = {"idea": "SPYDAY1", "count": "231 (246 with phase 1)", "sessions": len(cal), "sessions_kept": len(days), "replication": rep}
    print(json.dumps(res))
    if not rep["ok"]:
        res["stopped"] = "the pipeline check failed; no other number was computed"
    else:
        (ff5, s1), (umd, s2) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
        tr, sc = trades(days)
        r = daily(tr, sc)
        px = bars("SPY", h, "1Day", "all", FIRST, LAST).set_index("date")["c"]
        hold = px.pct_change().reindex(sc).fillna(0.0)
        res |= {"sha256": {"ff5": s1, "umd": s2}, "primary": primary(tr, sc, ff5, umd)}
        t0, s0 = trades(days, delay=0)
        q = grid(minutes("QQQ", cache, h), cal)
        qt, qs = trades(q)
        gross = tr["side"] * (tr["exit"] / tr["entry"] - 1)
        res["reported"] = {
            "book": describe(r), "hold_spy": describe(hold),
            "after_tax_growth": {"book": after_tax(r, True), "hold_spy": after_tax(hold, False)},
            "trades": len(tr), "trades_a_day": len(tr) / len(sc), "gross_per_trade": float(gross.mean()), "winners": float((gross > 2 * COST).mean()),
            "by_year": {int(y): {"book": float((1 + g).prod() - 1), "hold": float((1 + hold[g.index]).prod() - 1)} for y, g in r.groupby(r.index.year)},
            "longs": nw(daily(tr[tr["side"] > 0], sc)), "shorts": nw(daily(tr[tr["side"] < 0], sc)),
            "at_cost_a_side": {str(c): {**describe(daily(tr, sc, c)), "t": nw(daily(tr, sc, c))["t"]} for c in (0.00003, 0.0002, 0.0004)},
            "no_delay": nw(daily(t0, s0)), "sized_2x": describe(daily(tr, sc, size=vol_size(days, sc, 2))),
            "sized_4x": describe(daily(tr, sc, size=vol_size(days, sc, 4))),
            "qqq": {**describe(daily(qt, qs)), **nw(daily(qt, qs))}}
        tr.to_csv(out / "SPYDAY1_trades.csv", index=False)
    (out / "SPYDAY1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/m4")
    ap.add_argument("--out", default="research/results/SPYDAY1")
    ap.add_argument("--budget-min")                 # the study job passes it; the download takes minutes
    a = ap.parse_args()
    run(Path(a.cache), Path(a.out))


if __name__ == "__main__":
    main()
