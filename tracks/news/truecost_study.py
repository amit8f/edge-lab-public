"""V7 (research/prereg/V7.md): NX3-HI's past trades at the ask or bid really quoted, instead of a bar price plus a
half-spread. A measurement.

    python -m tracks.news.truecost_study --stage quotes|run --cache cache/nx1 --out research/results/V7

quotes: per month of COST-HI's trades, quotes, first trades and the raw bar at the entry minute -> cache
nx3/v7/v_<month>.parquet (derived numbers only). run: summaries. Needs models5_study's picks and cost1_study's quotes.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import costs as AC
from core import alpaca
from core import costs as C
from core.env import alpaca_headers
from tracks.news import cost1_study as Q
from tracks.news import costhi_study as K
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

DATA = "https://data.alpaca.markets/v2/stocks"
LATE = pd.Timedelta(seconds=10)
MAX_GAP = 0.20
PACE = 0.31
KEY = ["symbol", "d", "t"]


# ---------- pure helpers (tested) ----------

def retail_share(trades, quotes, side):
    """Mean share of the half-spread paid by off-exchange sub-penny trades in the direction `side`, and their number.
    Signed by the midpoint of the quote in force; None without one."""
    qt = [(pd.Timestamp(q["t"]), q) for q in quotes if C.as_of([q], pd.Timestamp.max.tz_localize("UTC"))]
    qt.sort(key=lambda x: x[0])
    times = [x[0] for x in qt]
    out = []
    for r in trades:
        cents = round(r["p"] * 100, 6) % 1
        if r.get("x") != "D" or min(cents, 1 - cents) < 1e-3 or 0.4 <= cents <= 0.6:
            continue
        i = np.searchsorted(times, pd.Timestamp(r["t"]), side="left") - 1 if times else -1
        if i < 0:
            continue
        q = qt[i][1]
        mid, hs = (q["ap"] + q["bp"]) / 2, (q["ap"] - q["bp"]) / 2
        paid = side * (r["p"] - mid) / hs
        if 0 < paid <= 3:
            out.append(paid)
    return (float(np.mean(out)), len(out)) if out else (np.nan, 0)


def fill_gross(side, ret, raw_open, fill):
    """Signed gross return when the entry is `fill` (raw price) instead of the bar's open that `ret` starts from."""
    return np.asarray(side) * ((1 + np.asarray(ret, float)) * np.asarray(raw_open, float) / np.asarray(fill, float) - 1)


def fees(price, short, days, commission=True):
    """Cost of a $500 round trip without any spread: commission, sale fees and borrow, as N.cost_frac counts them."""
    out = []
    for p, s, d in zip(np.asarray(price, float), np.asarray(short, bool), np.asarray(days, float)):
        sh, book = max(1, int(N.NOTIONAL // p)), "main" if p >= 5 else "penny"
        c = AC.regulatory(sh, p, True) + (2 * AC.commission(sh, p) if commission else 0.0)
        out.append((c + (AC.borrow_cost(book, sh * p, d) if s else 0.0)) / (sh * p))
    return np.asarray(out)


def clean(bid, ask, raw_open):
    """True where the quote exists and its midpoint is within MAX_GAP of the bar's open."""
    mid = (np.asarray(bid, float) + np.asarray(ask, float)) / 2
    with np.errstate(invalid="ignore"):
        return np.abs(mid / np.asarray(raw_open, float) - 1) <= MAX_GAP


# ---------- download ----------

def fetch(kind, symbols, start, end, headers, **extra):
    """{symbol: rows} from a multi-symbol SIP endpoint ('quotes', 'trades' or 'bars'), all pages."""
    out, token = {}, None
    while True:
        p = {"symbols": ",".join(symbols), "start": start.isoformat(), "end": end.isoformat(), "feed": "sip",
             "limit": 10000, **extra}
        if token:
            p["page_token"] = token
        js = alpaca.get(f"{DATA}/{kind}", p, headers=headers)
        for s, rows in (js.get(kind) or {}).items():
            out.setdefault(s, []).extend(rows)
        token = js.get("next_page_token")
        time.sleep(PACE)
        if not token:
            return out


def measure(symbols, sides, et, headers, get=fetch):
    """Rows for the trades entered at minute `et` (New York time)."""
    t = pd.Timestamp(et, tz=X.ET).tz_convert("UTC")
    near, far = C.WINDOWS
    q = get("quotes", symbols, t - near, t + LATE, headers)
    todo = [s for s in symbols if C.as_of(q.get(s, []), t) is None]
    if todo:
        for s, rows in get("quotes", todo, t - far, t - near, headers).items():
            q[s] = rows + q.get(s, [])
    tr = get("trades", symbols, t, t + LATE, headers)
    bars = get("bars", symbols, t, t, headers, timeframe="1Min", adjustment="raw")
    rows = []
    for s, side in zip(symbols, sides):
        a, b = C.as_of(q.get(s, []), t), C.as_of(q.get(s, []), t + LATE)
        o = [x["o"] for x in bars.get(s, []) if pd.Timestamp(x["t"]) == t]
        paid, n = retail_share(tr.get(s, []), q.get(s, []), side)
        rows.append({"symbol": s, "entry_t": et, "raw_open": o[0] if o else np.nan,
                     "bid": a["bp"] if a else np.nan, "ask": a["ap"] if a else np.nan,
                     "bid10": b["bp"] if b else np.nan, "ask10": b["ap"] if b else np.nan, "paid": paid, "n_paid": n})
    return rows


def books(p):
    return {"NX3_HI": K.slots(p, np.ones(len(p), bool)), "SKIP_WIDE": K.slots(p, Q.keep_mask(p["hs_in"], K.SPREAD_MAX))}


def with_entry_time(cache, p):
    ev = pd.concat([pd.read_parquet(f, columns=[*KEY, "entry_t"])
                    for f in sorted((X.nx3dir(cache) / X.TRADES).glob("t_*.parquet"))], ignore_index=True)
    n = len(p)
    p = p.merge(ev.drop_duplicates(KEY), on=KEY, how="left")
    assert len(p) == n and p["entry_t"].notna().all(), "a trade has no entry minute"
    return p


def stage_quotes(cache, deadline):
    p = with_entry_time(cache, K.load(cache))
    p = p[np.logical_or(*books(p).values())]
    h, out = alpaca_headers(), X.nx3dir(cache) / "v7"
    for m, gm in p.groupby(p["d"].dt.to_period("M")):
        f = out / f"v_{m}.parquet"
        if f.exists():
            continue
        rows = []
        for et, g in gm.groupby("entry_t"):
            if time.monotonic() > deadline:
                return False
            g = g.drop_duplicates("symbol")
            rows += measure(list(g["symbol"]), list(g["side"]), et, h)
        r = pd.DataFrame(rows)
        N.atomic_parquet(r, f)
        print(f"[v7 quotes] {m}: {len(r)} trades, quote {r['ask'].notna().mean():.0%}, "
              f"bar {r['raw_open'].notna().mean():.0%}")
    return True


# ---------- summary ----------

def describe(p, mask, days):
    t = p[mask & p["ok"]]
    cols = [c for c in p if c.startswith("net_")]
    late = t["mins_open"] > 1.5             # minutes from the open to the entry bar; the open's news enters at 1
    cut = {"all": t, "longs": t[t["side"] > 0], "shorts": t[t["side"] < 0], "2019_2023": t[t["year"] <= 2023],
           "2024_2025": t[t["year"] >= 2024], "at_open": t[~late], "later": t[late]}
    miss = p[mask & ~p["ok"]]
    daily = {c: X.tstat(K.daily(p.assign(net_m=p[c]), mask & p["ok"], days)) for c in cols}
    paid = t.loc[t["n_paid"] > 0, "paid"]
    return {"trades": int(mask.sum()), "measured": int(len(t)),
            "missing": {"n": int(len(miss)), "old_net": float(miss["net_old_ibkr"].mean()) if len(miss) else None},
            "net_per_trade": {k: {"n": int(len(g)), **{c: float(g[c].mean()) for c in cols}} for k, g in cut.items() if len(g)},
            "daily": daily,
            "open_vs_mid_in_half_spreads": {k: {"median": float(g["gap"].median()),
                                                "pooled": float(g["gap_px"].mean() / g["hs_px"].mean())}
                                            for k, g in cut.items() if len(g)},
            "open_vs_mid_mean": float(t["gap_px"].mean()), "half_spread_mean": float(t["hs_px"].mean()),
            "small_investor_share_of_spread": {"trades_with_one": int(len(paid)), "median": float(paid.median()),
                                               "mean": float(paid.mean())}}


def run(p):
    """p: COST-HI's candidates with this study's columns."""
    side, short = p["side"].to_numpy(), p["side"].to_numpy() < 0
    p = p.copy()
    p["ok"] = clean(p["bid"], p["ask"], p["raw_open"]) & clean(p["bid10"], p["ask10"], p["raw_open"])
    mid = (p["bid"] + p["ask"]) / 2
    p["hs_px"] = (p["ask"] - p["bid"]) / 2 / mid
    p["gap_px"] = side * (p["raw_open"] / mid - 1)
    p["gap"] = p["gap_px"] / p["hs_px"]
    ibkr, free = fees(p["price"], short, p["days"]), fees(p["price"], short, p["days"], commission=False)
    at = fill_gross(side, p["ret"], p["raw_open"], np.where(short, p["bid"], p["ask"]))
    at10 = fill_gross(side, p["ret"], p["raw_open"], np.where(short, p["bid10"], p["ask10"]))
    p["net_old_ibkr"], p["net_old_free"] = p["net_m"], p["net_m"] + ibkr - free
    p["net_quote_ibkr"], p["net_quote_free"] = at - ibkr, at - free
    p["net_quote10_ibkr"], p["net_quote10_free"] = at10 - ibkr, at10 - free
    days = pd.DatetimeIndex(sorted(p["d"].unique()))
    return {"study": "V7", "prereg": "research/prereg/V7.md", "main_number": "net_quote_ibkr", "days": int(len(days)),
            **{k: describe(p, m, days) for k, m in books(p).items()}}


def stage_run(cache, out):
    p = with_entry_time(cache, K.load(cache))
    need = set(p.loc[np.logical_or(*books(p).values()), "d"].dt.to_period("M").astype(str))
    files = sorted((X.nx3dir(cache) / "v7").glob("v_*.parquet"))
    missing = need - {f.stem[2:] for f in files}
    if missing:
        raise SystemExit(f"v7 quotes unfinished: {len(missing)} months missing; run this stage again")
    n = len(p)
    q = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["symbol", "entry_t"])
    p = p.merge(q, on=["symbol", "entry_t"], how="left")
    assert len(p) == n, "the merge added rows"
    rep = run(p)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "V7_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["quotes", "run"])
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/V7")
    ap.add_argument("--minutes", type=float, default=280)
    a = ap.parse_args()
    if a.stage == "quotes":
        stage_quotes(Path(a.cache), time.monotonic() + 60 * a.minutes)
    else:
        stage_run(Path(a.cache), a.out)


if __name__ == "__main__":
    main()
