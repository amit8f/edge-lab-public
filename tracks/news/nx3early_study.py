"""NX3-EARLY (research/prereg/NX3EARLY.md): NX3's pre-open events decided at tau = max(first headline, 04:00 ET) + 1
minute with the frozen NX3 version 1 model (the open replaced by the last pre-market SIP trade at tau), 3 longs + 3
shorts a day in tau order, entry at the first SIP quote before 9:30 with half-spread <= 0.5% (a long pays the ask, a
short gets the bid), exit at the next close, $500 a trade. Compared with NX3's own pre-open book (9:31 entry, same
exit) on the same measured-cost basis. History 2023-01..2025-09.

    python -m tracks.news.nx3early_study --stage events|minutes|run --cache cache/nx1 --out research/results/NX3EARLY

events: the early news events (headlines up to tau) joined to NX3's cached event inputs -> nx3/early/events.parquet.
minutes: per month, pre-market bars, scores, picks, quotes for both books -> nx3/early/m_<month>.parquet (resumes).
run: the books and the rule. Summary numbers only.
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
from tracks.news import cost1_study as K
from tracks.news import nx1_study as N
from tracks.news import nx3_study as S

FIRST, LAST = pd.Timestamp("2023-01-01"), S.LAST_DAY        # out of NX3's training years; holdout untouched
EARLIEST = pd.Timedelta(hours=4)                             # 04:00 ET: the pre-market start (night session left out)
LAST_FIRST = pd.Timedelta(minutes=5)                         # a pre-open event's first headline is before 9:25
WAIT = pd.Timedelta(minutes=1)
HS_MAX, SIZE, BOOK, CAP = 0.005, 500.0, 5000.0, S.PICKS
T_MIN = 2.0
RES = Path(__file__).resolve().parents[2] / "research" / "results" / "NX3"
MODEL, META = RES / "nx3_v1_news.json", RES / "nx3_v1_meta.json"
STOCK_COLS = ["symbol", "d", "novelty", *N.STOCK_INPUTS, *N.MARKET_INPUTS, "prev_c", "dv20", "next"]


def edir(cache):
    return S.nx3dir(cache) / "early"


# ---------- pure helpers (tested) ----------

def early_events(rows, ses, earliest=None):
    """Deduplicated headline rows -> per (symbol, d) whose first headline after the previous close comes before
    open - 5 minutes: tau = max(first headline, 04:00) + 1 minute and the news inputs over the headlines up to tau.
    `earliest` (a Timedelta from midnight, negative for the evening before) replaces 04:00: the dashboard's night preview."""
    r = rows.sort_values("t").copy()
    k = pd.DatetimeIndex(ses["prev_close_t"]).searchsorted(pd.DatetimeIndex(r["t"]), side="left") - 1
    ok = k >= 0
    r, k = r[ok].reset_index(drop=True), k[ok]
    s = ses.iloc[k].reset_index(drop=True)
    r["d"], r["open_t"] = s["date"].to_numpy(), s["open_t"].to_numpy()
    r = r[r["t"] > s["prev_close_t"].to_numpy()]
    if r.empty:
        return pd.DataFrame(columns=["symbol", "d", "tau", *N.NEWS_INPUTS])
    first = r.groupby(["symbol", "d"])["t"].transform("min")
    r = r[first < r["open_t"] - LAST_FIRST]
    first = first[r.index]
    r["tau"] = np.maximum(first, r["d"] + (EARLIEST if earliest is None else earliest)) + WAIT
    r = r[r["t"] <= r["tau"]]
    g = r.groupby(["symbol", "d"])
    e = g.agg(tau=("tau", "first"), n_articles=("id", "size"), lm_neg=("lm_neg", "sum"), lm_pos=("lm_pos", "sum"),
              fb_pos=("fb_pos", "mean"), fb_neg=("fb_neg", "mean"), fb_max_neg=("fb_neg", "max"),
              fb_max_pos=("fb_pos", "max"), fb_neu=("fb_neu", "mean"), head_len=("head_len", "mean"),
              **{f"f_{k}": (f"f_{k}", "max") for k in N.FLAGS})
    e["time_bucket"] = 0                      # every headline is before the open
    e["lm_net"] = e["lm_pos"] - e["lm_neg"]
    return e.reset_index()[["symbol", "d", "tau", *N.NEWS_INPUTS]]


def px_at(bars, tau):
    """The close of the last minute bar that ended by tau (bar start + 1 minute <= tau), or NaN."""
    if bars is None or bars.empty:
        return np.nan
    b = bars[bars["t"] + pd.Timedelta(minutes=1) <= tau]
    return float(b["c"].iloc[-1]) if len(b) else np.nan


def take(day, col="e", cut=1.0, tcol="t"):
    """A day's picks: fired events (|e| >= cut) in time order, ties in symbol order, up to CAP longs and CAP shorts."""
    d = day.sort_values([tcol, "symbol"], kind="stable")
    d = d[np.abs(d[col]) >= cut]
    side = np.where(d[col] > 0, 1, -1)
    d = d.assign(side=side)
    n = d.groupby("side").cumcount()
    return d[n < CAP]


def first_tight(quotes, side, hs_max=HS_MAX):
    """The first quote (time order) with a positive bid and ask and half-spread <= hs_max: (time, fill, half-spread);
    a long fills at the ask, a short at the bid. None if none."""
    for q in quotes:
        bp, ap = q.get("bp") or 0, q.get("ap") or 0
        if bp > 0 and ap > bp and C.half_spread(q) <= hs_max:
            return q["t"], (ap if side > 0 else bp), C.half_spread(q)
    return None


def commission(price, size=SIZE):
    sh = max(1, size // price) if price > 0 else np.nan
    if not np.isfinite(sh):
        return np.nan
    return (AC.fill_cost("main", sh, price, False, 0.0) + AC.fill_cost("main", sh, price, True, 0.0)) / (sh * price)


def daily(p, days):
    """Dollar P&L per session over `days` (no-trade days are zero)."""
    usd = (SIZE * p["net"]).groupby(p["d"]).sum() if len(p) else pd.Series(dtype=float)
    return usd.reindex(days).fillna(0.0)


def report(m, days):
    e, x = m[m["book"] == "early"], m[m["book"] == "nx3"]
    ue, ux = daily(e, days), daily(x, days)
    diff = (ue - ux) / BOOK

    def own(p, u):
        s = u / BOOK
        return {"trades": int(len(p)), "per_trade": float(p["net"].mean()) if len(p) else None,
                "longs_per_trade": float(p.loc[p["side"] > 0, "net"].mean()) if (p["side"] > 0).any() else None,
                "shorts_per_trade": float(p.loc[p["side"] < 0, "net"].mean()) if (p["side"] < 0).any() else None,
                "total_pct_of_5000": float(100 * s.sum()), "day": S.tstat(s.to_numpy(float)),
                "by_year_pct": {str(y): float(100 * g.sum()) for y, g in s.groupby(pd.DatetimeIndex(s.index).year)}}

    both = set(zip(e["symbol"], e["d"])) & set(zip(x["symbol"], x["d"]))
    fired = m[m["book"] == "early_fired"]
    out = {"rule": "NX3-EARLY passes if its daily P&L minus NX3's pre-open book (both $500 a trade, measured costs, "
                   "next-close exit) has mean > 0 with NW t >= 2 over 2023-01..2025-09, no-trade days as zero",
           "sessions": int(len(days)), "early": own(e, ue), "nx3_preopen": own(x, ux),
           "early_minus_nx3": S.tstat(diff.to_numpy(float)),
           "share_early_picks_also_nx3": float(len(both) / len(e)) if len(e) else None,
           "early_fired_no_tight_quote": float(fired["no_quote"].mean()) if len(fired) else None,
           "early_median_minutes_before_open": float(e["mins_before_open"].median()) if len(e) else None}
    d = out["early_minus_nx3"]
    ok = bool(np.isfinite(d["mean"]) and d["mean"] > 0 and d["t_nw"] >= T_MIN)
    near = bool(np.isfinite(d["mean"]) and d["mean"] > 0 and d["t_nw"] >= 1.5)
    out["verdict"] = {"passes": ok, "near_miss": near and not ok,
                      "result": "passed" if ok else ("near miss" if near else "failed")}
    return out


# ---------- data ----------

def model():
    import xgboost as xgb
    b = xgb.Booster()
    b.load_model(str(MODEL))
    cut = float(json.loads(META.read_text())["fire_cut"])

    def eff(X):
        return b.predict(xgb.DMatrix(X)) - b.predict(xgb.DMatrix(S.no_news(X)))
    return eff, cut


def quotes_until(sym, start, end, side, headers):
    """Pages SIP quotes for one symbol from start (naive ET) until the first tight one or end."""
    s = pd.Timestamp(start, tz=S.ET).tz_convert("UTC")
    e = pd.Timestamp(end, tz=S.ET).tz_convert("UTC")
    tok = None
    while True:
        p = {"symbols": sym, "start": s.isoformat(), "end": e.isoformat(), "feed": "sip", "limit": 10000}
        if tok:
            p["page_token"] = tok
        js = alpaca.get(C.QUOTES_URL, p, headers=headers)
        got = first_tight((js.get("quotes") or {}).get(sym, []), side)
        time.sleep(0.31)
        if got:
            return got
        tok = js.get("next_page_token")
        if not tok:
            return None


# ---------- stages ----------

def stage_events(cache):
    f = edir(cache) / "events.parquet"
    if f.exists():
        return True
    ses = S.sessions(S.calendar(cache))
    files = sorted((N.nx1dir(cache) / "tone").glob("tone_*.parquet"))
    last, prev, parts = {}, None, []
    for x in files:
        rows = N.dedup(pd.read_parquet(x), last)
        if len(rows):
            cut = rows["t"].max() - pd.Timedelta(days=3)
            last = {k: t for k, t in last.items() if t >= cut}
        mon = pd.Period(x.stem.removeprefix("tone_"), freq="M")
        if mon.end_time < FIRST - pd.Timedelta(days=40):
            prev = rows[rows["t"] >= rows["t"].max() - pd.Timedelta(days=5)] if len(rows) else None
            continue
        both = rows if prev is None else pd.concat([prev, rows], ignore_index=True)
        e = early_events(both, ses)
        parts.append(e[e["d"].dt.to_period("M") == mon])
        prev = rows[rows["t"] >= rows["t"].max() - pd.Timedelta(days=5)] if len(rows) else None
    ev = pd.concat(parts, ignore_index=True)
    ev = ev[(ev["d"] >= FIRST) & (ev["d"] <= LAST)]
    st = pd.concat([pd.read_parquet(x, columns=[*STOCK_COLS, "kind"], filters=[("d", ">=", FIRST)])
                    for x in sorted((S.nx3dir(cache) / "events").glob("e_*.parquet"))], ignore_index=True)
    st = st[st["kind"] == "real"].drop(columns="kind").drop_duplicates(["symbol", "d"])
    ev = ev.merge(st, on=["symbol", "d"], how="inner")
    edir(cache).mkdir(parents=True, exist_ok=True)
    N.atomic_parquet(ev, f)
    print(f"[early events] {len(ev)} pre-open events {ev['d'].min():%Y-%m-%d}..{ev['d'].max():%Y-%m-%d}", flush=True)
    return True


def month_rows(ev, nx3, ses, eff, cut, h):
    s = ses.set_index("date")
    syms = sorted(set(ev["symbol"]) | set(nx3["symbol"]) | {"SPY"})
    dc = S.daily_closes(syms, s.loc[ev["d"].min(), "prev"], s.loc[ev["d"].max(), "next"], h) if len(ev) else {}
    out = []
    for d, g in ev.groupby("d"):
        o, prev, nxt = s.loc[d, "open_t"], s.loc[d, "prev"], s.loc[d, "next"]
        bars = S.day_bars(sorted(set(g["symbol"]) | {"SPY"}), d, d + EARLIEST, o, h)
        spb = S.on_day_basis(dc, "SPY", prev, d, nxt)
        if spb is None:
            continue
        rows = []
        for r in g.itertuples(index=False):
            basis = S.on_day_basis(dc, r.symbol, prev, d, nxt)
            px, spx = px_at(bars.get(r.symbol), r.tau), px_at(bars.get("SPY"), r.tau)
            if basis is None or not (np.isfinite(px) and np.isfinite(spx)):
                continue
            x = r._asdict() | {"mins_open": 0.0, "r_open": px / basis[0] - 1, "r_react": 0.0, "rv30": np.nan,
                               "spy_open": spx / spb[0] - 1, "exit_c": basis[1]}
            rows.append(x)
        if not rows:
            continue
        day = pd.DataFrame(rows)
        day["e"] = eff(day[S.INPUTS].to_numpy(float))
        fired = take(day, cut=cut, tcol="tau")
        for r in fired.itertuples(index=False):
            got = quotes_until(r.symbol, r.tau + WAIT, o, r.side, h)
            out.append({"book": "early_fired", "symbol": r.symbol, "d": d, "side": r.side, "no_quote": got is None})
            if got is None:
                continue
            qt, fill, hs = got
            ret = r.exit_c / fill - 1
            qt = pd.Timestamp(qt).tz_convert(S.ET).tz_localize(None)
            out.append({"book": "early", "symbol": r.symbol, "d": d, "side": r.side, "e": r.e, "tau": r.tau,
                        "entry_t": qt, "fill": fill, "hs_in": hs, "mins_before_open": (o - qt).total_seconds() / 60,
                        "net": r.side * ret - commission(fill)})
    # NX3's pre-open book on the same days: its cached trades (9:31 entry), measured entry half-spread
    xp = []
    for d, g in nx3.groupby("d"):
        g = g.assign(e=eff(g[S.INPUTS].to_numpy(float)))
        xp.append(take(g, cut=cut, tcol="t"))
    xp = pd.concat(xp, ignore_index=True) if xp else nx3.iloc[0:0]
    hs = {}
    for et, g in xp.groupby("entry_t"):
        for sym, v in K.quote_at(sorted(set(g["symbol"])), et, h).items():
            hs[(sym, et)] = v
    for r in xp.itertuples(index=False):
        price = r.prev_c
        flat = (AC.SPREAD_ROUND_TRIP["main"] if price >= 5 else AC.SPREAD_ROUND_TRIP["penny"]) / 2
        h_in = hs.get((r.symbol, r.entry_t), np.nan)
        cost = (h_in if np.isfinite(h_in) else flat) + commission(r.entry)
        out.append({"book": "nx3", "symbol": r.symbol, "d": r.d, "side": r.side, "e": r.e, "entry_t": r.entry_t,
                    "fill": r.entry, "hs_in": h_in, "net": r.side * r.ret - cost})
    return pd.DataFrame(out)


def stage_minutes(cache, deadline):
    ev = pd.read_parquet(edir(cache) / "events.parquet")
    ses = S.sessions(S.calendar(cache))
    eff, cut = model()
    h = alpaca_headers()
    for m in pd.period_range(FIRST, LAST, freq="M"):
        f = edir(cache) / f"m_{m}.parquet"
        if f.exists():
            continue
        if time.monotonic() > deadline:
            return False
        em = ev[ev["d"].dt.to_period("M") == m]
        tf = S.nx3dir(cache) / S.TRADES / f"t_{m}.parquet"
        nx = pd.read_parquet(tf) if tf.exists() else pd.DataFrame()
        if len(nx):
            nx = nx[(nx["kind"] == "real") & (nx["t"] <= pd.to_datetime(nx["d"]) + pd.Timedelta(hours=9, minutes=30))]
        res = month_rows(em, nx, ses, eff, cut, h) if len(em) else pd.DataFrame()
        N.atomic_parquet(res, f)
        n = res["book"].value_counts().to_dict() if len(res) else {}
        print(f"[early minutes] {m}: {len(em)} events, {n}", flush=True)
    return True


def stage_run(cache, out):
    ms = pd.period_range(FIRST, LAST, freq="M")
    fs = [edir(cache) / f"m_{m}.parquet" for m in ms]
    if not all(f.exists() for f in fs):
        raise SystemExit(f"{sum(f.exists() for f in fs)} of {len(fs)} months; run stage minutes until done")
    m = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    ses = S.sessions(S.calendar(cache))
    days = pd.DatetimeIndex(ses.loc[(ses["date"] >= FIRST) & (ses["date"] <= LAST), "date"])
    rep = report(m, days)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "NX3EARLY.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(out / "NX3EARLY_result.json")
    print(json.dumps(rep, indent=1, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["events", "minutes", "run"], required=True)
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/NX3EARLY")
    ap.add_argument("--budget-min", type=float, default=300)
    a = ap.parse_args()
    if a.stage == "events":
        stage_events(a.cache)
    elif a.stage == "minutes":
        done = stage_minutes(a.cache, time.monotonic() + 60 * a.budget_min)
        print("minutes done" if done else "minutes stopped at the time budget; rerun the stage", flush=True)
    else:
        stage_run(a.cache, a.out)


if __name__ == "__main__":
    main()
