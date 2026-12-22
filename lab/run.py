"""OPPS1 nightly build (research/prereg/OPPS1.md). Reads NX3's and BOOM1's live logs and Alpaca SIP bars, writes
append-only, hash-chained files under <state>/lab/ (orphan branch `state-lab`). Changes nothing it reads.

    python -m lab.run --state st-lab --nx3 st/state-nx3 --boom st/state-boomshort [--start 2026-10-26] [--day D]

Each night builds, for every day from --start (default: 5 sessions back) to the last closed session, whatever is not
logged yet: movers/<d>, health/<d>, and news/<d> once d's trades have exited (the next session has closed).
"""
import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca
from core.env import alpaca_headers
from core.ledger import Ledger
from lab import attrib as AT
from lab import health as H
from lab import report as RP
from lab import movers as MV
from lab import opps as OP
from tracks.news import nx3_study as S

ET = "America/New_York"
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
CHUNK = 200
SUMMARY_DAYS = 20
FIRST_LOG_DAY = pd.Timestamp("2026-10-26")


# ---------- inputs ----------

def read_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def nx3_rec(root, d):
    return read_json(Path(root) / "nx3" / "nx3" / "days" / f"{d:%Y-%m-%d}.json")


def orders_rec(root, d):
    return read_json(Path(root) / "nx3" / "nx3" / "orders" / f"{d:%Y-%m-%d}.json")


def boom_rec(root, d):
    return read_json(Path(root) / "boomshort" / "ledger" / "days" / f"{d:%Y-%m-%d}.json")


def _bars(symbols, start, end, timeframe, adjustment, headers):
    """Multi-symbol SIP bars as one frame (symbol, t, o, h, l, c, v), end capped at now - 16 minutes."""
    rows = []
    for i in range(0, len(symbols), CHUNK):
        tok = None
        while True:
            p = {"symbols": ",".join(symbols[i:i + CHUNK]), "timeframe": timeframe, "start": start,
                 "end": alpaca.sip_end(end), "feed": "sip", "adjustment": adjustment, "limit": 10000}
            if tok:
                p["page_token"] = tok
            j = alpaca.get(BARS_URL, p, headers=headers)
            for sym, bs in (j.get("bars") or {}).items():
                rows += [(sym, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in bs]
            tok = j.get("next_page_token")
            if not tok:
                break
    f = pd.DataFrame(rows, columns=["symbol", "t", "o", "h", "l", "c", "v"])
    f["t"] = pd.to_datetime(f["t"], utc=True).dt.tz_convert(ET).dt.tz_localize(None)
    return f[f["v"] > 0]          # zero-volume bars dropped


def daily(symbols, d, headers):
    start = (d - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    end = pd.Timestamp(d, tz=ET) + pd.Timedelta(hours=23)
    out = {}
    for adj in ("raw", "all"):
        f = _bars(symbols, start, end, "1Day", adj, headers)
        f["date"] = f["t"].dt.normalize()
        out[adj] = f
    return out["raw"], out["all"]


def minutes(symbols, open_t, close_t, headers):
    s = pd.Timestamp(open_t, tz=ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    f = _bars(symbols, s, pd.Timestamp(close_t, tz=ET), "1Min", "raw", headers)
    f = f[f["t"] < close_t]
    return {s: g.reset_index(drop=True) for s, g in f.groupby("symbol")}


# ---------- builds ----------

def _parquet_bytes(df):
    b = io.BytesIO()
    df.to_parquet(b, index=False)
    return b.getvalue()


def build_movers(led, d, ses_row, nx3, boom, universe, headers, now):
    raw, adj = daily(universe, d, headers)
    n_with_bar = int(raw.loc[raw["date"] == d, "symbol"].nunique())
    m = MV.census(raw, adj, d)
    miss_min = 0
    if len(m):
        bars = minutes(sorted(m["symbol"]), ses_row["open_t"], ses_row["close_t"], headers)
        rows = []
        for r in m.itertuples(index=False):
            prev_basis = r.close_raw / (1 + r.ret)
            b = bars.get(r.symbol)
            if b is None or b.empty:
                miss_min += 1
            rows.append(MV.touch(b, prev_basis))
        m = pd.concat([m.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        m = MV.reactive(m)
        news = OP.news_rows(nx3) if nx3 is not None else None
        m = MV.attribute(m, news, boom.get("picks") if boom is not None else None)
    m["day"] = str(d.date())
    m["origin"] = "eod_bars"
    m["backfill"] = bool(now.tz_convert(ET).tz_localize(None).normalize() > d)
    m["built_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    led.write_bytes("lab_movers", str(d.date()), f"movers/{d:%Y-%m-%d}.parquet", _parquet_bytes(_typed(m)))
    return m, len(universe), n_with_bar, miss_min


def _typed(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            vals = df[c].dropna()
            if len(vals) and all(isinstance(v, (bool, np.bool_)) for v in vals):
                df[c] = df[c].astype("boolean")
            elif len(vals) and all(isinstance(v, pd.Timestamp) for v in vals):
                df[c] = pd.to_datetime(df[c])
            elif len(vals) and all(isinstance(v, (int, float, np.integer, np.floating)) for v in vals):
                df[c] = pd.to_numeric(df[c])
            else:
                df[c] = df[c].map(lambda v: None if v is None else str(v))
    return df


def build_news(led, d, nxt, nx3, cal, headers, now):
    df = OP.news_rows(nx3)
    ev = OP.outcome_events(df, d, nxt)
    trades = S.month_trades(ev, S.sessions(cal), headers) if len(ev) else None
    df = OP.add_outcomes(df, trades)
    df["backfill"] = bool(now.tz_convert(ET).tz_localize(None).normalize() > nxt)
    df["built_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    led.write_bytes("lab_news", str(d.date()), f"news/{d:%Y-%m-%d}.parquet", _parquet_bytes(_typed(df)))
    return df


def _summ(root, sub, d):
    f = root / sub / f"{d}.parquet"
    if not f.exists():
        return None
    m = pd.read_parquet(f)
    return (MV.day_summary(m) if len(m) else {"movers": 0}) if sub == "movers" else OP.day_summary(m)


def write_report(led, root, d, ses, today, repo=None, token=None):
    """OPPS2: the day's report (movers of d, NX3 attribution of the session before), its alert, and on the week's
    last session the weekly summary."""
    ds = str(d.date())
    idx = list(ses.index)
    k = idx.index(d)
    prev = str(idx[k - 1].date()) if k else None
    att = read_json(root / "attrib" / f"{prev}.json") if prev else None
    health = read_json(root / "health" / f"{ds}.json")
    rep = RP.daily(ds, _summ(root, "movers", ds), _summ(root, "news", prev) if prev else None, att, health,
                   (att or {}).get("verdict"))
    backfill = bool(today > d + pd.Timedelta(days=1))
    rep["backfill"] = backfill
    rep["ai"] = None if backfill else RP.ai_summary(rep["markdown"])
    led.write_json("lab_report", ds, f"report/{ds}.json", RP.to_json(rep))
    if not backfill and health and health.get("overall") == "fail":
        bad = [x["item"] for x in health.get("inputs", []) if x["status"] == "missing"] + \
              [f["name"] for f in (health.get("jobs") or {}).get("failed_24h", [])]
        url = RP.alert(repo, token, f"Lab alert {ds}: {', '.join(bad)[:80]}",
                       rep["markdown"] + "\n\nOpened by the lab job (research/prereg/OPPS2.md). Close it once handled.")
        print(f"alert: {url}")
    nxt = idx[k + 1] if k + 1 < len(idx) else None
    week = d.isocalendar()[:2]
    if nxt is not None and nxt.isocalendar()[:2] != week and not led.has("lab_weekly", ds):
        lo = str((d - pd.Timedelta(days=d.weekday())).date())
        reps = [read_json(root / "report" / f"{x.date()}.json") for x in idx if lo <= str(x.date()) <= ds]
        reps = [r for r in reps if r] + [RP.to_json(rep)] if not any(r and r["day"] == ds for r in reps) else reps
        ideas = Path("research/IDEAS.md").read_text() if Path("research/IDEAS.md").exists() else None
        md = RP.weekly(reps, ideas, (lo, ds))
        led.write_bytes("lab_weekly", ds, f"weekly/{ds}.md", md.encode())


def write_summary(root, cal_dates):
    """lab/summary.json for the dashboard: the last SUMMARY_DAYS days that have any output (derived; rewritten)."""
    root = Path(root)
    days = []
    for d in sorted({p.stem for sub in ("movers", "news", "health", "attrib", "report") for p in (root / sub).glob("*.*")},
                    reverse=True):
        rec = {"day": d}
        mf, nf, hf = root / "movers" / f"{d}.parquet", root / "news" / f"{d}.parquet", root / "health" / f"{d}.json"
        if mf.exists():
            m = pd.read_parquet(mf)
            rec["movers"] = MV.day_summary(m) if len(m) else {"movers": 0}
            top = m[m["tier"] != "thin"].assign(a=lambda x: x[["hi", "lo"]].abs().max(axis=1)) \
                .sort_values("a", ascending=False).head(25) if len(m) else m
            rec["top"] = [{k: _v(r.get(k)) for k in ("symbol", "tier", "dir_final", "ret", "hi", "lo", "gap", "touch_t",
                                                      "rest_1m_net", "rest_5m_net", "label", "boom_rank", "best_e",
                                                      "first_seen")} for r in top.to_dict("records")]
        if nf.exists():
            rec["news"] = OP.day_summary(pd.read_parquet(nf))
        if hf.exists():
            h = json.loads(hf.read_text())
            rec["health"] = {k: h.get(k) for k in ("overall", "inputs", "jobs", "backfill")}
        af, rf = root / "attrib" / f"{d}.json", root / "report" / f"{d}.json"
        if af.exists():
            a = json.loads(af.read_text())
            rec["attrib"] = {k: a.get(k) for k in ("prediction", "selection", "execution", "verdict", "n")}
        if rf.exists():
            r = json.loads(rf.read_text())
            rec["report"] = {"markdown": r.get("markdown"), "ai": r.get("ai")}
        days.append(rec)
        if len(days) >= SUMMARY_DAYS:
            break
    wk = sorted((root / "weekly").glob("*.md"))
    out = {"generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "days": days,
           "prereg": "research/prereg/OPPS1.md", "weekly": {"day": wk[-1].stem, "markdown": wk[-1].read_text()} if wk else None}
    tmp = root / "summary.json.tmp"
    tmp.write_text(json.dumps(out, separators=(",", ":"), default=str))
    tmp.replace(root / "summary.json")
    return out


def _v(x):
    if x is None or x is pd.NaT:
        return None
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (pd.Timestamp,)):
        return None if pd.isna(x) else x.strftime("%H:%M")
    if isinstance(x, (np.floating, np.integer)):
        return _v(x.item())
    return x


def run(state, nx3_root, boom_root, start=None, day=None, budget_min=50, now=None, headers=None,
        repo=None, token=None):
    now = now or pd.Timestamp.now(tz="UTC")
    headers = headers or alpaca_headers()
    root = Path(state) / "lab"
    led = Ledger(root)
    today = now.tz_convert(ET).tz_localize(None).normalize()
    cal = alpaca.trading_calendar((today - pd.Timedelta(days=90)).date(), (today + pd.Timedelta(days=10)).date())
    ses = S.sessions(cal).set_index("date")
    closed = [d for d in ses.index if ses.loc[d, "close_t"] + pd.Timedelta(minutes=20) <= now.tz_convert(ET).tz_localize(None)]
    last = pd.Timestamp(day) if day else closed[-1]
    first = pd.Timestamp(start) if start else closed[max(0, len(closed) - 5)]
    first = max(first, FIRST_LOG_DAY)
    days = [d for d in closed if first <= d <= last]
    universe = None
    deadline = time.monotonic() + budget_min * 60
    for d in days:
        if time.monotonic() > deadline:
            print("budget spent; the next run resumes")
            break
        nx3, boom = nx3_rec(nx3_root, d), boom_rec(boom_root, d)
        ds = str(d.date())
        if not led.has("lab_movers", ds):
            if universe is None:
                a = alpaca.active_assets()
                universe = sorted(a.loc[a["excl_reason"].isna(), "symbol"])
            m, n_u, n_b, miss = build_movers(led, d, ses.loc[d], nx3, boom, universe, headers, now)
            print(f"{ds}: {len(m)} movers, {n_b}/{n_u} with a bar")
            if not led.has("lab_health", ds):
                backfill = bool(today > d + pd.Timedelta(days=1))    # the timer often fires after midnight ET
                jobs = H.job_failures(repo, token, now) if not backfill else \
                    {"status": "unknown", "note": "backfill: job history not checked", "last": [], "failed_24h": []}
                inputs = H.check_inputs(d, nx3, boom, n_u, n_b, len(m), miss)
                led.write_json("lab_health", ds, f"health/{ds}.json",
                               {"day": ds, "inputs": inputs, "jobs": jobs, "overall": H.overall(inputs, jobs),
                                "backfill": backfill})
        k = list(ses.index).index(d)
        nxt = ses.index[k + 1] if k + 1 < len(ses.index) else None
        if nxt is not None and nxt in closed and nx3 is not None and not led.has("lab_news", ds):
            df = build_news(led, d, nxt, nx3, cal, headers, now)
            print(f"{ds}: {len(df)} news rows, {int(df['net'].notna().sum())} with outcome")
        if led.has("lab_news", ds) and not led.has("lab_attrib", ds) and nxt is not None and nxt in closed:
            df = pd.read_parquet(root / "news" / f"{ds}.parquet")
            a = AT.day(df, (orders_rec(nx3_root, d) or {}).get("orders"), (orders_rec(nx3_root, nxt) or {}).get("orders"))
            a.update(day=ds, verdict=AT.verdict(a), backfill=bool(today > nxt))
            led.write_json("lab_attrib", ds, f"attrib/{ds}.json", a)
        if led.has("lab_movers", ds) and not led.has("lab_report", ds):
            write_report(led, root, d, ses, today, repo, token)
    probs = led.verify()
    if probs:
        raise SystemExit("ledger check failed: " + "; ".join(probs[:5]))
    write_summary(root, list(ses.index))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--nx3", required=True)
    ap.add_argument("--boom", required=True)
    ap.add_argument("--start")
    ap.add_argument("--day")
    ap.add_argument("--budget-min", type=float, default=50)
    a = ap.parse_args(argv)
    run(a.state, a.nx3, a.boom, a.start, a.day, a.budget_min, repo=os.environ.get("GITHUB_REPOSITORY"),
        token=os.environ.get("GH_TOKEN"))


if __name__ == "__main__":
    main()
