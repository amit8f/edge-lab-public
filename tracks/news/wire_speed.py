"""WIRE0 (research/prereg/WIRE0.md, descriptive): how much earlier do the free press-release wires show a
headline than Benzinga (the source NX3 trades on)? Matches the listener's log (core/listener.py, state-listen)
with Benzinga's headlines from Alpaca by normalised-title hash.

    python -m tracks.news.wire_speed --listen state-listen --out research/results/WIRE0 [--days 20]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca
from core import listener as LI

WIRES = ("PR Newswire", "Business Wire")


def wire_items(root, days):
    rows = []
    for day in days:
        for ln in LI.lines_of(root, day):
            r = json.loads(ln)
            if r.get("kind") == "item" and r.get("source") in WIRES and r.get("title_sha"):
                rows.append({"source": r["source"], "sha": r["title_sha"], "first_seen": r["first_seen_utc"],
                             "window_s": r.get("window_s"), "tickers": ",".join(r.get("tickers") or [])})
    d = pd.DataFrame(rows, columns=["source", "sha", "first_seen", "window_s", "tickers"])
    d["first_seen"] = pd.to_datetime(d["first_seen"], utc=True, format="ISO8601")
    return d


def leads(w, bz):
    """Benzinga created_at minus our first sight, seconds, per matched headline (first Benzinga copy). Items
    from a day's first read (window_s null: an old backlog, not a discovery) are left out."""
    w = w[w["window_s"].notna()].sort_values("first_seen").drop_duplicates("sha")
    b = bz.assign(sha=bz["headline"].map(LI.title_sha), created=pd.to_datetime(bz["created_at"], utc=True))
    b = b.sort_values("created").drop_duplicates("sha")[["sha", "created", "symbols"] + (["author"] if "author" in b else [])]
    m = w.merge(b, on="sha", how="inner")
    m["lead_s"] = (m["created"] - m["first_seen"]).dt.total_seconds()
    return m


def fetch_window(start, end, fetch=alpaca.news):
    """Benzinga articles created in [start, end): id, created_at, headline (hashed only, never written), symbols,
    author and source (WIRE0 Amendment 1 needs the author to tell wire copies from Benzinga's own write-ups)."""
    rows, token = [], None
    while True:
        page = fetch(start.strftime("%Y-%m-%dT%H:%M:%SZ"), end=end.strftime("%Y-%m-%dT%H:%M:%SZ"), page_token=token)
        for a in page.get("news") or []:
            rows.append({"id": a.get("id"), "created_at": a.get("created_at"), "headline": a.get("headline"),
                         "symbols": ",".join(a.get("symbols") or []), "author": a.get("author") or "",
                         "source": a.get("source") or ""})
        token = page.get("next_page_token")
        if not token:
            break
    return pd.DataFrame(rows, columns=["id", "created_at", "headline", "symbols", "author", "source"]).drop_duplicates("id")


def check(w, bz, m):
    """WIRE0 Amendment 1: is the matched lead real? (a) title-matched leads by Benzinga author; (b) for wire items with
    a ticker, the first same-symbol Benzinga article of any title from 10 minutes before first sight, and how often
    one lands within 2 / 10 minutes after; (c) leads by the hour (ET) we first saw the item."""
    out = {}
    if len(m):
        g = m.groupby(m["author"].fillna("").str.slice(0, 40))["lead_s"]
        top = g.size().sort_values(ascending=False).head(10).index
        out["matched_by_author"] = {a or "(none)": {"n": int(g.get_group(a).size), "median_lead_s": float(g.get_group(a).median())}
                                    for a in top}
        h = m["first_seen"].dt.tz_convert("America/New_York").dt.hour
        out["matched_by_hour_et"] = {str(k): {"n": len(v), "median_lead_s": float(v.median())}
                                     for k, v in m["lead_s"].groupby(h)}
    w = w[w["window_s"].notna() & (w["tickers"] != "")].drop_duplicates("sha")
    b = bz.assign(created=pd.to_datetime(bz["created_at"], utc=True))
    b = b.assign(sym=b["symbols"].str.split(",")).explode("sym")
    b = b[b["sym"].fillna("") != ""].sort_values("created")
    by_sym = {s: g["created"].dt.tz_convert(None).to_numpy() for s, g in b.groupby("sym")}
    leads = []
    for r in w.itertuples(index=False):
        fs = r.first_seen.tz_convert(None).to_datetime64()
        best = None
        for s in r.tickers.split(","):
            c = by_sym.get(s.split(":")[-1].strip())
            if c is None:
                continue
            i = np.searchsorted(c, fs - np.timedelta64(10, "m"))
            if i < len(c) and (best is None or c[i] < best):
                best = c[i]
        leads.append(np.nan if best is None else (best - fs) / np.timedelta64(1, "s"))
    x = np.asarray(leads, float)
    f = x[np.isfinite(x)]
    out["same_symbol_any_title"] = {
        "wire_items_with_ticker": len(x), "with_a_benzinga_article": len(f),
        "median_lead_s": float(np.median(f)) if len(f) else None,
        "share_within_2min_after": float(((f >= 0) & (f <= 120)).mean()) if len(f) else None,
        "share_within_10min_after": float(((f >= 0) & (f <= 600)).mean()) if len(f) else None,
        "share_benzinga_first": float((f < 0).mean()) if len(f) else None}
    return out


def summary(m):
    out = {}
    for s, g in [("all", m), *m.groupby("source")]:
        x = g["lead_s"].to_numpy(float)
        if not len(x):
            continue
        out[s] = {"matched": len(x), "median_lead_s": float(np.median(x)), "p25_s": float(np.percentile(x, 25)),
                  "p75_s": float(np.percentile(x, 75)), "share_earlier_30s": float((x >= 30).mean()),
                  "share_earlier_60s": float((x >= 60).mean()), "share_earlier_5min": float((x >= 300).mean()),
                  "with_ticker": int((g["symbols"].fillna("") != "").sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="state-listen")
    ap.add_argument("--out", default="research/results/WIRE0")
    ap.add_argument("--days", type=int, default=20)
    a = ap.parse_args()
    all_days = sorted(p.name for p in (Path(a.listen) / "listen" / "live").iterdir() if p.is_dir())
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    days = [d for d in all_days if d < today][-a.days:]
    w = wire_items(a.listen, days)
    parts = []
    for d in days:
        s = pd.Timestamp(d, tz="America/New_York").tz_convert("UTC")
        parts.append(fetch_window(s, s + pd.Timedelta(days=1)))
    bz = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["headline", "created_at", "symbols", "author", "source"])
    m = leads(w, bz)
    res = {"days": [days[0], days[-1], len(days)] if days else None, "wire_items": len(w),
           "benzinga_items": len(bz), "summary": summary(m), "check": check(w, bz, m)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "WIRE0.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
