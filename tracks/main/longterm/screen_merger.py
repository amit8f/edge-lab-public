"""MERGER1 (research/prereg/MERGER1.md): buy the target after an all-cash takeover is signed, hold to the payout.

Two steps: the first runs build the deal list and stop. Returns are computed only once research/results/MERGER1/hand_check.json
says the list passed its hand check.

Usage: python -m tracks.main.longterm.screen_merger [--cache cache/m4] [--out research/results/MERGER1]
"""
import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from core import sec, stats
from core.bars import fetch_daily_bars, to_frames
from core.env import alpaca_headers
from tracks.main.longterm import sec_data
from tracks.main.longterm.screen_slowmix import after_tax, describe, monthly
from tracks.news.hi3k_8k import text_lines
from tracks.news.l1_study import submissions_rows

FTS = "https://efts.sec.gov/LATEST/search-index"
QUERIES = ['"in cash, without interest" "merger"', '"per share in cash" "definitive agreement"']
FIRST, LAST_FILED, LAST = pd.Timestamp("2016-01-04"), pd.Timestamp("2025-08-31"), pd.Timestamp("2025-09-30")
SLOTS, COST, LAGS, SEED, GAP, MAX_DAYS = 10, 0.001, 3, 233, 15, 365
BAND, DAYS_TENDER, DAYS_MERGER = (0.02, 0.15), 45, 120
MIN_PX, MIN_DV, JUMP, NEAR = 5.0, 5e5, 1.05, (0.80, 1.05)

AMT = r"\$\s?(\d{1,4}(?:,\d{3})?(?:\.\d{1,4})?)"
SHARE = r"(?:per|for\s+each)\s+(?:\w+\s+){0,3}share(?:\s+of\s+(?:[\w.,]+\s+){0,5}?(?:common\s+)?stock)?"
CASH = [re.compile(AMT + r"\)?,?\s+(?:" + SHARE + r",?\s+)?(?:net\s+(?:to\s+[\w\s]{1,40})?,?\s*)?in\s+cash", re.I),
        re.compile(r"cash\s+(?:amount\s+)?(?:equal\s+to|of|in\s+(?:the|an)\s+amount\s+(?:of|equal\s+to))\s+" + AMT + r"\)?,?\s+" + SHARE, re.I)]
NOT_CASH = re.compile(r"\bExchange Ratio\b(?!\s+for\s+options)|stock consideration|contingent value right|\bCVRs?\b|cash election|stock election|"
                      r"\band\s+\(?[\w\s]{0,20}\)?\s*0?\.\d{2,}\s+(?:of\s+a\s+)?(?:share|newly)", re.I)
# The deal itself is a tender offer: the filing defines "the Offer" or an "Offer Price", or says the buyer will commence one. (Amendment 1:
# the words "tender offer" alone also stand in the no-shop clause of nearly every ordinary merger agreement.)
TENDER = re.compile(r"[“\"]\s*(?:Tender\s+)?Offer\s*[”\"]|\bOffer Price\b|\bwill\s+(?:promptly\s+)?commence\s+an?\s+(?:[\w-]+\s+){0,3}tender\s+offer\b")


# ---------- pure helpers (tested) ----------

def offer(text):
    """(cash price per share or None, all cash?, tender offer?) from a filing's text."""
    t = " ".join(text.split())
    got = Counter(float(m.replace(",", "")) for p in CASH for m in p.findall(t))
    got = Counter({k: v for k, v in got.items() if k >= 1})
    top = max(got, key=lambda k: (got[k], k)) if got else None
    return top, not NOT_CASH.search(t), bool(TENDER.search(t))


def target_ok(px, dv, day, price):
    """Is the filer the target? px, dv: raw closes and dollar volume by date; day: the filing date."""
    s = px[px.index <= day]
    if price is None or len(s) < 27 or (day - s.index[-1]).days > 4:
        return False, "no price or history"
    c = s.iloc[-1]
    if c < MIN_PX:
        return False, "under $5"
    if dv.reindex(s.index).iloc[-26:-6].median() < MIN_DV:
        return False, "thin"
    if not NEAR[0] * price <= c <= NEAR[1] * price:
        return False, "price far from the offer"
    if c < JUMP * s.iloc[-7]:
        return False, "no jump"
    return True, "ok"


def yearly_spread(price, close, tender):
    return (price / close - 1) * 365 / (DAYS_TENDER if tender else DAYS_MERGER)


def path(bars, day, ended):
    """One deal's holding: daily returns from the entry open to the exit, and how it ended.
    bars: all-adjusted o and c by date (one series); day: filing date; ended: dates of later 8-Ks with item 1.02."""
    b = bars[bars.index > day]
    if b.empty:
        return None
    gap = b.index.to_series().diff().dt.days > GAP
    b = b[~gap.cumsum().astype(bool)]
    r = b["c"].pct_change()
    r.iloc[0] = b["c"].iloc[0] / b["o"].iloc[0] - 1
    stop = [d for d in ended if d >= b.index[0]]
    cut = min([stop[0]] if stop else [], default=None)
    late = b.index[0] + pd.Timedelta(days=MAX_DAYS)
    how, after = ("broken", cut) if cut is not None and cut <= late else ("too long", late)
    out = b.index[b.index > after]
    if len(out):
        x = out[0]
        r = r[r.index <= x].copy()
        r.iloc[-1] = b.at[x, "o"] / b["c"][b.index < x].iloc[-1] - 1 if len(r) > 1 else 0.0
        return r, how
    return r, "open at the end" if b.index[-1] >= LAST - pd.Timedelta(days=4) else "paid"


def book(deals, days, rf, slots=SLOTS, cost=COST):
    """Daily value of $1. deals: list of dict(first, r, how, spread) in any order; a deal with no free slot is skipped."""
    by = {}
    for d in sorted(deals, key=lambda d: (d["r"].index[0], d["spread"])):
        by.setdefault(d["r"].index[0], []).append(d)
    cash, held, eq, taken = 1.0, [], [], []
    for t in days:
        total = cash + sum(h["v"] for h in held)
        for d in by.get(t, []):
            if len(held) < slots:
                v = min(total / slots, cash)
                if v <= 0:
                    continue
                cash -= v
                held.append({"d": d, "v": v * (1 - cost)})
                taken.append(d)
        cash *= 1 + rf.get(t, 0.0)
        for h in held:
            h["v"] *= 1 + h["d"]["r"].get(t, 0.0)
        for h in [h for h in held if t >= h["d"]["r"].index[-1]]:
            cash += h["v"] * (1 - (cost if h["d"]["how"] in ("broken", "too long") else 0.0))
            held.remove(h)
        eq.append(cash + sum(h["v"] for h in held))
    return pd.Series(eq, index=days), taken


def boot(x, draws=5000):
    x, rng = np.asarray(x, float), np.random.default_rng(SEED)
    return [float(q) for q in np.quantile(x[rng.integers(0, len(x), (draws, len(x)))].mean(1), [0.025, 0.975])]


def judge(eq, rf, ff5, umd):
    m = monthly(eq).iloc[1:]
    f = np.expm1(np.log1p(rf).groupby(rf.index.to_period("M")).sum()).reindex(m.index)
    x = m - f
    t = stats.ols_hac(x.to_numpy(), np.zeros((len(x), 0)), LAGS)
    a = stats.factor_alpha(x.to_numpy(), m.index, ff5, umd, LAGS)
    yearly = float((1 + m).prod() ** (12 / len(m)) - (1 + f).prod() ** (12 / len(f)))
    worst = float(((1 + monthly(eq)).groupby(monthly(eq).index.year).prod() - 1).min())
    ci = boot(x)
    c = {"1_t3": t["alpha"] > 0 and t["t"] >= 3 and ci[0] > 0, "2_three_points": yearly >= 0.03,
         "3_factor_alpha": a["alpha"] > 0 and a["t"] >= 2, "4_worst_year": worst > -0.10}
    near = t["alpha"] > 0 and t["t"] >= 1.5 and a["t"] >= 1.5
    return {"months": len(x), "excess_a_month": t["alpha"], "t": t["t"], "ci95": ci, "points_a_year_over_tbills": yearly, "worst_year": worst,
            "alpha": a, "conditions": c, "verdict": "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"}


# ---------- the deal list ----------

def search(q, a, b):
    """All full-text hits of 8-Ks filed a..b, a month at most: one row a document."""
    out, start = [], 0
    while True:
        r = sec.get(f"{FTS}?q={quote(q)}&forms=8-K&dateRange=custom&startdt={a.date()}&enddt={b.date()}&from={start}")
        h = r.json()["hits"]
        out += [{"adsh": x["_source"]["adsh"], "file": x["_id"].split(":", 1)[1], "cik": int(c), "filed": x["_source"]["file_date"],
                 "name": x["_source"]["display_names"][i], "items": ",".join(x["_source"].get("items") or [])}
                for x in h["hits"] for i, c in enumerate(x["_source"]["ciks"])]
        start += len(h["hits"])
        if not h["hits"] or start >= h["total"]["value"] or start >= 9900:
            return out


def document(row):
    try:
        f = sec.get(f"https://www.sec.gov/Archives/edgar/data/{row.cik}/{row.adsh.replace('-', '')}/{row.file}", tries=5)
    except RuntimeError as e:                       # one file EDGAR can't serve doesn't stop the list; the month says so
        print(f"[merger] unreadable: {e}")
        return ""
    return " ".join(text_lines(f.content.decode("utf-8", "replace"))) if f is not None else ""


def stage_filings(d):
    """One parquet a month: each 8-K with item 1.01, its offer price and flags from the matched documents."""
    for m in pd.period_range(FIRST, LAST_FILED, freq="M"):
        f = d / f"f_{m}.parquet"
        if f.exists():
            continue
        a, b = max(m.start_time.normalize(), FIRST), min(m.end_time.normalize(), LAST_FILED)
        hits = pd.DataFrame([r for q in QUERIES for r in search(q, a, b)], columns=["adsh", "file", "cik", "filed", "name", "items"])
        hits = hits[hits["items"].str.split(",").map(lambda x: "1.01" in x)].drop_duplicates(["adsh", "file", "cik"])
        docs = hits.drop_duplicates(["adsh", "file"])
        with ThreadPoolExecutor(6) as ex:
            text = dict(zip(zip(docs["adsh"], docs["file"]), ex.map(document, docs.itertuples())))
        lost = sum(not v for v in text.values())
        if lost > max(2, 0.05 * len(text)):
            raise RuntimeError(f"{m}: {lost} of {len(text)} documents unreadable")
        rows = []
        for (acc, cik), g in hits.groupby(["adsh", "cik"]):
            t = " ".join(text[(acc, x)] for x in g["file"])
            price, cash, tender = offer(t)
            rows.append({"adsh": acc, "cik": cik, "filed": g["filed"].iloc[0], "name": g["name"].iloc[0], "price": price, "all_cash": cash,
                         "tender": tender, "files": ",".join(g["file"])})
        out = pd.DataFrame(rows, columns=["adsh", "cik", "filed", "name", "price", "all_cash", "tender", "files"])
        out.to_parquet(f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
        print(f"[merger] {m}: {len(hits)} documents, {len(out)} filings, {out['price'].notna().sum()} with a price, {lost} unreadable")
    return pd.concat([pd.read_parquet(x) for x in sorted(d.glob("f_*.parquet"))], ignore_index=True)


def tickers(f, tmap):
    """The filer's symbol: the latest one named in its insiders' filings on or before the filing date, at most two years old."""
    t = tmap.rename(columns={"filed": "seen"}).sort_values("seen")
    t["seen"] = t["seen"].astype("datetime64[ns]")
    k = f.assign(filed=pd.to_datetime(f["filed"]).astype("datetime64[ns]")).sort_values("filed")
    return pd.merge_asof(k, t, left_on="filed", right_on="seen", by="cik", tolerance=pd.Timedelta(days=730))


def prices(syms, d):
    """{symbol: (raw frame, all-adjusted frame)} of daily bars 2015-11 to 2025-09, cached."""
    out, h = {}, alpaca_headers()
    for b in range(0, len(syms), 200):
        part = syms[b:b + 200]
        for adj in ("raw", "all"):
            f = d / f"px_{adj}_{b // 200:02d}.parquet"
            if not f.exists() or set(pd.read_parquet(f, columns=["asked"])["asked"].iloc[0].split(",")) != set(part):
                fr = to_frames(fetch_daily_bars(part, "2015-11-01", "2025-09-30T23:59:00Z", adj, h))
                x = pd.concat([v[["o", "c", "v"]].assign(symbol=s) for s, v in fr.items()]).rename_axis("date").reset_index()
                x.assign(asked=",".join(part)).to_parquet(f.with_suffix(".tmp"))
                f.with_suffix(".tmp").replace(f)
            for s, g in pd.read_parquet(f).groupby("symbol"):
                out.setdefault(s, {})[adj] = g.set_index("date")[["o", "c", "v"]]
    return {s: v for s, v in out.items() if len(v) == 2}


def texts(x):
    return [" ".join(document(pd.Series({"cik": x.cik, "adsh": x.adsh, "file": g}, name=0)).split()) for g in x.files.split(",")]


def tender_flags(deals, d):
    """Amendment 1: read each listed deal's documents again for the corrected tender flag, cached by filing."""
    f = d / "tender_a1.json"
    got = json.loads(f.read_text()) if f.exists() else {}
    todo = [x for x in deals.itertuples() if x.adsh not in got]
    with ThreadPoolExecutor(6) as ex:
        for x, t in zip(todo, ex.map(texts, todo)):
            if not any(t):
                raise RuntimeError(f"{x.adsh}: no readable document")
            got[x.adsh] = any(bool(TENDER.search(y)) for y in t)
    f.write_text(json.dumps(got))
    return [got[a] for a in deals["adsh"]]


def deal_list(cache):
    d = Path(cache) / "merger1"
    d.mkdir(parents=True, exist_ok=True)
    f = stage_filings(d)
    fun = {"filings": len(f), "with_price": int(f["price"].notna().sum()), "all_cash": int((f["price"].notna() & f["all_cash"]).sum())}
    f = f[f["price"].notna() & f["all_cash"]]
    f = tickers(f, sec_data.dera_ticker_map(2014, pd.Period("2025Q3"), d / "dera"))
    fun["with_ticker"] = int(f["symbol"].notna().sum())
    f = f[f["symbol"].notna()].sort_values(["filed", "adsh"])
    px = prices(sorted(f["symbol"].unique()), d)
    why, keep, last = Counter(), [], {}
    for x in f.itertuples():
        if x.symbol not in px:
            why["no bars"] += 1
            continue
        raw = px[x.symbol]["raw"]
        ok, reason = target_ok(raw["c"], raw["c"] * raw["v"], x.filed, x.price)
        if ok and x.cik in last and (x.filed - last[x.cik]).days <= 365:
            ok, reason = False, "same company within a year"
        why[reason] += 1
        if ok:
            last[x.cik] = x.filed
            keep.append({"filed": x.filed, "symbol": x.symbol, "cik": x.cik, "name": x.name, "adsh": x.adsh, "files": x.files, "price": x.price,
                         "tender": x.tender, "close": float(raw["c"][raw.index <= x.filed].iloc[-1])})
    out = pd.DataFrame(keep)
    out["tender"] = tender_flags(out, d)
    return out, {**fun, "screens": dict(why)}, px


# ---------- the test ----------

def terminated(ciks, d):
    """{cik: filing dates of 8-Ks with item 1.02}, cached."""
    f = d / "terminated.json"
    got = json.loads(f.read_text()) if f.exists() else {}
    todo = [c for c in ciks if str(c) not in got]
    for c in todo:
        rows = submissions_rows(c, first=FIRST, last=LAST)
        got[str(c)] = sorted({r["filed"] for r in rows if r["form"] == "8-K" and "1.02" in r["items"]})
    f.write_text(json.dumps(got))
    return {int(c): [pd.Timestamp(x) for x in v] for c, v in got.items()}


def test(deals, px, cache):
    (ff5, s1), (umd, s2) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
    fd, s3 = stats.fetch_french(stats.FF5 + "_daily")
    rf = fd["RF"]
    rf.index = pd.DatetimeIndex(rf.index)
    spy = to_frames(fetch_daily_bars(["SPY"], "2015-12-01", "2025-09-30T23:59:00Z", "all", alpaca_headers()))["SPY"]["c"]
    days = spy.index[(spy.index >= FIRST) & (spy.index <= LAST)]
    rf = rf.reindex(days).fillna(0.0)
    ended = terminated(sorted(set(deals["cik"])), Path(cache) / "merger1")
    out = []
    for x in deals.itertuples():
        p = path(px[x.symbol]["all"], x.filed, [t for t in ended.get(x.cik, []) if t > x.filed])
        if p is None:
            continue
        s = yearly_spread(x.price, x.close, x.tender)
        year_rf = float(rf[rf.index <= x.filed].iloc[-21:].mean() * 252)
        out.append({"symbol": x.symbol, "filed": x.filed, "tender": x.tender, "spread": s, "in_band": BAND[0] <= s - year_rf <= BAND[1], "r": p[0], "how": p[1]})
    band = [d for d in out if d["in_band"]]
    eq, taken = book(band, days, rf)
    hold = spy.pct_change().reindex(days).fillna(0.0).add(1).cumprod()
    total = lambda d: float((1 + d["r"]).prod() - 1)
    groups = lambda ds: {h: {"n": len(g), "mean": float(np.mean([total(d) for d in g])), "days": float(np.mean([(d["r"].index[-1] - d["r"].index[0]).days for d in g]))}
                         for h in ("paid", "broken", "too long", "open at the end") if (g := [d for d in ds if d["how"] == h])}
    alt = lambda ds, **k: {**describe(book(ds, days, rf, **k)[0], rf), "t": judge(book(ds, days, rf, **k)[0], rf, ff5, umd)["t"]}
    year = lambda e: {int(y): float(v) for y, v in ((1 + monthly(e)).groupby(monthly(e).index.year).prod() - 1).items()}
    trades = pd.DataFrame([{"symbol": d["symbol"], "filed": d["filed"].date(), "tender": d["tender"], "spread": d["spread"], "in_band": d["in_band"],
                            "entry": d["r"].index[0].date(), "exit": d["r"].index[-1].date(), "how": d["how"], "ret": total(d),
                            "taken": any(d is x for x in taken)} for d in out])
    return {"sha256": {"ff5": s1, "umd": s2, "ff5_daily": s3}, "deals": len(out), "in_band": len(band), "taken": len(taken), "primary": judge(eq, rf, ff5, umd),
            "reported": {"book": describe(eq, rf), "hold_spy": describe(hold, rf), "after_tax_growth": {"book": after_tax(eq, True), "hold_spy": after_tax(hold, False)},
                         "by_year": {"book": year(eq), "hold_spy": year(hold)}, "endings_in_band": groups(band), "endings_all": groups(out),
                         "slots_5": alt(band, slots=5), "slots_20": alt(band, slots=20), "every_deal": alt(out), "tender_only": alt([d for d in band if d["tender"]]),
                         "merger_only": alt([d for d in band if not d["tender"]]), "costs_doubled": alt(band, cost=2 * COST)}}, trades


def run(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    deals, funnel, px = deal_list(cache)
    deals.drop(columns="files").to_csv(out / "MERGER1_deals.csv", index=False)
    checked = out / "hand_check.json"
    res = {"idea": "MERGER1", "count": "233 (248 with phase 1)", "funnel": funnel, "listed": len(deals), "by_year": {int(k): int(v) for k, v in deals.groupby(deals["filed"].dt.year).size().items()}}
    if checked.exists() and json.loads(checked.read_text()).get("passed"):
        got, trades = test(deals, px, cache)
        res |= got
        trades.to_csv(out / "MERGER1_trades.csv", index=False)
    else:
        first = np.random.default_rng(SEED).choice(len(deals), min(40, len(deals)), replace=False)
        rest = np.setdiff1d(np.arange(len(deals)), first)      # Amendment 1: 40 deals the first check didn't see
        pick = sorted(np.random.default_rng(SEED + 1).choice(rest, min(40, len(rest)), replace=False))
        rows = []
        for x in deals.iloc[pick].itertuples():
            t = " ".join(texts(x))
            at = [m.start() for p in CASH for m in p.finditer(t)][:3]
            rows.append({"symbol": x.symbol, "name": x.name, "filed": str(x.filed.date()), "adsh": x.adsh, "price": x.price, "close": x.close, "tender": x.tender,
                         "text": [t[max(0, i - 250):i + 150] for i in at],
                         "tender_text": [t[max(0, m.start() - 150):m.end() + 80] for m in list(TENDER.finditer(t))[:2]]})
        (out / "MERGER1_sample.json").write_text(json.dumps(rows, indent=1))
        res["stopped"] = "deal list built; waiting for its hand check before any return"
    (out / "MERGER1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/m4")
    ap.add_argument("--out", default="research/results/MERGER1")
    ap.add_argument("--budget-min")                 # the study job passes it; months are cached one by one
    a = ap.parse_args()
    run(Path(a.cache), Path(a.out))


if __name__ == "__main__":
    main()
