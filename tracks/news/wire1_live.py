"""WIRE1 (research/prereg/WIRE1.md): NX3's live model on press-release wire titles, the moment they're read.
Ledger only: no orders.

From 4am ET to 2 minutes before the close, every POLL_S seconds: read the wires (core.listener.WIRES), keep new
releases whose title or summary names exactly one ticker, and turn each into a headline row the way NX3 turns a
Benzinga article into one (nx1_study.headline_rows: hashes, LM counts, FinBERT, flags; no text is kept), timed at
first sight. Events, inputs, the model, the firing cut, the 3 + 3 slots and the decision at t + 1 minute are NX3's
own code (nx3_live), so a release seen before the open is decided at 9:31. A release whose wire time is before the
previous close is dropped (a feed's backlog, not news).

After the close: WIRE1-NX3 (NX3's 3 + 3 picks) and WIRE1-HI (NX3-HI's rule over the same decided events), each with
its same-day random control, logged as kind wire1_day; after the next close both are settled like NX3 (kind
wire1_settle). State lives on the orphan branch state-wire1.

Usage: python -m tracks.news.wire1_live --state state [--minutes 20]   (exit 3 = nothing more today)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from core import alpaca
from core import listener as LI
from core.ledger import Ledger
from tracks.news import nx1_study as N
from tracks.news import nx3_live as L
from tracks.news import nx3_study as S
from tracks.news import nx3hi_live as HI

ET = S.ET
POLL_S = 20
TOPIC_EVERY = 3                        # topic feeds every 3rd read (one minute)
START = pd.Timedelta(hours=4)          # 4am ET, when the wires are read from
SEED_ADD, HI_SEED_ADD = 400, 500
SLIM = ["symbol", "t", "side", "e", "prev_c", "dv20"]
# settled and kept, but left out of the forward test: the job started at 3:31pm ET (GitHub's crons fired hours late),
# so only releases seen in the last half hour were decided (research/prereg/WIRE1.md, Amendment 2)
BUG_DAYS = {"2026-11-30"}


# ---------- pure helpers (tested) ----------

def wire_news(items, seen, now, prev_close_t):
    """items: [(source, {title, link, published, summary})] from the feeds. New single-ticker releases ->
    a frame shaped like Alpaca's news (id, headline, symbols, created_at = first sight in UTC), and the keys seen.
    A release with a wire time before the previous close is dropped."""
    rows, keys = [], []
    now_utc = pd.Timestamp(now, tz=ET).tz_convert("UTC")
    for source, x in items:
        key = f"{source}|{x['link']}"
        if key in seen:
            continue
        keys.append(key)
        tk = LI.tickers(x["title"], x["summary"])
        if len(tk) != 1:
            continue
        pub = pd.Timestamp(x["published"]) if x.get("published") else None
        if pub is not None and pub.tz_convert(ET).tz_localize(None) <= prev_close_t:
            continue
        rows.append({"id": int(hashlib.sha1(key.encode()).hexdigest()[:12], 16), "headline": x["title"],
                     "symbols": tk[0], "created_at": now_utc.isoformat(), "source": source})
    return pd.DataFrame(rows, columns=["id", "headline", "symbols", "created_at", "source"]), keys


def books(decisions, cut, seed):
    """WIRE1-NX3 (the sides NX3's own take() gave) and WIRE1-HI (NX3-HI's rule), each with its control."""
    dec = [x for x in decisions if x["status"] == "decided"]
    picks = [x for x in dec if x.get("side")]
    hi, hctrl = HI.book(dec, cut, seed + HI_SEED_ADD)
    return {"NX3": {"picks": picks, "control": L.control(dec, picks, seed + SEED_ADD)},
            "HI": {"picks": hi, "control": hctrl}}


# ---------- the day ----------

def read_wires(get=LI.http_get, topics=False):
    """The wires (every read) and their topic feeds (topics=True, once a minute)."""
    out = []
    for source, url in LI.WIRES + (LI.TOPIC_FEEDS if topics else []):
        try:
            out += [(source, x) for x in LI.parse_feed(get(url))]
        except Exception as e:  # noqa: BLE001 - one dead wire never stops the others
            print(f"[wire1] {source} failed: {type(e).__name__}")
    return out


def poll(day, ses, now, finbert, last, get=LI.http_get, n=0):
    """New wire releases -> the day's headline rows -> its events (nx3_study.session_events)."""
    news, keys = wire_news(read_wires(get, topics=n % TOPIC_EVERY == 0), set(day.ctx.get("wire_keys", [])), now, ses["prev_close_t"])
    day.ctx["wire_keys"] = sorted(set(day.ctx.get("wire_keys", [])) | set(keys))
    if len(news):
        rows = N.headline_rows(news, finbert)
        if len(rows):
            rows = N.dedup(rows, last)
            day.rows = rows if day.rows is None else pd.concat([day.rows, rows], ignore_index=True)
    if day.rows is None or day.rows.empty:
        return pd.DataFrame(columns=["symbol", "d", "t", *N.NEWS_INPUTS, "key"])
    ev = S.session_events(day.rows[day.rows["t"] <= now], pd.DataFrame([ses]))
    ev = ev.assign(key=ev["symbol"] + "|" + ev["d"].dt.strftime("%Y-%m-%d"))
    seen = day.ctx.setdefault("seen", {})
    for k in ev["key"]:
        seen.setdefault(k, now.isoformat())
    return ev


def close_day(root, day, d):
    led = Ledger(root)
    day_s = f"{d:%Y-%m-%d}"
    if led.has("wire1_day", day_s):
        return None
    b = books(day.decisions, day.ctx["cut"], L.day_seed(d))
    dec = [x for x in day.decisions if x["status"] == "decided"]
    rec = {"day": day_s, "fire_cut": day.ctx["cut"], "events": day.decisions,
           "counts": {"events": len(day.decisions), "decided": len(dec), "fired": sum(bool(x.get("fired")) for x in dec),
                      "releases": len(day.ctx.get("wire_keys", []))},
           "arms": {a: {k: [{c: p.get(c) for c in SLIM} for p in v[k]] for k in ("picks", "control")}
                    for a, v in b.items()}}
    return led.write_json("wire1_day", day_s, f"wire1/days/{day_s}.json", json.loads(json.dumps(rec, default=L._js)))


def settle(root, api, cal, today):
    """Settles every wire1_day whose exit session has closed (kind wire1_settle), both arms."""
    led = Ledger(root)
    caldates = pd.DatetimeIndex(cal["date"])
    out = []
    for e in [x for x in led.entries() if x["kind"] == "wire1_day"]:
        if led.has("wire1_settle", e["date"]):
            continue
        d = pd.Timestamp(e["date"])
        k = caldates.searchsorted(d)
        if k + 1 >= len(caldates) or caldates[k + 1] > today:
            continue
        rec = json.loads((Path(root) / e["file"]).read_text())
        res = {"day": e["date"], "arms": {}}
        if e["date"] in BUG_DAYS:
            res["excluded"] = "job started late, left out of the forward test (research/prereg/WIRE1.md, Amendment 2)"
        for a, v in rec["arms"].items():
            rows = [dict(p, role=role) for role in ("picks", "control") for p in v[role]]
            r = {"trades": [], "pick_minus_control": None, "book_pnl": 0.0}
            if rows:
                ev = pd.DataFrame(rows).assign(d=d, next=caldates[k + 1])
                ev["t"] = pd.to_datetime(ev["t"])
                t = api.settle_trades(ev, cal)
                if len(t):
                    t["net"] = N.net(t)
                    p, c = t[t["role"] == "picks"], t[t["role"] == "control"]
                    if len(p) and len(c):
                        r["pick_minus_control"] = float(p["net"].mean() - c["net"].mean())
                    r["book_pnl"] = float((p["net"] * N.NOTIONAL).sum())
                    cols = ["symbol", "role", "side", "t", "entry", "exit_ac", "ret", "net"]
                    r["trades"] = t[[x for x in cols if x in t]].to_dict("records")
            res["arms"][a] = r
        out.append(led.write_json("wire1_settle", e["date"], f"wire1/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    return out


def run(state, minutes, api=None, clock=None, sleep=time.sleep, get=LI.http_get):
    """Reads the wires from 4am, decides like NX3 until the last decision, then closes and settles. 3 = done today."""
    root = Path(state) / "wire1"
    root.mkdir(parents=True, exist_ok=True)
    if not L.MODEL.exists():
        print("[wire1] NX3 model v1 missing; nothing to do")
        return 3
    api = api or L.Api()
    clock = clock or (lambda: alpaca.utcnow().tz_convert(ET).tz_localize(None))
    stop = time.monotonic() + minutes * 60
    now = clock()
    cal = api.calendar((now - pd.Timedelta(days=L.LOOKBACK_DAYS + 10)).date(), (now + pd.Timedelta(days=10)).date())
    cal["date"] = pd.to_datetime(cal["date"])
    d = now.normalize()
    ses = L.session_row(cal, d)
    if ses is None:
        settle(root, api, cal, d - pd.Timedelta(days=1))
        return 3
    if now >= ses["close_t"] + L.SETTLE_AFTER:
        day = L.Day(root, d)
        if day.ctx:
            close_day(root, day, d)
        settle(root, api, cal, d)
        return 3
    while time.monotonic() < stop and clock() < d + START:
        sleep(POLL_S)
    if clock() < d + START:
        return 0
    day = L.Day(root, d)
    day.ctx.setdefault("cut", float(json.loads(L.META.read_text())["fire_cut"]))
    a = api.assets()
    listed = set(a["symbol"])
    short_ok = set(a.loc[a["shortable"].fillna(False).astype(bool) & a["easy_to_borrow"].fillna(False).astype(bool),
                         "symbol"])
    nd = L.news_days(root, api, d, cal)
    fb = root / "finbert_meta.json"
    if not fb.exists():
        fb.write_text(json.dumps(json.loads(L.NX1_META.read_text())["finbert"]))
    finbert, effect, last = api.finbert(fb), api.effect(), L.recent_heads(root)
    ctx, market, n = {}, None, 0
    while time.monotonic() < stop:
        now = clock()
        if now >= ses["close_t"] - S.LAST_T + S.MAX_WAIT:
            break
        start = time.monotonic()
        ev = poll(day, ses, now, finbert, last, get, n)
        n += 1
        ready, missed = L.due(ev, day.decided(), now)
        for r in missed.to_dict("records"):
            day.log({"key": r["key"], "symbol": r["symbol"], "d": r["d"], "t": r["t"], "status": "missed",
                     "decided_at": now})
        new = sorted(set(ev["symbol"]) - set(ctx) - set(day.ctx.get("no_ctx", [])))
        ask = [s for s in new if s in listed]
        if ask or (market is None and len(ready)):
            c, market = L.stock_context(api, ask, ses["prev"], cal)
            ctx |= c
        day.ctx["no_ctx"] = sorted(set(day.ctx.get("no_ctx", [])) | (set(new) - set(ctx)))
        if len(ready):
            L.decide(day, api, ses, ready, ctx, market, nd, short_ok, effect, now)
        day.save()
        sleep(max(0.0, POLL_S - (time.monotonic() - start)))
    day.save()
    while time.monotonic() < stop and clock() < ses["close_t"] + L.SETTLE_AFTER:
        sleep(POLL_S)
    if clock() >= ses["close_t"] + L.SETTLE_AFTER:
        close_day(root, day, d)
        settle(root, api, cal, d)
        return 3
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    ap.add_argument("--minutes", type=float, default=20)
    a = ap.parse_args(argv)
    return run(a.state, a.minutes)


if __name__ == "__main__":
    sys.exit(main())
