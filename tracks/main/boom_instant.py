"""BOOM-ALL-I (research/prereg/BOOMALLI.md): BOOM-ALL's frozen rule, entered the moment a stock is chosen.

Runs from the INSTANT pre-market job (state-instant). One pass = what BOOM-ALL does at 9:28, with the news and the
pre-market bars available now. Passes repeat every ~10 minutes from 04:00 ET; a stock is committed the first time a
pass chooses it while its side has a free slot (3 shorts, 3 longs) and is never swapped out. The working file
boomi/live/<day>.json (also the dashboard's feed) holds the commitments.
Next morning's first pass (history, so quotes are complete) finalises each finished day: the first tight SIP quote at or
after the commit time, up to the open, is the fill (ledger kind boomi_day), and once the day's bars are in, each trade
exits at the first minute touching entry +-8%, else the close (kind boomi_settle). Ledger only: no orders.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca
from core.ledger import Ledger
from tracks.main import boom1_study as B
from tracks.main import boom2_study as B2
from tracks.main import boom_all as BA
from tracks.main import boom_short as BS
from tracks.news import nx3_study as X
from tracks.news import nx3early_study as E

EARLIEST = pd.Timedelta(hours=4)
DELAY = pd.Timedelta(minutes=16)
PER_TRADE, BOOK = 500.0, 5000.0
FIRST_DAY = "2026-12-10"


# ---------- pure helpers (tested) ----------

def commit(book, sh, lg, k_short, k_long, now, info):
    """Adds the pass's chosen stocks to the day's book while their side has a free slot; nothing is swapped out.
    book: {"shorts": [...], "longs": [...]}; info: {symbol: {d6, boom1, px_commit}}. Returns the new commitments."""
    have = {t["symbol"] for key in ("shorts", "longs") for t in book[key]}
    new = []
    for key, names, k, side in (("shorts", sh, k_short, -1), ("longs", lg, k_long, 1)):
        for s in names:
            if s in have or len(book[key]) >= k:
                continue
            t = {"symbol": s, "side": side, "committed_at": str(now), **info.get(s, {})}
            book[key].append(t)
            have.add(s)
            new.append(t)
    return new


def trade_net(bars, side, entry, entry_t, close_t):
    """One trade from its fill: exit at the first minute from the next whole minute after the fill whose high or low
    touches entry +-8%, else the last close before `close_t`. -> {status, lab, exit, net}."""
    b = bars[(bars["t"] >= pd.Timestamp(entry_t).ceil("min")) & (bars["t"] < close_t)] if bars is not None else None
    if b is None or b.empty:
        return {"status": "no bars"}
    lab, px = B2.first_touch(b["h"].to_numpy(float), b["l"].to_numpy(float), b["c"].to_numpy(float), entry, B2.BAR)
    if lab == 2:
        return {"status": "ambiguous"}
    net = float(B2.net(np.array([float(side)]), [entry], [px], [entry])[0])
    return {"status": "settled", "lab": int(lab), "exit": float(px), "net": net}


# ---------- the day ----------

def _live_file(root, day_s):
    return Path(root) / "live" / f"{day_s}.json"


def _read(f):
    return json.loads(f.read_text()) if f.exists() else None


def _write(f, rec):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.replace(f)


def score_pass(root, api, ses, now, models, choice, cache):
    """One look: BOOM-ALL's rule on the inputs available at `now`; commits what it newly chooses."""
    man, m1, m2, syms = models
    d, prev = ses["date"], ses["prev"]
    day_s = f"{d:%Y-%m-%d}"
    if "u" not in cache:
        daily = api.daily(sorted(set(syms) | {"SPY"}), prev - pd.Timedelta(days=BS.HIST_DAYS), prev)
        u = BS.universe_rows(daily[daily["symbol"] != "SPY"], daily[daily["symbol"] == "SPY"], prev)
        cache |= {"u": u, "prevc": daily[daily["date"] == prev].set_index("symbol")["c"]}
    u, prevc = cache["u"], cache["prevc"]
    fb = Path(root) / "finbert_meta.json"
    if not fb.exists():
        fb.write_text(json.dumps(json.loads(BS.NX1_META.read_text())["finbert"]))
    finbert = BS.cached_scorer(api.finbert(fb))
    with tempfile.TemporaryDirectory() as scratch:           # a fresh headline memory each pass (Amendment, see prereg)
        ev, n_heads = BS.pre_open_events(api, scratch, ses, now, finbert, None)
    u = BS.with_news(u, BS.news_inputs(ev))
    rec = _read(_live_file(root, day_s)) or {"day": day_s, "shorts": [], "longs": [], "passes": 0}
    rec |= {"as_of": str(now), "preview": True, "passes": rec["passes"] + 1, "universe": int(len(u)), "headlines": n_heads}
    if len(u):
        u = u.assign(score=m1.predict_proba(u[B.INPUTS].to_numpy(np.float32))[:, 1])
    p = BA.pick_line(u, choice["line"]) if len(u) else pd.DataFrame()
    if len(p):
        end = now - DELAY
        bars = api.minutes(sorted(p["symbol"]), d + EARLIEST, end) if end > d + EARLIEST else {}
        pm = pd.DataFrame([BS.premarket(bars.get(s), float(prevc.get(s, np.nan)), float(dv), d)
                           for s, dv in zip(p["symbol"], p["dv20"])])
        p = pd.concat([p.reset_index(drop=True), pm], axis=1)
        p["d6"] = BS.d6_score(m2, p)
        a = api.assets()
        ok = set(a.loc[a["shortable"].fillna(False).astype(bool) & a["easy_to_borrow"].fillna(False).astype(bool), "symbol"])
        sh, lg, _, _, _ = BA.choose(p, choice["k_short"], choice["k_long"], ok, 0)
        info = {r.symbol: {"d6": float(r.d6), "boom1": float(r.score),
                           "px_commit": float(bars[r.symbol]["c"].iloc[-1]) if r.symbol in bars and len(bars[r.symbol]) else None,
                           "prev_c": float(prevc.get(r.symbol, np.nan)), "dv20": float(r.dv20)} for r in p.itertuples()}
        new = commit(rec, sh, lg, choice["k_short"], choice["k_long"], now, info)
        print(f"[boom-instant] {now:%H:%M} {len(p)} picks, newly committed {[t['symbol'] for t in new]}")
    _write(_live_file(root, day_s), rec)
    return rec


def finalize_and_settle(root, api, cal, now):
    """Finished days: fill from the first tight quote, then settle from 1-minute bars. Ledger kinds boomi_day/_settle."""
    led = Ledger(Path(root) / "ledger")
    ses = X.sessions(cal).set_index("date")
    for f in sorted((Path(root) / "live").glob("*.json")):
        day = pd.Timestamp(f.stem)
        if day not in ses.index or now < ses.loc[day, "close_t"] + pd.Timedelta(minutes=20):
            continue
        o_t, c_t = ses.loc[day, "open_t"], ses.loc[day, "close_t"]
        rec = _read(f)
        if not led.has("boomi_day", f.stem):
            out = {"day": f.stem, "book": BOOK, "per_trade": PER_TRADE, "trades": []}
            for t in rec["shorts"] + rec["longs"]:
                q = E.quotes_until(t["symbol"], pd.Timestamp(t["committed_at"]), o_t, t["side"], api.h)
                out["trades"].append(t | {"entry_t": str(pd.Timestamp(q[0]).tz_convert(X.ET).tz_localize(None)) if q else None,
                                          "fill": float(q[1]) if q else None, "hs_in": float(q[2]) if q else None})
            led.write_json("boomi_day", f.stem, f"days/{f.stem}.json", json.loads(json.dumps(out, default=str)))
            print(f"[boom-instant] {f.stem}: {sum(1 for t in out['trades'] if t['fill'])} fills of {len(out['trades'])}")
        if led.has("boomi_settle", f.stem):
            continue
        day_rec = json.loads((Path(root) / "ledger" / led.entry("boomi_day", f.stem)["file"]).read_text())
        names = sorted({t["symbol"] for t in day_rec["trades"] if t["fill"]})
        bars = api.minutes(names, day + EARLIEST, c_t) if names else {}
        res = []
        for t in day_rec["trades"]:
            if not t["fill"]:
                continue
            res.append(t | trade_net(bars.get(t["symbol"]), t["side"], t["fill"], pd.Timestamp(t["entry_t"]), c_t))
        done = [r["net"] for r in res if r["status"] == "settled"]
        led.write_json("boomi_settle", f.stem, f"settle/{f.stem}.json", json.loads(json.dumps(
            {"day": f.stem, "trades": res, "mean": float(np.mean(done)) if done else None,
             "usd": float(PER_TRADE * np.sum(done)) if done else 0.0}, default=float)))
        print(f"[boom-instant] settled {f.stem}: {len(done)} trades")


def run(state, api=None, clock=None):
    """One pass. 3 = nothing more to score today."""
    root = Path(state) / "boomi"
    root.mkdir(parents=True, exist_ok=True)
    api = api or BS.Api()
    clock = clock or (lambda: alpaca.utcnow().tz_convert(X.ET).tz_localize(None))
    now = clock()
    cal = api.calendar((now - pd.Timedelta(days=30)).date(), (now + pd.Timedelta(days=10)).date())
    cal["date"] = pd.to_datetime(cal["date"])
    try:
        finalize_and_settle(root, api, cal, now)
    except Exception as e:                                   # noqa: BLE001 - tomorrow's pass retries
        print(f"[boom-instant] finalise/settle failed: {type(e).__name__}: {e}")
    sess = X.sessions(cal)
    today = sess[sess["date"] == now.normalize()]
    choice = BA.load_choice()
    if today.empty or choice is None:
        return 3
    ses = today.iloc[0]
    if f"{ses['date']:%Y-%m-%d}" < FIRST_DAY or now >= ses["open_t"]:
        return 3
    if now < ses["date"] + EARLIEST:
        return 0
    score_pass(root, api, ses, now, BS.load_frozen(), choice, {})
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    a = ap.parse_args(argv)
    return run(a.state)


if __name__ == "__main__":
    sys.exit(main())
