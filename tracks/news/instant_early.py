"""INSTANT's pre-market view (research/prereg/INSTANT.md, Amendment 3): from 04:00 ET until the open, the nine
models' picks as they happen, for the dashboard only. Own state branch (state-instant), so NX3's job is untouched.

Every few minutes: read the news since the previous close (nx3_live.poll, FinBERT scored), build each pre-open
event's inputs at tau = max(first headline, 04:00) + 1 minute exactly as instant_live does (stock inputs at the
previous close, novelty, the last SIP trade before tau from 16-minute-delayed bars) and write each model's picks so
far to <state>/instant/live/<day>.json. The ledger record is still instant_live.close after the close inside NX3's
job; this file is a preview and may differ from it in a pick when the two jobs see different headlines.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from core import alpaca
from tracks.news import instant_live as IL
from tracks.news import nx1_study as N
from tracks.news import nx3_live as NX
from tracks.news import nx3_study as S
from tracks.news import nx3early_study as E

POLL_S = 120
NIGHT = pd.Timedelta(hours=3)             # the Night Session opens 21:00 ET, 3 hours before midnight
DELAY = pd.Timedelta(minutes=16)        # free SIP bars


def events(rows, ses, ctx, market, nd, short_ok, earliest=None):
    """The pre-open events so far with every input but the intraday ones (universe stocks only, like NX3)."""
    if rows is None or rows.empty:
        return pd.DataFrame()
    ev = E.early_events(rows, pd.DataFrame([ses]), earliest)
    if ev.empty:
        return ev
    ev = ev[ev["symbol"].map(lambda s: bool((ctx.get(s) or {}).get("uni")))]
    if ev.empty:
        return ev
    st = pd.DataFrame([{"symbol": s, "prev_c": ctx[s]["prev_c"], "etb": s in short_ok,
                        **{k: ctx[s][k] for k in N.STOCK_INPUTS}} for s in ev["symbol"].unique()])
    ev = ev.merge(st, on="symbol").assign(spy_r1=market["spy_r1"], spy_r5=market["spy_r5"])
    ev["novelty"] = N.novelty(ev[["symbol", "d"]], nd)
    return ev


def write(root, d, now, x, mods, night=False):
    day_s = f"{d:%Y-%m-%d}"
    p = IL.picks(x, mods) if len(x) else {m: x for m in mods}
    rec = {"day": day_s, "as_of": str(now), "events": len(x), "preview": True, "night": night,
           "models": {m: IL._slim(v) for m, v in p.items()}}
    f = Path(root) / "live" / f"{day_s}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.replace(f)
    return rec


def run(state, minutes, api=None, clock=None, sleep=time.sleep):
    """Polls from 04:00 ET to the open. 3 = nothing more today."""
    root = Path(state) / "instant"
    root.mkdir(parents=True, exist_ok=True)
    api = api or NX.Api()
    clock = clock or (lambda: alpaca.utcnow().tz_convert(S.ET).tz_localize(None))
    stop = time.monotonic() + minutes * 60
    now = clock()
    cal = api.calendar((now - pd.Timedelta(days=NX.LOOKBACK_DAYS + 10)).date(), (now + pd.Timedelta(days=10)).date())
    cal["date"] = pd.to_datetime(cal["date"])
    d = now.normalize()
    if now.hour >= 20:                   # evening: the Night Session (from 21:00 ET, Sun-Thu) belongs to the next session
        nxt = cal.loc[cal["date"] > d, "date"].min()
        if pd.isna(nxt) or (nxt - d).days != 1:
            return 3
        d = nxt
    ses = NX.session_row(cal, d)
    if ses is None or f"{d:%Y-%m-%d}" < IL.FIRST_DAY or now >= ses["open_t"]:
        return 3
    night_start = d - NIGHT                  # 21:00 ET the evening before: the preview (not the ledger rule) starts here
    while time.monotonic() < stop and clock() < night_start:
        sleep(30)
    if clock() < night_start:
        return 0
    day = NX.Day(root, d)
    a = api.assets()
    listed = set(a["symbol"])
    short_ok = set(a.loc[a["shortable"].fillna(False).astype(bool) & a["easy_to_borrow"].fillna(False).astype(bool),
                         "symbol"])
    nd = NX.news_days(root, api, d, cal)
    fb = root / "finbert_meta.json"
    if not fb.exists():
        fb.write_text(json.dumps(json.loads(NX.NX1_META.read_text())["finbert"]))
    finbert, last = api.finbert(fb), NX.recent_heads(root)
    mods = IL.models(api.effect(), float(json.loads(NX.META.read_text())["fire_cut"]))
    ctx, market = {}, None
    while time.monotonic() < stop:
        now = clock()
        if now >= ses["open_t"]:
            break
        t0 = time.monotonic()
        night = now < d + E.EARLIEST             # before 04:00 the preview's tau floor is 21:00 the evening before
        start = d - NIGHT if night else d + E.EARLIEST
        try:
            NX.poll(day, api, ses, now, finbert, last)
            syms = sorted(set(day.rows["symbol"]) if day.rows is not None else set())
            ask = [s for s in syms if s in listed and s not in ctx and s not in day.ctx.get("no_ctx", [])]
            if ask or market is None:
                c, market = NX.stock_context(api, ask, ses["prev"], cal)
                ctx |= c
                day.ctx["no_ctx"] = sorted(set(day.ctx.get("no_ctx", [])) | (set(ask) - set(c)))
            ev = events(day.rows, ses, ctx, market, nd, short_ok, start - d)
            end = min(now - DELAY, ses["open_t"])
            ev = ev[ev["tau"] <= end] if len(ev) else ev
            x = pd.DataFrame()
            if len(ev) and end > start:
                bars = S.day_bars(sorted(set(ev["symbol"]) | {"SPY"}), d, start, end, api.h)
                x = IL.with_intraday(ev, bars, market["spy_prev_c"])
            rec = write(root, d, now, x, mods, night)
            print(f"[instant-early] {now:%H:%M} events {rec['events']}, NX3 picks {len(rec['models']['NX3'])}")
        except Exception as ex:          # a bad read waits for the next poll
            print(f"[instant-early] poll failed: {type(ex).__name__}: {ex}")
        day.save()
        sleep(max(0.0, POLL_S - (time.monotonic() - t0)))
    day.save()
    return 3 if clock() >= ses["open_t"] else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state")
    ap.add_argument("--minutes", type=float, default=20)
    a = ap.parse_args(argv)
    return run(a.state, a.minutes)


if __name__ == "__main__":
    sys.exit(main())
