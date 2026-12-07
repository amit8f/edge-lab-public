"""INSTANT (research/prereg/INSTANT.md): nine ledger books, NX3 and each NXM/NXR/NXK arm trading pre-open news at
the first tight pre-market quote after the model could decide (tau = max(first headline, 04:00) + 1 minute), 3 longs
+ 3 shorts at $500, exit at the next close. Ledger only: no orders. Runs inside NX3's live job:

- live_picks (once, from 9:47 ET): each model's picks from the day's pre-open headlines and 16-minute-delayed SIP
  bars, written to instant/live/<day>.json for the dashboard (not a ledger record);
- close (after the close): the same picks with their entry quotes, ledger kind instant_day;
- settle (after the next close): each trade's net, ledger kind instant_settle.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.news import nx3_study as S
from tracks.news import nx3early_study as E
from tracks.news import nxm_live as M

FIRST_DAY = "2026-12-07"
AFTER_OPEN = pd.Timedelta(minutes=17)          # SIP bars are 16 minutes delayed on the free plan
NAMES = ["NX3", "NX3-HI", *M.ARMS]
HI = 1.5                                       # NX3-HI's bar: |e| / cut >= 1.5 (research/prereg/NX3HI.md)


def book_name(m):
    return f"INSTANT-{m}"


def models(effect, cut, arms=None):
    """{name: (effect function, cut)}: NX3's version 1 model and every arm's version 1 file."""
    out = {"NX3": (effect, float(cut)), "NX3-HI": (effect, HI * float(cut))}   # NX3-HI: Amendment 4
    for a, m in (arms if arms is not None else M.load()).items():
        out[a] = (m.effect, float(m.cut))
    return out


def pre_open(rows, decisions, ses):
    """The day's early events (E.early_events over the logged headline rows) joined to NX3's decided pre-open events
    for the stock, market and novelty inputs, raw previous close and borrow flag."""
    if rows is None or len(rows) == 0:
        return pd.DataFrame()
    ev = E.early_events(rows, pd.DataFrame([ses]))
    dec = [x for x in decisions if x.get("status") == "decided" and pd.Timestamp(x["t"]) <= pd.Timestamp(ses["open_t"])]
    if ev.empty or not dec:
        return pd.DataFrame()
    keep = ["novelty", *S.N.STOCK_INPUTS, *S.N.MARKET_INPUTS]
    st = pd.DataFrame([{"symbol": x["symbol"], "prev_c": x.get("prev_c"), "etb": bool(x.get("etb")),
                        **{k: (x.get("inputs") or {}).get(k) for k in keep}} for x in dec]).drop_duplicates("symbol")
    return ev.merge(st, on="symbol", how="inner")


def with_intraday(ev, bars, spy_prev_c):
    """Adds the intraday inputs at tau (open replaced by the last SIP trade before tau); drops events without one."""
    out = []
    for r in ev.to_dict("records"):
        px, spx = E.px_at(bars.get(r["symbol"]), r["tau"]), E.px_at(bars.get("SPY"), r["tau"])
        if not (np.isfinite(px) and np.isfinite(spx) and r["prev_c"] and spy_prev_c):
            continue
        out.append(r | {"mins_open": 0.0, "r_open": px / r["prev_c"] - 1, "r_react": 0.0, "rv30": np.nan,
                        "spy_open": spx / spy_prev_c - 1, "px_tau": px})
    return pd.DataFrame(out)


def picks(x, mods):
    """{model: picks DataFrame} (fired in tau order, ties by symbol, 3 longs + 3 shorts, shorts easy to borrow)."""
    out = {}
    if x.empty:
        return {m: x for m in mods}
    X = x[S.INPUTS].to_numpy(float)
    for m, (eff, cut) in mods.items():
        e = x.assign(e=eff(X))
        e = e[(np.abs(e["e"]) >= cut) & (np.abs(e["e"]) > 0)]
        e = e[(e["e"] > 0) | e["etb"]]
        out[m] = E.take(e, cut=cut, tcol="tau")
    return out


def _day_picks(day, d, ses, h, effect, cut, arms=None, bars_fn=None, spy_fn=None):
    ev = pre_open(day.rows, day.decisions, ses)
    if ev.empty:
        return {}, 0
    syms = sorted(set(ev["symbol"]) | {"SPY"})
    bars = (bars_fn or (lambda: S.day_bars(syms, d, d + E.EARLIEST, ses["open_t"], h)))()
    spy_prev = (spy_fn or (lambda: S.daily_closes(["SPY"], ses["prev"], ses["prev"], h).get(("SPY", ses["prev"]),
                                                                                         (np.nan,))[0]))()
    x = with_intraday(ev, bars, spy_prev)
    return picks(x, models(effect, cut, arms)), len(x)


def _slim(p):
    return [{"symbol": r.symbol, "side": int(r.side), "e": float(r.e), "tau": str(r.tau), "px_tau": float(r.px_tau)}
            for r in p.itertuples(index=False)]


def live_picks(root, day, d, ses, h, effect, cut, **kw):
    """Once a day after open + 17 minutes: the picks so far for the dashboard (instant/live/<day>.json)."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    f = Path(root) / "instant" / "live" / f"{day_s}.json"
    if day_s < FIRST_DAY or f.exists():
        return None
    p, n = _day_picks(day, d, ses, h, effect, cut, **kw)
    rec = {"day": day_s, "events": n, "models": {m: _slim(v) for m, v in p.items()}}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, default=str))
    tmp.replace(f)
    return rec


def close(root, day, d, ses, h, effect, cut, quote=None, **kw):
    """After the close: each model's picks with their entry quote (ledger kind instant_day)."""
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    led = Ledger(root)
    if day_s < FIRST_DAY or led.has("instant_day", day_s):
        return None
    p, n = _day_picks(day, d, ses, h, effect, cut, **kw)
    quote = quote or (lambda sym, start, side: E.quotes_until(sym, start, ses["open_t"], side, h))
    got = {}
    rec = {"day": day_s, "events": n, "models": {}}
    for m, v in p.items():
        rows = []
        for r in v.itertuples(index=False):
            k = (r.symbol, int(r.side))
            if k not in got:
                got[k] = quote(r.symbol, r.tau + E.WAIT, int(r.side))
            q = got[k]
            rows.append({"symbol": r.symbol, "side": int(r.side), "e": float(r.e), "tau": str(r.tau),
                         "entry_t": str(q[0]) if q else None, "fill": float(q[1]) if q else None,
                         "hs_in": float(q[2]) if q else None})
        rec["models"][m] = rows
    return led.write_json("instant_day", day_s, f"instant/days/{day_s}.json", json.loads(json.dumps(rec, default=str)))


def settle(root, cal, today, h, closes=None):
    """After the next session's close: each filled trade's net (side x (next close / fill - 1) - commission)."""
    led = Ledger(root)
    ses = S.sessions(cal).set_index("date")
    out = []
    for e in [x for x in led.entries() if x["kind"] == "instant_day"]:
        if led.has("instant_settle", e["date"]):
            continue
        d = pd.Timestamp(e["date"])
        if d not in ses.index or ses.loc[d, "next"] > today:
            continue
        prev, nxt = ses.loc[d, "prev"], ses.loc[d, "next"]
        rec = json.loads((Path(root) / e["file"]).read_text())
        syms = sorted({t["symbol"] for v in rec["models"].values() for t in v if t.get("fill")})
        dc = (closes or (lambda: S.daily_closes(syms, prev, nxt, h)))() if syms else {}
        res = {"day": e["date"], "models": {}}
        for m, v in rec["models"].items():
            tr = []
            for t in v:
                basis = S.on_day_basis(dc, t["symbol"], prev, d, nxt) if t.get("fill") else None
                if basis is None:
                    continue
                net = t["side"] * (basis[1] / t["fill"] - 1) - E.commission(t["fill"])
                tr.append(t | {"exit_c": float(basis[1]), "net": float(net)})
            res["models"][m] = {"trades": tr, "usd": float(sum(E.SIZE * t["net"] for t in tr))}
        out.append(led.write_json("instant_settle", e["date"], f"instant/settled/{e['date']}.json",
                                  json.loads(json.dumps(res, default=str))))
    return out
