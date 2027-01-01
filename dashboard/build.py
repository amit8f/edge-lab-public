"""Builds the dashboard's data file (summary.json) from the forward logs the jobs already write. Read-only: it
places no orders and changes no book. Run by .github/workflows/dashboard.yml, which clones each state branch into
<states>/<branch> and saves the output to the `state-dash` branch, where the page reads it.

- books: every forward book with closed trades against its target, P&L and open positions;
- accounts: each Alpaca paper account's equity and P&L % (read-only API calls, keys from the environment);
- jobs: the latest run of every scheduled workflow;
- nx3: the last few NX3 days, every decided headline with its logged inputs (the page replays them through the
  trees), its decision, price at decision, the settled result, the control, and for skipped stocks the next-day
  move; today's symbols also get a latest price;
- ideas: every row of research/IDEAS.md with a status and the date anything about it last changed, flagged
  "stalled" after 7 days with no change and no live book.

No headline text is read or written. Usage: python -m dashboard.build --states st --out dash
"""
import argparse
import json
import math
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from adaptive import accounts as A
from core.alpaca import TRADE
from paper import fwd_eval as F

DATA = "https://data.alpaca.markets/v2"
ET = ZoneInfo("America/New_York")
NX3_DAYS, STALE_DAYS = 7, 7
NX3HI_FIRST_DAY = "2026-11-04"          # NX3-HI and NX3-ALL-HI have no picks before this day
STOP_NOTE = "Stopped after 23 Dec 2026 (your decision); the record stays"      # research/prereg/MERGE1.md
JAN_LAST_DAY = "2026-12-31"           # COST1, NX3-FRESH, NX3-5X5 and SCOUT-MAIN stopped after their forward tests
JAN_NOTE = "Failed its forward test and stopped after 31 Dec 2026 (your decision); the record stays. "
NX3ALL_FIRST_DAY = "2026-11-02"      # the NX3-ALL book has no picks before this day
NX3ALL_LAST_DAY = "2026-12-23"       # or after this one
MERGE1_FIRST_DAY = "2026-12-24"
NX3_COST = 0.002          # NX3's round trip (config/risk.yaml news track), for the skipped stocks' moves
SLIM = ["symbol", "t", "decided_at", "e", "fired", "side", "skip", "entry_iex", "prev_c", "dv20", "etb", "inputs", "vote_e", "ens_e"]

# Forward books: where each one's record lives and what it is judged at (PROTOCOL / the idea's prereg).
NX3_ARMS = ["LGBM", "LIN", "MLP", "ENS", "XGBR", "RFR", "KRR", "CAT"]   # the arms with live books (NXM-RF failed)
ARM_IDEA = {"XGBR": "NXR", "RFR": "NXR", "KRR": "NXK", "CAT": "NXK2"}
ARM_FIRST = {"NXM": "2026-10-29", "NXR": "2026-10-30", "NXK": "2026-11-09", "NXK2": "2026-11-09"}
NXMALL_FIRST_DAY = "2026-11-16"      # each arm's uncapped -ALL book (research/prereg/NXMALL.md) counts from this day
WATCH = [("PICK-MAIN", "SYS2", "state-watch", "watch/books.json", 30), ("PICK-PENNY", "SYS2", "state-watch",
         "watch/books.json", 30), ("SCOUT-MAIN", "SYS2B", "state-scouts", "scouts/books.json", 30),
         ("SCOUT-PENNY", "SYS2B", "state-scouts", "scouts/books.json", 30)]
AI = [("AI-B", "K2", "state-ai", "ai/books.json", "B"), ("COMBO-B", "K6", "state-ai", "combo/books.json", "B"),
      ("WIDE-C", "K4", "state-wide", "wide/books.json", "C"),
      ("WIDE-C-groq", "K7", "state-wide", "wide/books.json", "C-groq")]
LIVE_IDEAS = {"P2-OWN", "P1-ALL", "NXE-EXL", "JUMP1", "NX3", "NX1", "P1", "P2", "P4", "M3", "M4", "M6", "M8", "M10", "P3", "R1", "I1F", "A1F", "META3",
              "SYS1", "SYS2", "SYS2B", "K3", "L1", "NXM", "NXR", "NX3-HI", "NX3-AGENT", "MERGE1", "NX2", "SP1", "CHR-P", "DAY1", "BOOM-SHORT", "BOOM-ALL", "BOOM1", "CRY-TREND", "CRY-TREND-VT", "REBAL1", "SLOWMIX1", "QQQDAY1", "FEDTLT1", "STACK1", "CRY-BIG", "CRY-MEME", "CRY-NEWMEME", "CRY-DAY-FWD", "CRY-WIDE", "CRY-MOM", "PICK2-BAD",
              "K4", "K5", "K6", "K7", "K8", "CR1", "SM1", "FLIP1", "SURV1-LONG", "NXM-VOTE", "ENS-HI", "LONG-ENS5",
              "AUTO1", "AUTO2", "AUTO3", "AUTO4", "AUTO5", "WIRE1", "INSTANT", "BOOM-ALL-I"}


def _json(p):
    try:
        return json.loads(Path(p).read_text().replace("NaN", "null"))
    except (OSError, ValueError):
        return None


def _jsonl(p):
    try:
        return [json.loads(x.replace("NaN", "null")) for x in Path(p).read_text().splitlines() if x.strip()]
    except OSError:
        return []


def _clean(x):
    """NaN and inf to None so the output is valid JSON for the browser."""
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _book(name, idea, target, closed, open_, realized=None, unreal=None, size=None, unit="trades", **extra):
    pnl = (realized or 0.0) + (unreal or 0.0) if realized is not None or unreal is not None else None
    return {"name": name, "idea": idea, "target": target, "unit": unit, "closed": closed, "open": open_,
            "realized": realized, "unrealized": unreal, "size": size,
            "pnl_pct": 100 * pnl / size if pnl is not None and size else None, **extra}


def _nw_t(x, lags=5):
    """Newey-West t of the mean of a daily series (Bartlett weights)."""
    import numpy as np
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return None
    d = x - x.mean()
    v = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / (v / n) ** 0.5) if v > 0 else None


def _sides(days_trades, usd=500.0, verdict_at=100):
    """Per-side report (research/prereg/HEDGE1.md, report only): each side's closed trades, net per trade and $,
    and from verdict_at closed trades on a side, NW t (5 lags) of that side's daily mean net."""
    out = {}
    for name, sgn in (("longs", 1), ("shorts", -1)):
        tr = [(d, t["net"]) for d, ts in days_trades for t in ts
              if (t.get("side") or 0) * sgn > 0 and t.get("net") is not None]
        n = len(tr)
        byday = {}
        for d, net in tr:
            byday.setdefault(d, []).append(net)
        daily = [sum(v) / len(v) for _, v in sorted(byday.items())]
        out[name] = {"n": n, "net_pct": 100 * sum(x for _, x in tr) / n if n else None,
                     "usd": usd * sum(x for _, x in tr),
                     "t": _nw_t(daily) if n >= verdict_at else None, "verdict_at": verdict_at}
    return out


# ---------- books ----------

DRIFT_HIST = Path("research/results/NX3/NX3_fired_trades.csv")   # walk-forward fired trades 2019-2025, after costs


def drift_check(nets, min_conf):
    """CUSUM drift alarm of a book's closed trades against NX3's fired history at the same confidence bar."""
    from dashboard.drift import drift
    if not DRIFT_HIST.exists():
        return None
    h = pd.read_csv(DRIFT_HIST)
    return drift([x for x in nets if x is not None], h.loc[h["conf"] >= min_conf, "net"].to_numpy(float))

def nx3_books(st):
    root = st / "state-nx3" / "nx3"
    log = root / "nx3"              # the ledger's files: nx3/days/<day>.json, nx3/settled/<day>.json
    out = []
    settled = [_json(f) for f in sorted((log / "settled").glob("*.json"))]
    counted = [s for s in settled if s and not s.get("excluded")]
    picks = [t for s in counted for t in s.get("trades", []) if t.get("role") == "picks"]
    days = sorted(f.stem for f in (log / "days").glob("*.json"))
    open_n = 0
    if days and (not settled or days[-1] > max(s["day"] for s in settled if s)):
        open_n = len((_json(log / "days" / f"{days[-1]}.json") or {}).get("picks", []))
    out.append(_book("NX3", "NX3", 100, len(picks), open_n, realized=sum(500 * (t["net"] or 0) for t in picks),
                     size=5000.0, account="EL-NX3", first_day="2026-10-29",
                     drift=_safe(drift_check, [t.get("net") for t in picks], 1.0),
                     excluded_days=[s["day"] for s in settled if s and s.get("excluded")],
                     sides=_sides([(s["day"], [t for t in s.get("trades", []) if t.get("role") == "picks"]) for s in counted])))
    msettled = [_json(f) for f in sorted((root / "nxm" / "settled").glob("*.json"))]
    mdays = sorted((root / "nxm" / "days").glob("*.json"))
    last = _json(mdays[-1]) if mdays and mdays[-1].stem > max((s["day"] for s in msettled if s), default="") else None
    for a in NX3_ARMS:
        tr = [t for s in msettled if s for t in s.get("arms", {}).get(a, {}).get("trades", []) if t.get("role") == "picks"]
        idea = ARM_IDEA.get(a, "NXM")
        open_a = len((last or {}).get("arms", {}).get(a, {}).get("picks", [])) if last else 0
        out.append(_book(f"{idea}-{a}", idea, 100, len(tr), open_a, realized=sum(500 * (t["net"] or 0) for t in tr),
                         size=5000.0, first_day=ARM_FIRST[idea], note=STOP_NOTE if a in ("KRR", "CAT") else None,
                         sides=_sides([(s["day"], [t for t in s.get("arms", {}).get(a, {}).get("trades", [])
                                                   if t.get("role") == "picks"]) for s in msettled if s])))
    xsettled = [_json(f) for f in sorted((root / "nxmall" / "settled").glob("*.json"))]
    xdays = sorted((root / "nxmall" / "days").glob("*.json"))
    xlast = _json(xdays[-1]) if xdays and xdays[-1].stem > max((s["day"] for s in xsettled if s), default="") else None
    for a in NX3_ARMS:          # the uncapped -ALL copy of each arm, sized like NX3-ALL (research/prereg/NXMALL.md)
        tr = [t for s in xsettled if s for t in s.get("arms", {}).get(a, {}).get("trades", []) if t.get("role") == "picks"]
        idea = ARM_IDEA.get(a, "NXM")
        out.append(_book(f"{idea}-{a}-ALL", "NXM-ALL", 30, len(tr),
                         len((xlast or {}).get("arms", {}).get(a, {}).get("picks", [])),
                         realized=sum(5000 * (t.get("w") or 0) * (t.get("net") or 0) for t in tr), size=5000.0,
                         first_day=NXMALL_FIRST_DAY, note=STOP_NOTE, base=f"{idea}-{a}"))
    asettled = [_json(f) for f in sorted((root / "nx3all" / "settled").glob("*.json"))]
    adays = sorted((root / "nx3all" / "days").glob("*.json"))
    tr = [t for x in asettled if x for t in x.get("trades", []) if t.get("role") == "picks"]
    alast = _json(adays[-1]) if adays and adays[-1].stem > max((x["day"] for x in asettled if x), default="") else None
    out.append(_book("NX3-ALL", "NX3-ALL", 30, len(tr), len((alast or {}).get("picks", [])),
                     realized=sum(5000 * (t.get("w") or 0) * (t.get("net") or 0) for t in tr), size=5000.0,
                     first_day="2026-11-02", note=STOP_NOTE, drift=_safe(drift_check, [t.get("net") for t in tr], 1.0)))
    hsettled = [_json(f) for f in sorted((root / "nx3hi" / "settled").glob("*.json"))]
    hdays = sorted((root / "nx3hi" / "days").glob("*.json"))
    htr = [t for x in hsettled if x for t in x.get("trades", []) if t.get("role") == "picks"]
    hlast = _json(hdays[-1]) if hdays and hdays[-1].stem > max((x["day"] for x in hsettled if x), default="") else None
    out.append(_book("NX3-HI", "NX3-HI", 100, len(htr), len((hlast or {}).get("picks", [])),
                     realized=sum(500 * (t.get("net") or 0) for t in htr), size=5000.0, first_day="2026-11-04",
                     drift=_safe(drift_check, [t.get("net") for t in htr], 1.5),
                     sides=_sides([(x["day"], [t for t in x.get("trades", []) if t.get("role") == "picks"]) for x in hsettled if x])))
    gsettled = [_json(f) for f in sorted((root / "nx3allhi" / "settled").glob("*.json"))]
    gdays = sorted((root / "nx3allhi" / "days").glob("*.json"))
    gtr = [t for x in gsettled if x for t in x.get("trades", []) if t.get("role") == "picks"]
    glast = _json(gdays[-1]) if gdays and gdays[-1].stem > max((x["day"] for x in gsettled if x), default="") else None
    out.append(_book("NX3-ALL-HI", "NX3-ALL-HI", 30, len(gtr), len((glast or {}).get("picks", [])),
                     realized=sum(5000 * (t.get("w") or 0) * (t.get("net") or 0) for t in gtr), size=5000.0,
                     first_day="2026-11-04", note=STOP_NOTE + "; still logged for SURV1-LONG",
                     drift=_safe(drift_check, [t.get("net") for t in gtr], 1.5)))
    lsettled = [_json(f) for f in sorted((root / "surv1long" / "settled").glob("*.json"))]
    ltr = [t for x in lsettled if x for t in x.get("trades", [])]
    out.append(_book("SURV1-LONG", "SURV1-LONG", 100, sum(t.get("side", 0) > 0 for t in ltr), 0,   # target: 100 longs
                     realized=sum(x.get("book_pnl") or 0 for x in lsettled if x), size=5000.0, first_day="2026-11-25",
                     unit="long trades", note="NX3-ALL-HI's trades, longs held by the survival model; settles 5 sessions after entry",
                     long_gain_usd=5000 * sum(x.get("long_gain") or 0 for x in lsettled if x)))
    csettled = [x for x in (_json(f) for f in sorted((root / "cost1" / "settled").glob("*.json"))) if x]
    ctr = [t for x in csettled for t in x.get("trades", []) if t.get("kept")]
    out.append(_book("COST1", "COST1", 100, len(ctr), 0, realized=sum(x.get("book_pnl_cost1") or 0 for x in csettled),
                     size=5000.0, first_day="2026-11-25", unit="kept trades",
                     note=JAN_NOTE + "NX3-ALL-HI with real quoted spreads, skipping entries whose half-spread is above 0.5%",
                     measured_all_usd=sum(x.get("book_pnl_measured") or 0 for x in csettled),
                     flat_all_usd=sum(x.get("book_pnl_flat") or 0 for x in csettled)))
    vsettled = [x for x in (_json(f) for f in sorted((root / "nxvote" / "settled").glob("*.json"))) if x]
    vdays = sorted((root / "nxvote" / "days").glob("*.json"))
    vtr = [t for x in vsettled for t in x.get("trades", []) if t.get("role") == "picks"]
    vlast = _json(vdays[-1]) if vdays and vdays[-1].stem > max((x["day"] for x in vsettled), default="") else None
    out.append(_book("NXM-VOTE", "NXM-VOTE", 100, len(vtr), len((vlast or {}).get("picks", [])),
                     realized=sum(x.get("book_pnl") or 0 for x in vsettled), size=5000.0, first_day="2026-11-25",
                     note="Trades a news event only when LGBM, MLP, ENS and RFR all fire the same way"))
    esettled = [x for x in (_json(f) for f in sorted((root / "enshi" / "settled").glob("*.json"))) if x]
    edays = sorted((root / "enshi" / "days").glob("*.json"))
    etr = [t for x in esettled for t in x.get("trades", []) if t.get("role") == "picks"]
    elast = _json(edays[-1]) if edays and edays[-1].stem > max((x["day"] for x in esettled), default="") else None
    out.append(_book("ENS-HI", "ENS-HI", 100, len(etr), len((elast or {}).get("picks", [])),
                     realized=sum(x.get("book_pnl") or 0 for x in esettled), size=5000.0, first_day="2026-12-02",
                     note="NXM-ENS (5-model blend) with NX3-HI's high bar: 3 longs + 3 shorts a day, $500 each",
                     sides=_sides([(x["day"], [t for t in x.get("trades", []) if t.get("role") == "picks"]) for x in esettled])))
    msettled1 = [x for x in (_json(f) for f in sorted((root / "merge1" / "settled").glob("*.json"))) if x]
    mdays1 = sorted((root / "merge1" / "days").glob("*.json"))
    mtr1 = [t for x in msettled1 for t in x.get("trades", []) if t.get("role") == "picks"]
    mlast1 = _json(mdays1[-1]) if mdays1 and mdays1[-1].stem > max((x["day"] for x in msettled1), default="") else None
    out.append(_book("MERGE1", "MERGE1", 100, len(mtr1), len((mlast1 or {}).get("picks", [])),
                     realized=sum(x.get("book_pnl") or 0 for x in msettled1), size=5000.0, first_day=MERGE1_FIRST_DAY,
                     note="One book from eight news models' votes: the strongest 3 longs + 3 shorts a day, $500 each; "
                          "verdict at 100 trades and 60 days",
                     sides=_sides([(x["day"], [t for t in x.get("trades", []) if t.get("role") == "picks"]) for x in msettled1])))
    lsettled5 = [x for x in (_json(f) for f in sorted((root / "longens5" / "settled").glob("*.json"))) if x]
    ldays5 = sorted((root / "longens5" / "days").glob("*.json"))
    llast5 = _json(ldays5[-1]) if ldays5 and ldays5[-1].stem > max((x["day"] for x in lsettled5), default="") else None
    aud = _json(root / "longens5" / "audit.json") or {}
    t_all = aud.get("A_day_t_all_days")           # the audit logs S.tstat's dict; older files may hold the number
    t_all = t_all.get("t_nw") if isinstance(t_all, dict) else t_all
    pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    med = (aud.get("half_spread_quantiles") or {}).get("0.5")
    aud_note = ("" if not aud.get("days") else
                f"; audit over {aud['days']} days: quotes found {pct(aud.get('quote_coverage'))} (history 96%), "
                f"skipped as too wide {pct(aud.get('skipped_share'))} (history 40%), median half-spread "
                f"{'-' if med is None else f'{100 * med:.2f}%'}, day t over all days "
                f"{'-' if t_all is None or t_all != t_all else round(t_all, 2)} (history 1.85)")
    for k, (cap, size, what) in {"A": (3, 500, "first 3 longs, $500 each"), "B": (5, 300, "first 5 longs, $300 each (primary)"),
                                 "C": (5, 500, "first 5 longs, $500 each")}.items():
        n_tr = sum(len((x.get("pnl") or {}).get("chosen_A" if k == "A" else "chosen_B") or []) for x in lsettled5)
        out.append(_book(f"LONG-ENS5 {k}", "LONG-ENS5", 100, n_tr, min(cap, len((llast5 or {}).get("picks", []))),
                         realized=sum((x.get("pnl") or {}).get(k, 0.0) for x in lsettled5), size=5000.0,
                         first_day="2026-12-04", note=f"NXM-ENS buys only, entry half-spread <= 0.5%: {what}; verdict at 60 days + 100 B trades" + (aud_note if k == "A" else ""),
                         control_usd=sum((x.get("pnl") or {}).get("control_B", 0.0) for x in lsettled5) if k == "B" else None))
    ssettled = [_json(f) for f in sorted((root / "nx3sds" / "settled").glob("*.json"))]
    str_ = [t for x in ssettled if x for t in x.get("trades", []) if t.get("role") == "picks"]
    sopen = len((alast or {}).get("picks", [])) if (alast or {}).get("day", "") >= "2026-11-10" else 0
    out.append(_book("NX3-ALL-SDS", "NX3-ALL-SDS", 30, len(str_), sopen,      # NX3-ALL's trades, shorts sold at 15:55
                     realized=sum(5000 * (t.get("w") or 0) * (t.get("net") or 0) for t in str_), size=5000.0,
                     first_day="2026-11-10"))
    gsettled = [_json(f) for f in sorted((root / "nx3agent" / "settled").glob("*.json"))]
    agdays = sorted((root / "nx3agent" / "days").glob("*.json"))
    alast2 = _json(agdays[-1]) if agdays and agdays[-1].stem > max((x["day"] for x in gsettled if x), default="") else None
    out.append(_book("NX3-AGENT", "NX3-AGENT", 100, sum(x.get("taken") or 0 for x in gsettled if x),
                     sum(e.get("action") != "SKIP" for e in (alast2 or {}).get("events", [])),
                     realized=sum(x.get("book_pnl") or 0 for x in gsettled if x), size=5000.0, first_day="2026-11-05"))
    out += _safe(instant_books, root, None, st / "state-instant" / "instant") or []
    out += _safe(boomi_books, st) or []
    return out


def instant_feed(st, prices=None, days=10):
    """INSTANT's picks per day for the Live tab's day list: [{day, models: {model: [pick]}}], newest first. A pick
    has its decision time (tau), side, effect, entry (the pre-market quote once read after the close, before that the
    last SIP trade at the decision), the latest price while open and the net once settled."""
    base, early = st / "state-nx3" / "nx3" / "instant", st / "state-instant" / "instant"
    recs = {}
    for src in (early / "live", base / "live", base / "days"):
        for f in sorted(src.glob("*.json"))[-days:]:
            recs[f.stem] = _json(f) or {}
    settled = {f.stem: _json(f) or {} for f in sorted((base / "settled").glob("*.json"))[-days:]}
    want = {t["symbol"] for d, x in recs.items() if d not in settled for v in (x.get("models") or {}).values() for t in v}
    px = (prices or instant_prices)(want) if want else {}
    out = []
    for d in sorted(recs, reverse=True)[:days]:
        sm = settled.get(d, {}).get("models") or {}
        models = {}
        for m, v in (recs[d].get("models") or {}).items():
            nets = {(t["symbol"], t["side"]): t.get("net") for t in (sm.get(m) or {}).get("trades", [])}
            rows = []
            for t in v:
                if "fill" in t and not t.get("fill"):
                    continue                 # no tight pre-market quote: no trade
                rows.append({"symbol": t["symbol"], "side": t["side"], "e": t.get("e"), "t": str(t["tau"]).replace(" ", "T"),
                             "entry": t.get("fill") or t.get("px_tau"), "last_price": None if d in settled else px.get(t["symbol"]),
                             "net": nets.get((t["symbol"], t["side"]))})
            models[m] = rows
        out.append({"day": d, "preview": bool(recs[d].get("preview")), "night": bool(recs[d].get("night")), "as_of": recs[d].get("as_of"),
                    "models": models})
    return out


def _boomi_days(st):
    """BOOM-ALL-I (research/prereg/BOOMALLI.md): {day: {live, fills, settle}} from state-instant/boomi."""
    base = st / "state-instant" / "boomi"
    days = {}
    for f in sorted((base / "live").glob("*.json")):
        days[f.stem] = {"live": _json(f) or {}, "fills": _json(base / "ledger" / "days" / f.name),
                        "settle": _json(base / "ledger" / "settle" / f.name)}
    return days


def boomi_books(st, prices=None):
    """BOOM-ALL-I card: settled days from the ledger; the open days marked at the latest price against the fill (or the
    last pre-market price at the commit while the fill isn't read yet), $500 a trade, before costs."""
    days = _boomi_days(st)
    if not days:
        return []
    open_ = {d: x for d, x in days.items() if not x["settle"]}
    want = {t["symbol"] for x in open_.values() for t in x["live"].get("shorts", []) + x["live"].get("longs", [])}
    px = (prices or instant_prices)(want) if want else {}
    tr = [(d, t) for d, x in days.items() if x["settle"] for t in x["settle"].get("trades", [])]
    un, n = 0.0, 0
    for x in open_.values():
        fills = {t["symbol"]: t.get("fill") for t in ((x["fills"] or {}).get("trades") or [])}
        for t in x["live"].get("shorts", []) + x["live"].get("longs", []):
            entry = fills.get(t["symbol"]) or t.get("px_commit")
            if entry and px.get(t["symbol"]):
                un += 500 * t["side"] * (px[t["symbol"]] / entry - 1)
                n += 1
    return [_book("BOOM-ALL-I", "BOOM-ALL-I", 100, sum(1 for _, t in tr if t.get("status") == "settled"), n,
                  realized=sum(x["settle"].get("usd") or 0.0 for x in days.values() if x["settle"]),
                  unreal=un if n else None, size=5000.0, first_day="2026-12-10",
                  note="BOOM-ALL's rule re-run from 04:00 ET; each stock is bought or shorted at the first tight "
                       "pre-market quote after it is chosen (3 + 3, $500), out at +-8% or the close",
                  sides=_sides([(d, [t for t in x["settle"].get("trades", []) if t.get("status") == "settled"])
                                for d, x in days.items() if x["settle"]]))]


def boomi_feed(st, prices=None, days=10):
    """BOOM-ALL-I's picks per day for the Live tab's day list: [{day, shorts: [pick], longs: [pick]}], newest first."""
    all_ = _boomi_days(st)
    open_ = {d: x for d, x in all_.items() if not x["settle"]}
    want = {t["symbol"] for x in open_.values() for t in x["live"].get("shorts", []) + x["live"].get("longs", [])}
    px = (prices or instant_prices)(want) if want else {}
    out = []
    for d in sorted(all_, reverse=True)[:days]:
        x = all_[d]
        fills = {t["symbol"]: t for t in ((x["fills"] or {}).get("trades") or [])}
        nets = {t["symbol"]: t for t in ((x["settle"] or {}).get("trades") or [])}
        rec = {"day": d, "as_of": x["live"].get("as_of"), "preview": not x["fills"]}
        for key in ("shorts", "longs"):
            rows = []
            for t in x["live"].get(key, []):
                f, r = fills.get(t["symbol"]), nets.get(t["symbol"])
                if x["fills"] and not (f or {}).get("fill"):
                    continue                 # no tight pre-market quote: no trade
                rows.append({"symbol": t["symbol"], "side": t["side"], "t": str(t["committed_at"]).replace(" ", "T"),
                             "d6": t.get("d6"), "entry": (f or {}).get("fill") or t.get("px_commit"),
                             "last_price": None if x["settle"] else px.get(t["symbol"]),
                             "net": r.get("net") if r and r.get("status") == "settled" else None})
            rec[key] = rows
        out.append(rec)
    return out


INSTANT_MODELS = ["NX3", "NX3-HI", "LGBM", "LIN", "MLP", "ENS", "XGBR", "RFR", "KRR", "CAT"]


def instant_books(root, prices=None, early=None):
    """INSTANT (research/prereg/INSTANT.md): each model's pre-market-entry book. Settled days from
    instant/settled/<day>.json; days not settled yet are marked at the latest price against the entry quote (or the
    last SIP trade at the decision while the quote isn't read yet), before costs."""
    base = Path(root) / "instant"
    settled = {f.stem: _json(f) or {} for f in sorted((base / "settled").glob("*.json"))}
    open_days = {}
    srcs = ([Path(early) / "live"] if early else []) + [base / "live", base / "days"]
    for src in srcs:            # pre-market preview, then the 9:47 picks, then the after-close record, each replacing
        for f in sorted(src.glob("*.json")):          # the one before
            if f.stem not in settled:
                open_days[f.stem] = _json(f) or {}
    want = {t["symbol"] for x in open_days.values() for v in (x.get("models") or {}).values() for t in v}
    px = (prices or instant_prices)(want) if want else {}
    out = []
    for m in INSTANT_MODELS:
        name = f"INSTANT-{m}"
        tr = [(d, t) for d, x in settled.items() for t in ((x.get("models") or {}).get(m) or {}).get("trades", [])]
        un, n, picks = 0.0, 0, []
        for x in open_days.values():
            for t in (x.get("models") or {}).get(m) or []:
                entry, last = t.get("fill") or t.get("px_tau"), px.get(t["symbol"])
                if "fill" in t and not t.get("fill"):
                    continue                # no tight pre-market quote: no trade
                if entry and last:
                    un += 500 * t["side"] * (last / entry - 1)
                    n += 1
                    picks.append({"symbol": t["symbol"], "side": "long" if t["side"] > 0 else "short",
                                  "pl_pct": 100 * t["side"] * (last / entry - 1)})
        out.append(_book(name, "INSTANT", 100, len(tr), n,
                         realized=sum(((x.get("models") or {}).get(m) or {}).get("usd", 0.0) for x in settled.values()),
                         unreal=un if n else None, size=5000.0, first_day="2026-12-07",
                         note=f"{m}'s pre-open news picks bought or shorted at the first tight pre-market quote after "
                              "the model could decide (not at 9:31); 3 longs + 3 shorts, $500 each, sold at the next close",
                         sides=_sides([(d, [t]) for d, t in tr]), open_picks=picks))
    return out


FRESH_FIRST_DAY = "2026-11-30"      # NX3-FRESH's forward test counts from this day (research/prereg/NX3FRESH.md)


def stale_keys(day_dir):
    """Symbols of a day's decided events whose IEX price at decision was a print from an earlier day."""
    out = set()
    for r in _jsonl(day_dir / "decisions.jsonl"):
        t = r.get("entry_iex_t")
        if r.get("status") != "decided" or not t:
            continue
        try:
            if pd.Timestamp(t).tz_convert("America/New_York").date().isoformat() != day_dir.name:
                out.add(r["symbol"])
        except (ValueError, TypeError):
            continue
    return out


def fresh_books(st, first_day=FRESH_FIRST_DAY):
    """NX3-FRESH and NX3-HI-FRESH: the NX3 and NX3-HI ledger books without the picks decided on a stale IEX print
    (slots not refilled), from first_day; each card also carries its base book over the same days."""
    root = st / "state-nx3" / "nx3"
    out = []
    for name, base, sub in (("NX3-FRESH", "NX3", "nx3"), ("NX3-HI-FRESH", "NX3-HI", "nx3hi")):
        sdir = root / sub / "settled"
        kept, all_ = [], []
        for f in sorted(sdir.glob("*.json")):
            x = _json(f)
            if not x or x.get("excluded") or not first_day <= x.get("day", "") <= JAN_LAST_DAY:
                continue
            bad = stale_keys(root / "days" / x["day"])
            for t in x.get("trades", []):
                if t.get("role") != "picks":
                    continue
                all_.append(t)
                if t.get("symbol") not in bad:
                    kept.append(t)
        out.append(_book(name, "NX3-FRESH", 30, len(kept), 0, realized=sum(500 * (t.get("net") or 0) for t in kept),
                         size=5000.0, first_day=first_day, base=base,
                         note=(JAN_NOTE if name == "NX3-FRESH" else "Stopped with NX3-FRESH after 31 Dec 2026; the record stays. ") + "NX3's picks minus those decided on an IEX price from an earlier day",
                         base_usd=sum(500 * (t.get("net") or 0) for t in all_), skipped=len(all_) - len(kept)))
    return out


JUMP_FIRST_DAY = "2026-11-30"       # JUMP1's forward shadow book counts from this day (research/prereg/JUMP1.md, Amendment 3)
JUMP_CUT = 0.09317343173431736      # research/results/LONG/jump_cut.json (2019-2023 top third, fixed)


def jump_keys(day_dir, cut=JUMP_CUT):
    """Symbols of a day's decided events with news by 9:31 and entry more than `cut` above the previous close."""
    out = set()
    for r in _jsonl(day_dir / "decisions.jsonl"):
        x = r.get("inputs") or {}
        mo, ro, rr = x.get("mins_open"), x.get("r_open"), x.get("r_react")
        if r.get("status") != "decided" or None in (mo, ro, rr):
            continue
        try:
            if float(mo) <= 1.0 and (1 + float(ro)) * (1 + float(rr)) - 1 > cut:
                out.add(r["symbol"])
        except (TypeError, ValueError):
            continue
    return out


def jump_books(st, first_day=JUMP_FIRST_DAY):
    """JUMP1-FWD: NX3-HI's ledger buys on pre-open news after a big jump, $500 each, from first_day; the card also
    carries NX3-HI's other buys over the same days."""
    root = st / "state-nx3" / "nx3"
    kept, rest = [], []
    for f in sorted((root / "nx3hi" / "settled").glob("*.json")):
        x = _json(f)
        if not x or x.get("excluded") or x.get("day", "") < first_day:
            continue
        hit = jump_keys(root / "days" / x["day"])
        for t in x.get("trades", []):
            if t.get("role") == "picks" and (t.get("side") or 0) > 0:
                (kept if t.get("symbol") in hit else rest).append(t)
    def usd(ts):
        return sum(500 * (t.get("net") or 0) for t in ts)
    return [_book("JUMP1-FWD", "JUMP1", 30, len(kept), 0, realized=usd(kept), size=5000.0, first_day=first_day,
                  base="NX3-HI other buys", note="NX3-HI buys on news by 9:31 that already jumped over 9.3%",
                  base_usd=usd(rest), skipped=len(rest))]


def x5_books(st):
    """NX3-5X5 (research/prereg/CAP1.md): NX3 with 5 long + 5 short slots, $500 a trade, from 2026-11-30; the card
    also carries NX3's own book over the same days."""
    root = st / "state-nx3" / "nx3"
    sett = [x for x in (_json(f) for f in sorted((root / "nx3x5" / "settled").glob("*.json"))) if x]
    tr = [t for x in sett for t in x.get("trades", []) if t.get("role") == "picks"]
    days = {x["day"] for x in sett}
    base = [t for f in sorted((root / "nx3" / "settled").glob("*.json")) for x in [_json(f)]
            if x and x.get("day") in days for t in x.get("trades", []) if t.get("role") == "picks"]
    return [_book("NX3-5X5", "CAP1", 30, len(tr), 0, realized=sum(500 * (t.get("net") or 0) for t in tr), size=5000.0,
                  first_day="2026-11-30", base="NX3", note=JAN_NOTE + "NX3 with 5 buys + 5 shorts a day instead of 3 + 3",
                  base_usd=sum(500 * (t.get("net") or 0) for t in base))]


def nxe_exl_book(st):
    """NXE-EXL (research/prereg/NXE.md, level 3): Gemini's stop and target for each NX3 pick, logged after the close
    from 2026-11-02. A log only: no settlement is built yet, so the card counts answers, not money."""
    days = [x for x in (_json(f) for f in sorted((st / "state-nx3" / "nx3" / "nxe_exl" / "days").glob("*.json"))) if x]
    tr = [t for x in days for t in x.get("trades", [])]
    ok = [t for t in tr if t.get("stop_atr") is not None and t.get("target_atr") is not None]
    note = (f"Gemini picks a stop and a take-profit for each NX3 trade. Logged {len(days)} days, {len(ok)} of "
            f"{len(tr)} trades answered. Log only: not scored yet.")
    if ok:
        note += (f" Typical stop {sorted(t['stop_atr'] for t in ok)[len(ok) // 2]:.1f} ATR, target "
                 f"{sorted(t['target_atr'] for t in ok)[len(ok) // 2]:.1f} ATR.")
    return [_book("NXE-EXL", "NXE-EXL", None, len(ok), None, unit="logged exits", first_day="2026-11-02",
                  last_log=days[-1]["day"] if days else None, note=note)]


def wire1_books(st):
    """WIRE1 (research/prereg/WIRE1.md): NX3's model on wire releases at first sight, $500 a trade; arms HI (primary)
    and NX3."""
    root = st / "state-wire1" / "wire1"
    sett = [x for x in (_json(f) for f in sorted((root / "settled").glob("*.json"))) if x and not x.get("excluded")]
    out = []
    for arm, name, note in (("HI", "WIRE1-HI", "NX3-HI's rule on press releases the moment they come out"),
                            ("NX3", "WIRE1-NX3", "NX3's rule on press releases the moment they come out")):
        tr = [t for x in sett for t in x.get("arms", {}).get(arm, {}).get("trades", []) if t.get("role") == "picks"]
        out.append(_book(name, "WIRE1", 30, len(tr), 0, realized=sum(500 * (t.get("net") or 0) for t in tr),
                         size=5000.0, first_day=min((x["day"] for x in sett), default="2026-11-30"), note=note))
    return out


def mark_open_nx3(books, days):
    """NX3 and NX3-ALL ledger books show settled results only; add the trades still open (days not settled yet) marked
    at the latest price against the IEX price at decision, before costs, so the card is the overall P&L."""
    un = {"NX3": 0.0, "NX3-ALL": 0.0, "NX3-HI": 0.0, "NX3-ALL-HI": 0.0, "NXM-VOTE": 0.0, "COST1": 0.0, "ENS-HI": 0.0, "MERGE1": 0.0}
    n = {"NX3": 0, "NX3-ALL": 0, "NX3-HI": 0, "NX3-ALL-HI": 0, "NXM-VOTE": 0, "COST1": 0, "ENS-HI": 0, "MERGE1": 0}
    for d in days:
        if d.get("settled") or d.get("excluded"):
            continue
        for e in d["events"]:
            px, last = e.get("entry_iex"), e.get("last_price")
            if not px or not last:
                continue
            mv = last / px - 1
            if e.get("side"):
                un["NX3"] += 500 * e["side"] * mv
                n["NX3"] += 1
            a = (e.get("arms") or {}).get("ALL")
            if a and a.get("side") and a.get("w"):
                un["NX3-ALL"] += 5000 * a["w"] * a["side"] * mv
                n["NX3-ALL"] += 1
            h = (e.get("arms") or {}).get("HI")
            if h and h.get("side"):
                un["NX3-HI"] += 500 * h["side"] * mv
                n["NX3-HI"] += 1
            for arm, name in (("ENSHI", "ENS-HI"), ("MERGE1", "MERGE1")):
                h = (e.get("arms") or {}).get(arm)
                if h and h.get("side"):
                    un[name] += 500 * h["side"] * mv
                    n[name] += 1
            g = (e.get("arms") or {}).get("ALLHI")
            if g and g.get("side") and g.get("w"):
                un["NX3-ALL-HI"] += 5000 * g["w"] * g["side"] * mv
                n["NX3-ALL-HI"] += 1
            for arm, name in (("VOTE", "NXM-VOTE"), ("COST1", "COST1")):      # same marking; COST1's open trades
                x = (e.get("arms") or {}).get(arm)                                  # are NX3-ALL-HI's, spread not read yet
                if x and x.get("side") and x.get("w"):
                    un[name] += 5000 * x["w"] * x["side"] * mv
                    n[name] += 1
    for d in days:                    # the capped NXM/NXR/NXK arms, $500 a trade
        if d.get("settled") or d.get("excluded"):
            continue
        for e in d["events"]:
            px, last = e.get("entry_iex"), e.get("last_price")
            if not px or not last:
                continue
            for a in NX3_ARMS:
                x = (e.get("arms") or {}).get(a)
                if x and x.get("side") and x.get("net") is None:
                    name = f"{ARM_IDEA.get(a, 'NXM')}-{a}"
                    un[name] = un.get(name, 0.0) + 500 * x["side"] * (last / px - 1)
                    n[name] = n.get(name, 0) + 1
    allname = {f"{a}-ALL": f"{ARM_IDEA.get(a, 'NXM')}-{a}-ALL" for a in NX3_ARMS}
    for d in days:
        if d.get("settled") or d.get("excluded"):
            continue
        for e in d["events"]:
            px, last = e.get("entry_iex"), e.get("last_price")
            if not px or not last:
                continue
            for k, name in allname.items():
                x = (e.get("arms") or {}).get(k)
                if x and x.get("side") and x.get("w") and x.get("net") is None:
                    un[name] = un.get(name, 0.0) + 5000 * x["w"] * x["side"] * (last / px - 1)
                    n[name] = n.get(name, 0) + 1
    for k, (cap, size) in {"A": (3, 500.0), "B": (5, 300.0), "C": (5, 500.0)}.items():
        name = f"LONG-ENS5 {k}"
        for d in days:
            if d.get("settled") or d.get("excluded") or d.get("day", "") < "2026-12-04":
                continue
            longs, seen = [], set()
            for e in sorted(d["events"], key=lambda x: (str(x.get("t")), x["symbol"])):
                x = (e.get("arms") or {}).get("ENS-ALL")
                if x and x.get("side") == 1 and e["symbol"] not in seen:
                    seen.add(e["symbol"])
                    longs.append(e)
            for e in longs[:cap]:        # entry half-spread filter is applied at settle, so a mark may include a skip
                px, last = e.get("entry_iex"), e.get("last_price")
                if px and last:
                    un[name] = un.get(name, 0.0) + size * (last / px - 1)
                    n[name] = n.get(name, 0) + 1
    for b in books:
        if b["name"] in un and b.get("size") and n[b["name"]]:
            b["open"] = n[b["name"]]
            b["unrealized"] = un[b["name"]]
            b["pnl_pct"] = 100 * ((b["realized"] or 0.0) + un[b["name"]]) / b["size"]
    return books


def chrp_book(st):
    """CHR-P $1,000 penny ledger book (research/prereg/CHR.md); size is a fraction of the book, net a return."""
    w = st / "state-chrp" / "chrp" / "work"
    tr = [t for t in (_json(f) for f in sorted((w / "settled").glob("*.json"))) if t and t.get("role") == "pick"]
    op = [x for x in (_json(w / "open.json") or []) if x.get("role") == "pick"]
    return [_book("CHR-P", "CHR-P", 30, len(tr), len(op), realized=sum(1000 * (t.get("size") or 0) * (t.get("net") or 0)
                                                                     for t in tr), size=1000.0)]


def boomshort_book(st):
    """BOOM-SHORT $5,000 ledger book (research/prereg/BOOMSHORT.md): $500 shorts settled the same day."""
    led = st / "state-boomshort" / "boomshort" / "ledger"
    st_ = [_json(f) for f in sorted((led / "settle").glob("*.json"))]
    closed = sum(1 for x in st_ if x for v in x.get("trades", {}).values() if v.get("status") == "settled")
    return [_book("BOOM-SHORT", "BOOM-SHORT", 100, closed, 0, realized=sum((x or {}).get("pnl_usd") or 0.0 for x in st_),
                  size=5000.0, days=len(list((led / "days").glob("*.json"))))]


def boomall_books(st):
    """BOOM-ALL $5,000 ledger book (research/prereg/BOOMALL.md): each side its own card, judged at 100 trades."""
    led = st / "state-boomshort" / "boomall" / "ledger"
    st_ = [x for x in (_json(f) for f in sorted((led / "settle").glob("*.json"))) if x]
    days = len(list((led / "days").glob("*.json")))
    out = []
    for side, label in (("shorts", "short"), ("longs", "buy")):
        closed = sum(1 for x in st_ for v in (x.get(side) or {}).values() if v.get("status") == "settled")
        note = None if days else "Starts the morning after its history run picks the line and k (2019-2023)."
        out.append(_book(f"BOOM-ALL {label}s", "BOOM-ALL", 100, closed, 0,
                         realized=sum(x.get(f"{side}_pnl_usd") or 0.0 for x in st_), size=5000.0, days=days, note=note))
    for b, (side, sign) in zip(out, (("shorts", -1), ("longs", 1))):
        un, n = boomall_open_marks(led, side, sign)
        if n:
            b["open"], b["unrealized"] = n, un
            b["pnl_pct"] = 100 * ((b["realized"] or 0.0) + un) / 5000.0
    return out


def boomall_open_marks(led, side, sign, opens=None, prices=None):
    """BOOM-ALL trades of days not settled yet, marked at the latest price against the 9:30 open (or the minute
    after a late decision), $500 each, before costs and stops: (dollars, trades)."""
    un, n = 0.0, 0
    for f in sorted((led / "days").glob("*.json")):
        rec = _json(f) or {}
        if (led / "settle" / f.name).exists() or rec.get("status") != "decided" or not rec.get(side):
            continue
        o = opens(rec[side], f.stem) if opens else session_opens(rec[side], f.stem)
        px = prices(set(rec[side])) if prices else latest_prices(set(rec[side]))
        for s in rec[side]:
            if o.get(s) and px.get(s):
                un += 500.0 * sign * (px[s] / o[s] - 1)
                n += 1
    return un, n


def boomsurp_tab(st, n=10):
    """BOOM-SURPRISE's forward list (research/prereg/BOOMSURP.md, Amendment 1; log only): how often each list's stocks
    made a move that is big for them, and the last n mornings with each pick's move once the day is settled."""
    led = st / "state-boomshort" / "boomsurp" / "ledger"
    days, rates = [], []
    for f in sorted((led / "days").glob("*.json")):
        rec, stl = _json(f) or {}, _json(led / "settle" / f.name) or {}
        r = stl.get("rate")
        if r and all(r.get(k) is not None for k in ("surprise", "boom1", "random")):
            rates.append(r)
        stocks, mv = rec.get("stocks") or {}, stl.get("moves") or {}
        days.append({"day": f.stem, "status": rec.get("status") or "error", "reason": rec.get("reason"), "rate": r,
                     "picks": [{"symbol": s, "chance": (stocks.get(s) or {}).get("chance"),
                                "pre_news": (stocks.get(s) or {}).get("pre_news"), "why": (stocks.get(s) or {}).get("why"),
                                "move": mv.get(s)} for s in (rec.get("lists") or {}).get("surprise", [])]})
    return {"days": days[-n:][::-1], "settled": len(rates), "need": 60,
            "rate": {k: sum(r[k] for r in rates) / len(rates) if rates else None for k in ("surprise", "boom1", "random")},
            "history": {"surprise": 0.192, "boom1": 0.123, "random": 0.009}}


def boomall_tab(st):
    """BOOM-ALL on the Boom tab: day by day, what it shorted and bought, and each side's running result."""
    led = st / "state-boomshort" / "boomall" / "ledger"
    days, tot = [], {"shorts": [], "longs": []}
    cum = {"shorts": 0.0, "longs": 0.0}
    ctl = {"shorts": [], "longs": []}
    for f in sorted((led / "days").glob("*.json")):
        rec, stl = _json(f) or {}, _json(led / "settle" / f.name) or {}
        row = {"day": f.stem, "status": rec.get("status") or "error", "reason": rec.get("reason"),
               "picks": len(rec.get("picks") or []), "settled": bool(stl)}
        for side, c in (("shorts", "ctl_short"), ("longs", "ctl_long")):
            nets = [v["net"] for v in (stl.get(side) or {}).values() if v.get("status") == "settled"]
            ctl[side] += [v["net"] for v in (stl.get(c) or {}).values() if v.get("status") == "settled"]
            tot[side] += nets
            cum[side] += stl.get(f"{side}_pnl_usd") or 0.0
            row[side] = [{"symbol": s, "net": (stl.get(side) or {}).get(s, {}).get("net")} for s in rec.get(side) or []]
            if not stl and rec.get("status") == "decided" and rec.get(side):     # today: a live mark before costs
                o, px = session_opens(rec[side], f.stem), latest_prices(set(rec[side]))
                sign = -1 if side == "shorts" else 1
                row[side] = [{"symbol": s, "net": sign * (px[s] / o[s] - 1) if o.get(s) and px.get(s) else None,
                              "live": True} for s in rec[side]]
            row[f"{side}_usd"] = stl.get(f"{side}_pnl_usd") if stl else None
        days.append(row)
    for g in _gap_days([d["day"] for d in days]):
        days.append({"day": g, "status": "missed", "reason": "the morning job did not run", "picks": 0,
                     "settled": False, "shorts": [], "longs": [], "shorts_usd": None, "longs_usd": None})
    days.sort(key=lambda d: d["day"])
    summ = {side: {"trades": len(tot[side]), "target": 100, "pnl_usd": cum[side], "pnl_pct": 100 * cum[side] / 5000.0,
                   "wins": sum(x > 0 for x in tot[side]), "mean": sum(tot[side]) / len(tot[side]) if tot[side] else None,
                   "control_mean": sum(ctl[side]) / len(ctl[side]) if ctl[side] else None} for side in tot}
    choice = _json(Path(__file__).resolve().parents[1] / "research" / "results" / "BOOMALL" / "BOOMALL_choice.json")
    d7 = _json(Path(__file__).resolve().parents[1] / "research" / "results" / "BOOMD7" / "BOOMD7_result.json")
    return {"days": days[::-1], "sides": summ, "choice": choice, "d7": (d7 or {}).get("verdict")}


def crytrend_book(st):
    """CRY-TREND $1,000 ledger book (research/prereg/CRYPTO.md): BTC and ETH held only in an uptrend, next to a
    buy-and-hold twin; judged once, at the end of 2027."""
    s = _json(st / "state-crytrend" / "crytrend" / "summary.json")
    if not s:
        return []
    twin = 100 * (s["twin_usd"] / 1000 - 1)
    held = " and ".join(s["held"]) or "cash only"
    return [_book("CRY-TREND", "CRY-TREND", s["min_round_trips"], s["round_trips"], len(s["held"]), unreal=s["rule_usd"] - 1000,
                  size=1000.0, unit="round trips", first_day=s["first_day"],
                  note=f"Holding {held}. Just holding both coins: {twin:+.2f}%. Judged on {s['judged']}.")]


def crytrendvt_book(st):
    """CRY-TREND-VT $1,000 ledger book (research/prereg/CRYTRENDVT.md): CRY-TREND's signal with each coin sized down
    when it is wild; judged once, at the end of 2027, against CRY-TREND."""
    s = _json(st / "state-crytrendvt" / "crytrendvt" / "summary.json")
    if not s:
        return []
    twin = 100 * (s["twin_usd"] / 1000 - 1)
    held = " and ".join(s["held"]) or "cash only"
    return [_book("CRY-TREND-VT", "CRY-TREND-VT", s["min_round_trips"], s["round_trips"], len(s["held"]), unreal=s["rule_usd"] - 1000,
                  size=1000.0, unit="round trips", first_day=s["first_day"],
                  note=f"Holding {held}, sized by volatility. Just holding both coins: {twin:+.2f}%. Judged on {s['judged']}.")]


def rebal1_book(st):
    """REBAL1 $5,000 ledger book (research/prereg/REBAL1.md, Amendment 1): the month's stock/bond laggard over its last
    five sessions; one trade a month, judged once at 48."""
    s = _json(st / "state-rebal1" / "rebal1" / "summary.json")
    if not s:
        return []
    names = {"SPY": "SPY (US stocks)", "TLT": "TLT (long US government bonds)"}
    p = s.get("next")
    if s["stopped"]:
        note = "Stopped: more than $1,000 below its peak."
    elif p and p["status"] == "picked":
        note = f"{p['month']}: {'holding' if s['open'] else 'buys'} {names[p['asset']]}, close of {p['buy']} to close of {p['sell']}."
    elif p:
        note = f"{p['month']}: missed, the pick wasn't logged in time."
    else:
        note = "Waiting for this month's signal day."
    if s["closed"]:
        note += f" Average trade {100 * s['mean_net']:+.2f}% vs {100 * s['mean_control']:+.2f}% for any five days of the same fund."
    return [_book("REBAL1", "REBAL1", s["verdict_at"], s["closed"], s["open"], realized=s["realized"], unreal=s["unrealized"],
                  size=5000.0, first_day=f"{s['first_month']}-23", note=note)]


def slowmix_book(st):
    """SLOWMIX1 $5,000 ledger book (research/prereg/SLOWMIX1.md, Amendment 1): four funds by 12-month trend plus
    REBAL1's month-end pick, against just holding SPY; judged once at 36 months."""
    s = _json(st / "state-rebal1" / "slowmix" / "summary.json")
    if not s:
        return []
    names = {"SPY": "US stocks", "EFA": "foreign stocks", "TLT": "long US bonds", "GLD": "gold"}
    t, e = s.get("trend"), s.get("month_end")
    if s["stopped"]:
        note = "Stopped: more than 30% below its peak."
    elif not t:
        note = f"Starts at the first close of {s['first_month']}."
    else:
        on = [names[k] for k, v in (t["on"] or {}).items() if v] if t["status"] == "picked" else []
        note = f"{t['month']}: a quarter each in {', '.join(on)}, the rest in T-bills." if on else f"{t['month']}: T-bills only."
        if e and e["month"] == t["month"] and e["status"] == "picked":
            note += f" Last five sessions: all in {names[e['asset']]}."
    if "as_of" in s:
        note += (f" Just holding the S&P 500: {100 * (s['hold_value'] / s['start_usd'] - 1):+.2f}%. "
                 f"Worst fall {100 * s['largest_fall']:.1f}% against {100 * s['hold_largest_fall']:.1f}%.")
    return [_book("SLOWMIX1", "SLOWMIX1", s["verdict_at"], s["months"], int("as_of" in s and not s["stopped"]),
                  realized=s["settled_value"] - s["start_usd"], unreal=s["value"] - s["settled_value"], size=s["start_usd"],
                  unit="months", first_day=f"{s['first_month']}-04", note=note)]


def qqqday_book(st):
    """QQQDAY1 $5,000 ledger book (research/prereg/QQQDAY1.md): day trades QQQ, replayed after each close."""
    s = _json(st / "state-rebal1" / "qqqday" / "summary.json")
    if not s:
        return []
    if s["stopped"]:
        note = f"Stopped: {s['stopped']}."
    elif not s["sessions"]:
        note = f"Day trades QQQ (the Nasdaq-100 fund). First session {s['first_day']}."
    else:
        n = len(s["last"]["trades"])
        note = (f"Day trades QQQ, always out by the close. {s['last']['date']}: {n} trade{'' if n == 1 else 's'}, "
                f"{100 * s['last']['net']:+.2f}%.")
    if s["sessions"]:
        note += f" Just holding QQQ: {100 * s['hold']:+.2f}%, T-bills {100 * s['tbills']:+.2f}%."
    return [_book("QQQDAY1", "QQQDAY1", s["verdict_at"], s["sessions"], 0, realized=s["value"] - s["start_usd"], unreal=0.0,
                  size=s["start_usd"], unit="sessions", first_day=s["first_day"], note=note)]


def fedtlt_book(st):
    """FEDTLT1 $5,000 ledger book (research/prereg/FEDTLT1.md, Amendment 2): long US government bonds for the three sessions
    around each Fed meeting; judged once at 48 trades."""
    s = _json(st / "state-rebal1" / "fedtlt" / "summary.json")
    if not s:
        return []
    p = s.get("next")
    if s["stopped"]:
        note = "Stopped: more than $1,000 below its peak."
    elif not p:
        note = "No later Fed meeting is listed yet."
    elif p["status"] == "waiting":
        note = f"Waiting for the Fed meeting that ends {p['meeting']}."
    elif p["status"] == "missed":
        note = f"Missed the Fed meeting that ends {p['meeting']}: it wasn't logged in time."
    else:
        note = f"{'Holding' if s['open'] else 'Buys'} TLT (long US government bonds), close of {p['buy']} to close of {p['sell']}, around the Fed meeting."
    if s["closed"]:
        note += f" Average trade {100 * s['mean_net']:+.2f}% vs {100 * s['mean_control']:+.2f}% for any three days of the same fund."
    return [_book("FEDTLT1", "FEDTLT1", s["verdict_at"], s["closed"], s["open"], realized=s["realized"], unreal=s["unrealized"],
                  size=5000.0, first_day="2027-01-25", note=note)]


def stack1_book(st):
    """STACK1 $5,000 ledger book (research/prereg/STACK1.md, Amendment 1): the S&P 500 through a 2x fund plus REBAL1's
    month-end pick, against just holding SPY; judged once at 48 months."""
    s = _json(st / "state-rebal1" / "stack1" / "summary.json")
    if not s:
        return []
    names, p = {"SPY": "US stocks", "TLT": "long US bonds"}, s.get("pick")
    if s["stopped"]:
        note = "Stopped: more than 15% behind just holding the S&P 500."
    elif "as_of" not in s:
        note = f"Starts at the close of {s['start']}: half in a fund that moves twice the S&P 500, half in T-bills."
    else:
        note = "Half in a fund that moves twice the S&P 500, half in T-bills."
        if p and p["status"] == "picked":
            note += f" {p['month']}'s month-end pick for the T-bill half: {names[p['asset']]}."
        note += (f" Just holding the S&P 500: {100 * (s['hold_value'] / s['start_usd'] - 1):+.2f}%. "
                 f"Worst fall {100 * s['largest_fall']:.1f}% against {100 * s['hold_largest_fall']:.1f}%.")
    return [_book("STACK1", "STACK1", s["verdict_at"], s["months"], int("as_of" in s and not s["stopped"]),
                  realized=s["settled_value"] - s["start_usd"], unreal=s["value"] - s["settled_value"], size=s["start_usd"],
                  unit="months", first_day=s["start"], note=note)]


def crybasket_books(st):
    """CRY-BIG and CRY-MEME $1,000 ledger books (research/prereg/CRYBASKETS.md): CRY-TREND's rule on five big coins
    and on six meme coins, each next to a buy-and-hold twin; judged once, at the end of 2027."""
    out = []
    for key, name, what in (("crybig", "CRY-BIG", "the five big coins"), ("crymeme", "CRY-MEME", "the six meme coins")):
        s = _json(st / "state-crybaskets" / key / "summary.json")
        if not s:
            continue
        twin = 100 * (s["twin_usd"] / 1000 - 1)
        held = ", ".join(s["held"]) or "cash only"
        out.append(_book(name, name, s["min_round_trips"], s["round_trips"], len(s["held"]), unreal=s["rule_usd"] - 1000,
                         size=1000.0, unit="round trips", first_day=s["first_day"],
                         note=f"Holding {held}. Just holding {what}: {twin:+.2f}%. Judged on {s['judged']}."))
    return out


def newmeme_book(st):
    """CRY-NEWMEME $1,000 paper book (research/prereg/CRYNEWMEME.md): brand-new Solana/Base meme tokens, $25 a trade,
    next to a random-token control; judged at 100 and 300 closed trades."""
    s = _json(st / "state-newmeme" / "newmeme" / "summary.json")
    if not s:
        return []
    f, c = s["arms"]["fresh"], s["arms"]["control"]
    pct = lambda a: "n/a" if a["mean_net"] is None else f"{100 * a['mean_net']:+.1f}%"
    return [_book("CRY-NEWMEME", "CRY-NEWMEME", 100, f["closed"], s["open"], realized=f["pnl_usd"], size=1000.0,
                  note=f"Stopped 24 Dec 2026 (your decision); the record stays. Average trade {pct(f)} vs random "
                       f"tokens {pct(c)}.")]


def pick2bad_book(st):
    """PICK2-BAD $5,000 ledger book (research/prereg/PICK2.md): PICK-MAIN's frozen model buying only on bad-market
    minutes, logged after each close, next to random same-minute buys."""
    s = _json(st / "state-pick2bad" / "pick2bad" / "summary.json")
    if not s or not s.get("days"):
        return [_book("PICK2-BAD", "PICK2-BAD", 30, 0, 0, size=5000.0, first_day="2026-11-16",
                      note="Logged after each close from Mon Nov 16. Buys only on bad-market minutes, so most days have no trade.")]
    ctrl = "" if s.get("mean_ctrl") is None else f" Random buys: {100 * s['mean_ctrl']:+.2f}% a trade."
    mean = "" if s.get("mean_net") is None else f" Mean {100 * s['mean_net']:+.2f}% a trade."
    return [_book("PICK2-BAD", "PICK2-BAD", s["min_trades"], s["trades"], 0, realized=s["book_usd"] - 5000.0,
                  size=5000.0, first_day=s["first_day"],
                  note=f"{s['days_with_trades']} of {s['days']} days traded.{mean}{ctrl} Judged at {s['min_days']} days and {s['min_trades']} trades, or {s['judged']}.")]


def crydayfwd_book(st):
    """CRY-DAY-FWD (research/prereg/CRYDAYFWD.md): the frozen crypto day-trading model replayed month by month;
    each trade is a third of a $1,000 book."""
    s = _json(st / "state-cryday" / "cryday" / "summary.json")
    if not s:
        return [_book("CRY-DAY-FWD", "CRY-DAY-FWD", 50, 0, 0, size=1000.0, first_day="2026-11-15",
                      note="Updated monthly from Binance's archive; the first trades are logged in early December.")]
    x = s["summary"]
    note = f"Updated monthly from Binance's archive; scored through {s['through'][:10]}. Read once at {s['read_at']} trades or the end of 2027."
    if s.get("verdict"):
        note = f"Verdict: {s['verdict']}. " + note
    return [_book("CRY-DAY-FWD", "CRY-DAY-FWD", s["min_trades"], x["trades"], 0, realized=1000 * (x.get("book_total") or 0.0),
                  size=1000.0, first_day=s["first"][:10], note=note)]


def cryslow_books(st):
    """CRY-WIDE and CRY-MOM $1,000 ledger books (research/prereg/CRYSLOW.md), replayed monthly, each next to the
    equal-weight hold of the 30 most traded coins."""
    s = _json(st / "state-cryslow" / "cryslow" / "summary.json")
    out = []
    for name in ("CRY-WIDE", "CRY-MOM"):
        if not s:
            out.append(_book(name, name, None, 0, 0, size=1000.0, unit="days", first_day="2026-11-15",
                             note="Updated monthly from Binance's archive; the first month lands in early December."))
            continue
        b, tw = s["books"][name], s["books"]["TWIN"]
        out.append(_book(name, name, None, b["days"], 0, realized=b["usd"] - 1000, size=1000.0, unit="days",
                         first_day=s["first_day"], note=f"Holding all 30 coins: {100 * (tw['usd'] / 1000 - 1):+.2f}%. "
                         f"Scored through {b['last_day']}; judged on {s['judged']}."))
    return out


def boom1_days(st, today=None):
    """BOOM1's forward record (research/prereg/BOOM1.md) from the 20 picks BOOM-SHORT logs each morning: per finished
    session, how many picks moved 8% from the open (high or low). Trading days with no picks (the morning job did not
    run, or ran too late) are listed as missed, with picks 0, so a gap shows instead of vanishing."""
    led = st / "state-boomshort" / "boomshort" / "ledger"
    today = today or datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    out = []
    files = {f.stem: f for f in (led / "days").glob("*.json")}
    if not files:
        return out
    closed = _closed_days()
    span = pd.bdate_range(min(files), today, inclusive="left")
    for day in [d.strftime("%Y-%m-%d") for d in span if d.strftime("%Y-%m-%d") not in closed] + \
            [k for k in files if k < today and pd.Timestamp(k).weekday() >= 5]:
        f = files.get(day)
        rec = _json(f) or {} if f else {}
        picks = [p["symbol"] for p in rec.get("picks", [])]
        if not picks:
            why = ("the morning job started too late" if rec.get("status") == "missed"
                   else f"no pick list ({rec.get('status') or 'the morning job did not run'})")
            out.append({"day": day, "picks": 0, "hits": 0, "missed": why})
            continue
        f = files[day]
        rg = _safe(day_ranges, picks, f.stem) or {}
        mv = [m for m in (boom_move(rg.get(s)) for s in picks) if m]
        if mv:
            out.append({"day": f.stem, "picks": len(mv), "hits": sum(m["hit"] for m in mv)})
    return sorted(out, key=lambda d: d["day"])


def _gap_days(stems, today=None):
    """Trading days from the first logged day up to yesterday (ET) that have no log file at all."""
    if not stems:
        return []
    today = today or datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    closed, have = _closed_days(), set(stems)
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(min(stems), today, inclusive="left")
            if d.strftime("%Y-%m-%d") not in have and d.strftime("%Y-%m-%d") not in closed]


def _closed_days():
    """NYSE full-day closures (deploy/nyse_holidays.txt, one date per line)."""
    try:
        return {x.strip()[:10] for x in (Path(__file__).resolve().parent.parent / "deploy" / "nyse_holidays.txt")
                .read_text().splitlines() if x.strip() and not x.startswith("#")}
    except OSError:
        return set()


def boom1_book(st, today=None, days=None):
    """BOOM1's card for the Books tab. History: 55% of picks moved 8%, random stocks 3%."""
    days = boom1_days(st, today) if days is None else days
    days = [d for d in days if not d.get("missed")]
    hits, priced = sum(d["hits"] for d in days), sum(d["picks"] for d in days)
    rate = hits / priced if priced else None
    note = (f"{hits} of {priced} picks moved 8%+ from the open ({100 * rate:.0f}%). History 55%, random 3%."
            if priced else "No finished day with picks yet. History 55%, random 3%.")
    return [_book("BOOM1", "BOOM1", None, len(days), 0, unit="days", hits=hits, picks=priced, hit_rate=rate, note=note)]


def boom_day_text(rec):
    """One plain sentence on what BOOM-SHORT decided that morning (it only ever shorts)."""
    st, why = rec.get("status") or "error", rec.get("reason") or ""
    if st == "missed":
        late = "the morning job started too late" if "started" in why else "the decision finished after the open"
        return f"No trade: {late}."
    if st == "too few stocks":
        return "No trade: too few stocks had data."
    if st != "decided":
        return "No trade: the morning job failed."
    if rec.get("shorts"):
        return f"Shorted {', '.join(rec['shorts'])} at the open."
    p = [x for x in rec.get("picks", []) if x.get("d6") is not None]
    if not p:
        return "No trade."
    lo = min(p, key=lambda x: x["d6"])
    return (f"No trade: none of the 20 looked likely enough to fall (most bearish was {lo['symbol']} at "
            f"{lo['d6']:.3f}; a short needs {rec.get('cut', -0.119):.3f} or lower).")


def boom_picks(rec):
    """All 20 BOOM1 picks of a morning, most bearish first: BOOM1's big-move chance, D6's lean (below 0 leans down;
    a short needs the cut or lower), the pre-market facts, and from 2026-11-16 the top inputs behind each score."""
    sh = set(rec.get("shorts", []))
    out = []
    for x in sorted(rec.get("picks", []), key=lambda x: x.get("d6") if x.get("d6") is not None else 0):
        out.append({"symbol": x["symbol"], "boom1": x.get("boom1"), "d6": x.get("d6"), "pm_gap": x.get("pm_gap"),
                    "pre_news": bool(x.get("pre_news")), "pm_dv": x.get("pm_dv"), "shorted": x["symbol"] in sh,
                    "why_move": x.get("why_move"), "why_down": x.get("why_down")})
    return out


def boom_tab(st, boom1):
    """The Boom tab: BOOM1's hit rate and BOOM-SHORT's overall result, day by day, on one page."""
    led = st / "state-boomshort" / "boomshort" / "ledger"
    hits, priced = sum(d["hits"] for d in boom1), sum(d["picks"] for d in boom1)
    days, cum, nets, ctl = [], 0.0, [], []
    for f in sorted((led / "days").glob("*.json")):
        rec, stl = _json(f) or {}, _json(led / "settle" / f.name)
        tr = [v["net"] for v in ((stl or {}).get("trades") or {}).values() if v.get("status") == "settled"]
        cn = [v["net"] for v in ((stl or {}).get("control") or {}).values() if v.get("status") == "settled"]
        pnl = (stl or {}).get("pnl_usd") or 0.0
        cum += pnl
        nets += tr
        ctl += cn
        days.append({"day": f.stem, "status": rec.get("status") or "error", "reason": rec.get("reason"),
                     "text": boom_day_text(rec), "shorts": rec.get("shorts", []), "cut": rec.get("cut"),
                     "picks": boom_picks(rec),
                     "trades": len(tr), "pnl_usd": pnl if stl else None, "cum_pct": 100 * cum / 5000.0,
                     "mean": sum(tr) / len(tr) if tr else None, "control_mean": sum(cn) / len(cn) if cn else None})
    for g in _gap_days([d["day"] for d in days]):
        days.append({"day": g, "status": "missed", "reason": "no log", "text": "No trade: the morning job did not run.",
                     "shorts": [], "cut": None, "picks": [], "trades": 0, "pnl_usd": None, "cum_pct": None,
                     "mean": None, "control_mean": None})
    days.sort(key=lambda d: d["day"])
    for d in days[-5:]:              # the last 5 mornings: how far each pick went from the open
        if d["picks"]:
            rg = _safe(day_ranges, [p["symbol"] for p in d["picks"]], d["day"]) or {}
            for p in d["picks"]:
                p["move"] = boom_move(rg.get(p["symbol"]))
    return {"boom1": {"days": boom1, "hits": hits, "picks": priced, "hit_rate": hits / priced if priced else None,
                      "history": 0.55, "random": 0.03},
            "short": {"days": days[::-1], "size": 5000.0, "pnl_usd": cum, "pnl_pct": 100 * cum / 5000.0,
                      "trades": len(nets), "target": 100, "wins": sum(x > 0 for x in nets),
                      "mean": sum(nets) / len(nets) if nets else None, "control_mean": sum(ctl) / len(ctl) if ctl else None,
                      "missed": sum(d["status"] != "decided" for d in days)}}


def day_ranges(symbols, day):
    """{symbol: (open, high, low)} of one session from SIP daily bars, adjustment=raw (one day, so no split basis
    issue), ending at now - 16 minutes (today's bar is the session so far)."""
    end = min(datetime.now(timezone.utc) - timedelta(minutes=16),
              datetime.fromisoformat(f"{day}T23:59:00+00:00")).strftime("%Y-%m-%dT%H:%M:%SZ")
    out, syms = {}, sorted(symbols)
    for i in range(0, len(syms), 100):
        j = alpaca_get("/stocks/bars", {"symbols": ",".join(syms[i:i + 100]), "timeframe": "1Day", "start": day,
                                        "end": end, "feed": "sip", "adjustment": "raw", "limit": 10000}) or {}
        for sym, bars in (j.get("bars") or {}).items():
            b = [x for x in bars if x["t"][:10] == day]
            if b:
                out[sym] = (b[0]["o"], b[0]["h"], b[0]["l"])
    return out


def boom_move(rng, size=0.08):
    """BOOM1's label (research/prereg/BOOM1.md): high or low at least 8% from the open. (up, down, hit) or None."""
    if not rng or not rng[0]:
        return None
    o, h, lo = rng
    up, dn = h / o - 1, lo / o - 1
    return {"up": up, "down": dn, "hit": bool(up >= size or dn <= -size)}


def boomshort_days(st, n=5):
    """BOOM-SHORT's last n logged mornings for the Live tab: the 20 picks with their BOOM1 and D6 scores, which were
    shorted (and the random control), each settled trade's result, and while a day is open, each short's move since
    the previous close at the latest price (a mark only, before costs; the ledger settles from the first open)."""
    led = st / "state-boomshort" / "boomshort" / "ledger"
    out = []
    for f in sorted((led / "days").glob("*.json"))[-n:][::-1]:
        rec = _json(f) or {}
        stl = _json(led / "settle" / f.name) or {}
        res = {**stl.get("control", {}), **stl.get("trades", {})}
        sh, ctl = rec.get("shorts", []), rec.get("control", [])
        picks = [{"symbol": p["symbol"], "boom1": p.get("boom1"), "d6": p.get("d6"), "pm_gap": p.get("pm_gap"),
                  "prev_c": p.get("prev_c"), "role": "short" if p["symbol"] in sh else "control" if p["symbol"] in ctl else None,
                  "result": res.get(p["symbol"])} for p in sorted(rec.get("picks", []), key=lambda x: x.get("d6") or 0)]
        out.append({"day": f.stem, "status": rec.get("status"), "reason": rec.get("reason"),
                    "decided_at": rec.get("decided_at"), "universe": rec.get("universe"), "settled": bool(stl),
                    "blocked": rec.get("blocked_not_etb", []), "picks": picks, "book_mean": stl.get("book_mean"),
                    "control_mean": stl.get("control_mean"), "pnl_usd": stl.get("pnl_usd")})
    for d in out:      # BOOM1: did each of the 20 picks move 8% from the open (high or low)?
        if d["picks"]:
            rg = _safe(day_ranges, [p["symbol"] for p in d["picks"]], d["day"]) or {}
            for p in d["picks"]:
                p["move"] = boom_move(rg.get(p["symbol"]))
            mv = [p["move"] for p in d["picks"] if p["move"]]
            d["boom1_hits"], d["boom1_priced"] = sum(m["hit"] for m in mv), len(mv)
    live = [p for d in out if not d["settled"] for p in d["picks"] if p["role"]]
    px = latest_prices({p["symbol"] for p in live}) if live else {}
    for p in live:
        p["last_price"] = px.get(p["symbol"])
    return out


LOOPS = [("AUTO1", "auto1", "NX3's events, buys only"), ("AUTO2", "auto2", "NX3-HI"), ("AUTO3", "auto3", "Ensemble"),
         ("AUTO4", "auto4", "LightGBM"), ("AUTO5", "auto5", "NX3-HI, strict keep rule"),
         ("AUTO6", "auto6", "Ensemble, strict keep rule"), ("AUTO7", "auto7", "LightGBM, strict keep rule"),
         ("AUTO5C", "auto5c", "Control: LightGBM on shuffled outcomes")]
LOOP_MAX = 200


def loops(st):
    """The self-improving loops (research/prereg/AUTO1.md, AUTO2.md): tries so far, starting and best kept score
    (Sharpe after costs, 2020-2022) and the last few tries, from each loop's own branch."""
    out = []
    for name, branch, start in LOOPS:
        rows = _jsonl(st / branch / "research" / "results" / name / "trials.jsonl") or []
        kept = [r for r in rows if r.get("kept") and r.get("score") is not None]
        out.append({"name": name, "branch": branch, "start_from": start, "trials": len(rows), "max": LOOP_MAX,
                    "start_score": kept[0]["score"] if kept else None,
                    "best_score": max((r["score"] for r in kept), default=None),
                    "kept": max(len(kept) - 1, 0),
                    "last": [{"n": r.get("n"), "idea": (r.get("idea") or "")[:160], "score": r.get("score"),
                              "kept": bool(r.get("kept")), "verdict": r.get("verdict"),
                              "error": (r.get("error") or "")[:120] or None,
                              "time": r.get("time")} for r in rows[-5:]][::-1]})
    return out


def _stale(p):
    """A DAY1 position whose entry price was an IEX print from an earlier day (bug fixed 2026-11-28)."""
    try:
        return bool(p.get("entry_t")) and \
            pd.Timestamp(p["entry_t"]).tz_convert("America/New_York").date().isoformat() != p.get("date")
    except (ValueError, TypeError):
        return False


def day1_book(st):
    """DAY1, the all-day $1,000 bot (research/prereg/DAY1.md): the last logged day's equity and its twin's, less
    every trade entered on a stale IEX print (excluded by the 2026-11-28 bug fix; the ledger itself is unchanged)."""
    days = sorted((st / "state-day1" / "day1" / "ledger" / "days").glob("*.json"))
    last = _json(days[-1]) if days else None
    if not last:
        return []
    allc = [x for f in days for x in (_json(f) or {}).get("closed", [])]
    bad_open = [p for p in last.get("open", []) if p.get("role") in ("bot", "twin") and _stale(p)]
    px = latest_prices({p["symbol"] for p in bad_open}) if bad_open else {}
    fix = {"bot": 0.0, "twin": 0.0}
    for x in allc:
        if x.get("role") in fix and _stale(x) and not str(x.get("exit_why", "")).startswith("excluded"):
            fix[x["role"]] -= x.get("pnl") or 0.0
    for p in bad_open:
        if px.get(p["symbol"]):
            fix[p["role"]] -= p["usd"] * (px[p["symbol"]] / p["entry"] - 1)
    closed = sum(1 for x in allc if x.get("role") == "bot" and not _stale(x))
    excl = sum(1 for x in allc if x.get("role") == "bot" and _stale(x))
    open_n = sum(1 for x in last.get("open", []) if x.get("role") == "bot" and not _stale(x))
    return [_book("DAY1", "DAY1", 100, closed, open_n, realized=last["equity"] + fix["bot"] - 1000.0, size=1000.0,
                  account="EL-DAY1", unit="trades",
                  twin_pnl_pct=(last["twin_equity"] + fix["twin"] - 1000.0) / 10.0, days=len(days),
                  excluded=excl)]


def nx1_book(st):
    b = _json(st / "state-nx1" / "nx1" / "books.json") or {}
    led = _jsonl(st / "state-nx1" / "nx1" / "ledger.jsonl")
    p = b.get("picks", {})
    cl = p.get("closed", [])
    return [_book("NX1", "NX1", 60, len({x["date"] for x in led if x.get("kind") == "nx1_night"}), len(p.get("pos", [])),
                  realized=sum(x.get("pnl") or 0 for x in cl), size=5000.0, unit="trading days",
                  trades_closed=len(cl))]


def paper_books(st):
    days = sorted((st / "state" / "paper" / "days").glob("*.json"))
    b = (_json(days[-1]) or {}).get("book", {}) if days else {}
    out = []
    for idea in ("P1", "P2"):
        cl = [x for x in b.get("closed", []) if x.get("idea") == idea]
        op = [x for x in b.get("open", []) if x.get("idea") == idea]
        un = sum((x.get("notional") or 0) * ((x["last_price"] / x["entry_price"] - 1) * (1 if x.get("side") == "long" else -1))
                 for x in op if x.get("last_price") and x.get("entry_price"))
        out.append(_book(idea, idea, 100, len(cl), len(op), realized=sum(x.get("pnl") or 0 for x in cl), unreal=un,
                         size=None, account="EL-P1P2", checks="early checks at 50 and 75 trades",
                         positions=[{"symbol": x["symbol"], "side": x.get("side"), "entry": x.get("entry_price"),
                                     "last": x.get("last_price"), "stop": x.get("stop_price")} for x in op]))
    # P2-OWN (research/prereg/P2OWN.md): P2's signals with their own slots, ledger only
    last = _json(days[-1]) or {} if days else {}
    ob, oc = last.get("p2own_book") or {}, last.get("p2own_control_book") or {}
    cl, op = ob.get("closed", []), ob.get("open", [])
    un = sum((x.get("notional") or 0) * (x["last_price"] / x["entry_price"] - 1)
             for x in op if x.get("last_price") and x.get("entry_price"))
    ccl = oc.get("closed", [])
    mean = lambda xs: sum((x.get("pnl") or 0) / x["notional"] for x in xs if x.get("notional")) / len(xs) if xs else None
    m, mc = mean(cl), mean(ccl)
    note = "Ledger only, from 2026-12-01. Judged at 60 trading days and 30 closed trades (rule 20)."
    if m is not None:
        note += f" Mean {m * 100:+.2f}% a trade" + (f"; random control {mc * 100:+.2f}%." if mc is not None else ".")
    out.append(_book("P2-OWN", "P2-OWN", 30, len(cl), len(op), realized=sum(x.get("pnl") or 0 for x in cl), unreal=un,
                     size=None, note=note,
                     positions=[{"symbol": x["symbol"], "side": x.get("side"), "entry": x.get("entry_price"),
                                 "last": x.get("last_price"), "stop": x.get("stop_price")} for x in op]))
    # P1-ALL (research/prereg/P1ALL.md): P1's shorts without the position limits, ledger only
    ab, ac = last.get("p1all_book") or {}, last.get("p1all_control_book") or {}
    cl, op = ab.get("closed", []), ab.get("open", [])
    un = sum((x.get("notional") or 0) * (1 - x["last_price"] / x["entry_price"])
             for x in op if x.get("last_price") and x.get("entry_price"))
    m, mc = mean(cl), mean(ac.get("closed", []))
    note = "P1's shorts with no limit on positions, $100 each, ledger only, from Jan 2027. Judged on the first 100 trades by signal date."
    if m is not None:
        note += f" Mean {m * 100:+.2f}% a trade" + (f"; random control {mc * 100:+.2f}%." if mc is not None else ".")
    out.append(_book("P1-ALL", "P1-ALL", 100, len(cl), len(op), realized=sum(x.get("pnl") or 0 for x in cl), unreal=un,
                     size=None, note=note,
                     positions=[{"symbol": x["symbol"], "side": x.get("side"), "entry": x.get("entry_price"),
                                 "last": x.get("last_price"), "stop": x.get("stop_price")} for x in op]))
    return out


def watch_books(st):
    out = []
    for name, idea, br, path, target in WATCH:
        j = _json(st / br / path) or {}
        for nm in (name, name + "-coin"):
            b = j.get("books", {}).get(nm)
            if b is None:
                continue
            pos = b.get("pos", {})
            un = sum(p.get("side", 1) * p["qty"] * (p["last"] - p["entry"]) for p in pos.values() if p.get("last"))
            out.append(_book(nm, idea, target, len(b.get("trips", [])), len(pos),
                             realized=sum(t.get("net") or 0 for t in b.get("trips", [])), unreal=un,
                             size=b.get("start"), control=nm.endswith("-coin"),
                             note=JAN_NOTE if nm.startswith("SCOUT-MAIN") else "also needs 4 weeks and to beat its frozen copy"))
    return out


def ai_books(st):
    out = []
    for name, idea, br, path, key in AI:
        b = (_json(st / br / path) or {}).get("books", {}).get(key)
        if b is None:
            continue
        out.append(_book(name, idea, None, len(b.get("trips") or []), len(b.get("pos") or {}),
                         realized=sum(t.get("pnl") or 0 for t in b.get("trips") or []), size=None,
                         note="AI trader thread's book"))
    return out


def log_books(st):
    """Books that log picks on a schedule (weekly or monthly) and are judged later from those logs."""
    out = []
    led = _jsonl(st / "state" / "longterm" / "ledger.jsonl")
    for kind, idea in (("M3_picks", "M3"), ("M4_picks", "M4"), ("M8_picks", "M6"), ("META3_picks", "META3"),
                       ("M10_watch", "M10"), ("P3_watch", "P3")):
        n = sum(1 for x in led if x.get("kind") == kind)
        last = max((x["date"] for x in led if x.get("kind") == kind), default=None)
        out.append(_book(idea, idea, None, n, None, unit="logged rebalances", last_log=last))
    p4 = _jsonl(st / "state" / "p4" / "ledger.jsonl")
    sig = sum(len((_json(st / "state" / "p4" / x["file"]) or {}).get("signals", [])) for x in p4 if x.get("file"))
    out.append(_book("P4", "P4", None, sig, None, unit="signals", account="EL-P4"))
    k = _jsonl(st / "state-kronos" / "kronos" / "ledger.jsonl")
    out.append(_book("K3", "K3", None, len(k), None, unit="weekly logs"))
    sp = _jsonl(st / "state" / "sp1" / "ledger.jsonl")
    cand = [_json(st / "state" / "sp1" / x["file"]) or {} for x in sp if x.get("kind") == "SP1_candidate"]
    ent = [x for x in sp if x.get("kind") == "SP1_entry"]
    n = sum(1 for c in cand if c.get("candidate"))
    out.append(_book("SP1", "SP1", None, 0, len(ent), unit="closed trades (1-year holds)", candidates=n,
                     note=f"log only: {n} new spin-off filers seen since 2025-10-01; each is bought on its 22nd "
                          "trading session and held 250; judged later"))
    return out


def tasty_row(st):
    """The tastytrade SANDBOX account (tracks/news/tasty_sandbox.py): NX3-HI's buys, fake money. Read from the
    logged orders, since the dashboard job has no tastytrade secrets."""
    days = [_json(f) or {} for f in sorted((st / "state-nx3" / "nx3" / "nx3" / "tasty").glob("*.json"))]
    ent = [r for d in days for r in d.get("orders", []) if r.get("kind") == "entry" and "body" in r]
    if not days:
        return {"name": "tastytrade sandbox (NX3-HI buys)", "status": "no orders logged yet"}
    sent = [r for r in ent if r.get("http", 999) < 300]
    filled = [r for r in sent if (r.get("tasty") or {}).get("filled_qty")]
    refused = [r for r in ent if r.get("http", 0) >= 300 or (r.get("dry") or {}).get("http", 0) >= 300]
    gap = [100 * (r["tasty"]["fill_price"] / float(r["entry_iex"]) - 1) for r in filled
           if r["tasty"].get("fill_price") and r.get("entry_iex")]
    last = days[-1]
    note = (f"{len(days)} days, {len(sent)} buys sent, {len(filled)} filled, {len(refused)} refused"
            + (f", fill vs scorer price {sum(gap) / len(gap):+.2f}% on average" if gap else ""))
    return {"name": "tastytrade sandbox (NX3-HI buys)", "status": note,
            "positions": [{"symbol": r["symbol"], "qty": r["body"]["legs"][0]["quantity"], "side": "buy, fill vs scorer price",
                           "pl_pct": 0.0 if not (r.get("tasty") or {}).get("fill_price") else
                           100 * (r["tasty"]["fill_price"] / float(r["entry_iex"]) - 1)}
                          for r in last.get("orders", []) if r.get("kind") == "entry" and "body" in r]}


def adaptive_status(st):
    led = _jsonl(st / "state" / "adaptive" / "ledger.jsonl")
    if not led:
        return None
    last = _json(st / "state" / "adaptive" / led[-1]["file"]) or {}
    return {"last_night": led[-1]["date"], "send": last.get("send"),
            "skipped": {k: sum(1 for o in v.get("orders", []) if o.get("kind") == "skip")
                        for k, v in last.get("strategies", {}).items()}}


# ---------- accounts and jobs ----------

def account_rows(get=requests.get):
    rows = []
    for name in A.ACCOUNTS:
        if name == "EL-DATA":
            continue
        h = A.headers(name)
        if h is None:
            rows.append({"name": name, "status": "secrets not set"})
            continue
        try:
            a = get(f"{TRADE}/account", headers=h, timeout=30).json()
            ph = get(f"{TRADE}/account/portfolio/history", params={"period": "1A", "timeframe": "1D"},
                     headers=h, timeout=30).json()
            pos = get(f"{TRADE}/positions", headers=h, timeout=30).json()
            eq = [x for x in (ph.get("equity") or []) if x]
            base = ph.get("base_value") or (eq[0] if eq else None)
            rows.append({"name": name, "status": a.get("status"), "equity": float(a.get("equity", 0)),
                         "last_equity": float(a.get("last_equity", 0)), "base": base,
                         "pnl_pct": 100 * (float(a["equity"]) / base - 1) if base else None,
                         "positions": [{"symbol": p["symbol"], "qty": p["qty"], "side": p.get("side"),
                                        "entry": float(p["avg_entry_price"]), "last": float(p["current_price"]),
                                        "pl_pct": 100 * float(p["unrealized_plpc"])} for p in pos]})
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            rows.append({"name": name, "status": f"no answer ({type(e).__name__})"})
    return rows


def job_rows(repo, token, get=requests.get):
    if not token:
        return []
    try:
        r = get(f"https://api.github.com/repos/{repo}/actions/runs", params={"per_page": 100},
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}, timeout=30)
        runs = r.json().get("workflow_runs", [])
    except (requests.RequestException, ValueError):
        return []
    seen, out = set(), []
    for x in runs:
        if x["name"] in seen or x.get("event") not in ("schedule", "workflow_dispatch"):
            continue
        seen.add(x["name"])
        out.append({"name": x["name"], "status": x["status"], "conclusion": x.get("conclusion"),
                    "at": x["created_at"], "event": x["event"]})
    return sorted(out, key=lambda x: x["name"])


def workflow_timeouts(repo_root):
    """Each workflow file's longest job time limit in minutes, keyed by its path (the Progress tab's 100%)."""
    out = {}
    for f in sorted(Path(repo_root, ".github", "workflows").glob("*.yml")):
        m = [int(x) for x in re.findall(r"^\s*timeout-minutes:\s*(\d+)", f.read_text(), re.MULTILINE)]
        if m:
            out[f".github/workflows/{f.name}"] = max(m)
    return out


# ---------- NX3 days ----------

def alpaca_get(path, params):
    h = A.headers("EL-DATA")
    if h is None:
        return None
    try:
        r = requests.get(f"{DATA}{path}", params=params, headers=h, timeout=30)
        return r.json() if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def session_opens(symbols, day):
    """{symbol: price of the first regular-session minute (9:30 ET, raw SIP)} for one day; the night session's trades
    are left out on purpose (Nasdaq Night Session from 2026-12-06)."""
    t0 = pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC")
    end = min(t0 + pd.Timedelta(minutes=5), pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16))
    out, syms = {}, sorted(symbols)
    if end <= t0:
        return out
    for i in range(0, len(syms), 100):
        j = alpaca_get("/stocks/bars", {"symbols": ",".join(syms[i:i + 100]), "timeframe": "1Min", "feed": "sip",
                                        "adjustment": "raw", "start": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000}) or {}
        for sym, bars in (j.get("bars") or {}).items():
            if bars:
                out[sym] = bars[0]["o"]
    return out


def sip_last(symbols):
    """{symbol: close of its last raw SIP minute bar today from 04:00 ET} (16 minutes delayed). Unlike latest_prices it
    sees the pre-market, where IEX has no trades before 8:00 and the daily bar is still the previous close."""
    now = pd.Timestamp.now(tz="America/New_York")
    t0 = now.normalize() + pd.Timedelta(hours=4)
    end = now - pd.Timedelta(minutes=16)
    out, syms = {}, sorted(symbols)
    if end <= t0:
        return out
    for i in range(0, len(syms), 100):
        token = None
        while True:
            p = {"symbols": ",".join(syms[i:i + 100]), "timeframe": "1Min", "feed": "sip", "adjustment": "raw",
                 "start": t0.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "end": end.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 10000,
                 **({"page_token": token} if token else {})}
            j = alpaca_get("/stocks/bars", p) or {}
            for sym, bars in (j.get("bars") or {}).items():
                if bars:
                    out[sym] = bars[-1]["c"]
            token = j.get("next_page_token")
            if not token:
                break
    return out


def instant_prices(symbols):
    """INSTANT's marks: the last SIP minute today, else the latest price."""
    out = sip_last(symbols)
    rest = set(symbols) - set(out)
    return out | (latest_prices(rest) if rest else {})


def daily_closes(symbols, start, end, adjustment):
    """{symbol: {date: close}} from SIP daily bars with the adjustment given."""
    out, token = {}, None
    while symbols:
        p = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start, "end": end, "feed": "sip",
             "adjustment": adjustment, "limit": 10000, **({"page_token": token} if token else {})}
        j = alpaca_get("/stocks/bars", p)
        if not j:
            break
        for s, bars in (j.get("bars") or {}).items():
            out.setdefault(s, {}).update({b["t"][:10]: b["c"] for b in bars})
        token = j.get("next_page_token")
        if not token:
            break
    return out


def daily_bars(symbols, start):
    """{symbol: DataFrame(o, c) by session} from SIP all-adjusted daily bars, start to now - 16 minutes, and the
    sessions SPY traded (the finished-session calendar). Symbols go 100 to a request."""
    end = (datetime.now(timezone.utc) - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    syms, rows = sorted(set(symbols) | {"SPY"}), {}
    for i in range(0, len(syms), 100):
        token = None
        while True:
            p = {"symbols": ",".join(syms[i:i + 100]), "timeframe": "1Day", "start": start, "end": end, "feed": "sip",
                 "adjustment": "all", "limit": 10000, **({"page_token": token} if token else {})}
            j = alpaca_get("/stocks/bars", p)
            if not j:
                break
            for sym, bars in (j.get("bars") or {}).items():
                rows.setdefault(sym, []).extend(b for b in bars if b.get("v"))
            token = j.get("next_page_token")
            if not token:
                break
    frames = {sym: pd.DataFrame([{"t": pd.Timestamp(b["t"][:10]), "o": b["o"], "c": b["c"]} for b in bs])
              .drop_duplicates("t").set_index("t").sort_index() for sym, bs in rows.items() if bs}
    today = pd.Timestamp(datetime.now(ET).date())
    cal = [d for d in frames.get("SPY", pd.DataFrame(index=[])).index
           if d < today or datetime.now(ET).hour >= 17]           # today's session counts once it has closed
    return frames, cal


def _safe(fn, *a):
    """A section that fails (a network error, a log it can't read yet) shows nothing instead of stopping the
    whole summary; the error goes to the job log."""
    try:
        return fn(*a)
    except Exception as e:          # noqa: BLE001
        print(f"::warning::{fn.__name__} failed: {type(e).__name__}: {e}")
        return []


def fwd_books(st):
    """The forward near-miss books (FWD1 R1, NX2 and L1 cells, FWD2 I1F and A1F) and COMBO1, scored from their logs
    by paper.fwd_eval: closed trades toward the rule-20 minimum and the running picks-minus-control return."""
    recs = F.records(st / "state", st / "state-nx1")
    start = min((r.get("as_of") or r.get("filed") or "2026-10-23" for _, r in recs), default=None)
    if start is None:
        return []
    bars, cal = daily_bars(F.symbols(recs), (pd.Timestamp(start) - pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
    out = []
    for b in F.evaluate(st / "state", bars, cal, st / "state-nx1"):
        name = b["book"]
        note = ("mix of the near-miss books, judged after 60 trading days with 2+ books open" if name == "COMBO1"
                else "picks minus same-day random picks, after costs; judged at 60 trading days and 30 closed trades")
        extra = {k: b[k] for k in ("t_nw", "own_mean", "mean_without_best") if b.get(k) is not None}
        out.append(_book(f"{name} forward", name.split("-")[0], 30 if name != "COMBO1" else 60, b["closed_trades"]
                         if name != "COMBO1" else b["days"], None, unit="trades" if name != "COMBO1" else "days",
                         note=note, edge_pct=100 * b["cum"], **extra))
    return out


def skipped_moves(day, nxt, rows):
    """Next-close move of each decided stock from its price at decision, in the trade's direction if one was
    taken, else long: raw close on the day times the all-adjusted change to the next close (a split overnight
    stays right)."""
    syms = sorted({r["symbol"] for r in rows if r.get("entry_iex")})
    if not syms:
        return {}
    raw = daily_closes(syms, day, nxt, "raw")
    adj = daily_closes(syms, day, nxt, "all")
    out = {}
    for r in rows:
        s = r["symbol"]
        try:
            c0r, c0a, c1a = raw[s][day], adj[s][day], adj[s][nxt]
        except KeyError:
            continue
        out[s] = c0r * (c1a / c0a) / r["entry_iex"] - 1
    return out


def latest_prices(symbols):
    if not symbols:
        return {}
    out, syms, old = {}, sorted(symbols), []
    today = datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).date().isoformat()
    for i in range(0, len(syms), 200):
        j = alpaca_get("/stocks/trades/latest", {"symbols": ",".join(syms[i:i + 200]), "feed": "iex"}) or {}
        for s, t in (j.get("trades") or {}).items():
            out[s] = t.get("p")
            try:
                fresh = pd.Timestamp(t.get("t")).tz_convert("America/New_York").date().isoformat() == today
            except (ValueError, TypeError):
                fresh = False
            if not fresh:
                old.append(s)
    # a thin stock's latest IEX print can be from hours or days ago (AIOK on 2026-11-27: IEX 5.12, closed 4.52):
    # for those, and on days the market is shut, use the last SIP daily close (16 minutes delayed in session)
    stale = sorted(set(old) | (set(syms) - set(out)))
    if stale:
        end = (datetime.now(timezone.utc) - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
        start = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%d")
        for i in range(0, len(stale), 100):
            for s, c in daily_closes(stale[i:i + 100], start, end, "raw").items():
                if c:
                    out[s] = c[max(c)]
    return out


def nx3_days(st, cache):
    """The last NX3_DAYS sessions (decisions folder per day), newest first. A settled day's moves are computed
    once and kept in <cache>/nx3_moves_<day>.json."""
    root = st / "state-nx3" / "nx3"
    dirs = sorted([p for p in (root / "days").glob("*") if p.is_dir()])[-NX3_DAYS:]
    out = []
    for i, d in enumerate(dirs):
        day = d.name
        rows = [r for r in _jsonl(d / "decisions.jsonl") if r.get("status") == "decided"]
        allrows = _jsonl(d / "decisions.jsonl")
        settled = _json(root / "nx3" / "settled" / f"{day}.json")
        rec = _json(root / "nx3" / "days" / f"{day}.json") or {}
        res = {}
        if settled:
            for t in settled.get("trades", []):
                res[(t["symbol"], t["role"])] = {"net": t.get("net"), "entry": t.get("entry"), "exit": t.get("exit_ac"),
                                                 "ret": t.get("ret")}
        moves = None
        if settled:
            f = Path(cache) / f"nx3_moves_{day}.json"
            moves = _json(f)
            if moves is None:
                nxt = settled_next(dirs, i, settled)
                moves = skipped_moves(day, nxt, rows) if nxt else {}
                if moves:
                    Path(cache).mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(_clean(moves)))
        ctrl = {c["symbol"]: c.get("side") for c in rec.get("control", [])}
        arms = arm_picks(root, day, rows)
        ev = []
        stale = {} if settled else stale_entries(day, rows, picked={k for p in arms.values() for k in p})
        for r in rows:
            x = {k: r.get(k) for k in SLIM}
            if r["symbol"] in stale:         # a print from an earlier day is not the price at decision
                x["entry_stale"], x["entry_iex"] = x.get("entry_iex"), stale[r["symbol"]]
            x["arms"] = {a: p[r["symbol"]] for a, p in arms.items() if r["symbol"] in p}
            x["result"] = res.get((r["symbol"], "picks"))
            x["next_move"] = None if moves is None else moves.get(r["symbol"])
            ev.append(x)
        out.append({"day": day, "settled": settled is not None, "excluded": (settled or {}).get("excluded"),
                    "counts": {"seen": len(allrows), "decided": len(rows),
                               "missed": sum(1 for r in allrows if r.get("status") == "missed"),
                               "fired": sum(1 for r in rows if r.get("fired")),
                               "picks": sum(1 for r in rows if r.get("side"))},
                    "pick_minus_control": (settled or {}).get("pick_minus_control"),
                    "control": [{"symbol": s, "side": sd, "result": res.get((s, "control"))} for s, sd in ctrl.items()],
                    "events": ev})
    # every stock on every day shown gets its latest price, next to its price at decision
    px = latest_prices({e["symbol"] for d in out for e in d["events"]})
    for d in out:
        for e in d["events"]:
            e["last_price"] = px.get(e["symbol"])
    return out[::-1]


def stale_entries(day, rows, picked=(), get=None):
    """{symbol: SIP price at decision} for picks whose IEX price was a print from an earlier day (AIOK on
    2026-11-27 showed 8.98, a 2026-11-25 print, while it traded near 5.4). Only for open marks: settled days use
    the ledger's SIP entry."""
    get = get or alpaca_get
    out = {}
    for r in rows:
        t = r.get("entry_iex_t")
        if not (r.get("side") or r.get("fired") or r["symbol"] in picked) or not t or not r.get("decided_at"):
            continue
        try:
            if pd.Timestamp(t).tz_convert("America/New_York").date().isoformat() == day:
                continue
            at = pd.Timestamp(r["decided_at"]).tz_localize("America/New_York").floor("min").tz_convert("UTC")
        except (ValueError, TypeError):
            continue
        j = get("/stocks/bars", {"symbols": r["symbol"], "timeframe": "1Min", "feed": "sip", "adjustment": "raw",
                                 "start": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 1})
        bars = ((j or {}).get("bars") or {}).get(r["symbol"]) or []
        if bars:
            out[r["symbol"]] = float(bars[0]["o"])
    return out


def arm_picks(root, day, rows=()):
    """{arm: {symbol: {side, net}}} for the NXM and NXR books on one day: their picks from nxm/days and, once
    settled, each pick's net result from nxm/settled."""
    rec = _json(root / "nxm" / "days" / f"{day}.json") or {}
    st = _json(root / "nxm" / "settled" / f"{day}.json") or {}
    out = {}
    for a in NX3_ARMS:
        net = {t["symbol"]: t.get("net") for t in st.get("arms", {}).get(a, {}).get("trades", []) if t.get("role") == "picks"}
        out[a] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"])}
                  for p in rec.get("arms", {}).get(a, {}).get("picks", [])}
    if not rec and rows:              # today, before the close writes the books: each arm's picks so far
        out |= _arms_so_far(rows, day)
    xrec = _json(root / "nxmall" / "days" / f"{day}.json") or {}     # each arm's -ALL book (research/prereg/NXMALL.md)
    xst = _json(root / "nxmall" / "settled" / f"{day}.json") or {}
    for a in NX3_ARMS:
        net = {t["symbol"]: t.get("net") for t in xst.get("arms", {}).get(a, {}).get("trades", []) if t.get("role") == "picks"}
        picks = xrec.get("arms", {}).get(a, {}).get("picks", [])
        if not xrec and rows:
            continue                  # filled by _arms_so_far above
        if picks:
            out[f"{a}-ALL"] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"]), "w": p.get("w")} for p in picks}
    al = _json(root / "nx3all" / "days" / f"{day}.json") or {}          # NX3-ALL (research/prereg/NX3ALL.md)
    ast = _json(root / "nx3all" / "settled" / f"{day}.json") or {}
    net = {t["symbol"]: t.get("net") for t in ast.get("trades", []) if t.get("role") == "picks"}
    if al.get("picks"):
        out["ALL"] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"]), "w": p.get("w"),
                                    "w_llm": p.get("w_llm")} for p in al["picks"]}
    elif rows and NX3ALL_FIRST_DAY <= day <= NX3ALL_LAST_DAY:      # today, before the close writes the book: the picks so far from the day's decided events
        live = _nx3all_so_far(rows)
        if live:
            out["ALL"] = live
    for arm, folder in (("HI", "nx3hi"), ("ALLHI", "nx3allhi")):       # NX3-HI and NX3-ALL-HI (confidence >= 1.5)
        rec = _json(root / folder / "days" / f"{day}.json") or {}
        stl = _json(root / folder / "settled" / f"{day}.json") or {}
        net = {t["symbol"]: t.get("net") for t in stl.get("trades", []) if t.get("role") == "picks"}
        if rec.get("picks"):
            out[arm] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"]), "w": p.get("w")} for p in rec["picks"]}
        elif rows and day >= NX3HI_FIRST_DAY:      # today, before the close writes the book: the picks so far
            live = _hi_so_far(rows, arm)
            if live:
                out[arm] = live
    vr = _json(root / "nxvote" / "days" / f"{day}.json") or {}       # NXM-VOTE (research/prereg/NXMVOTE.md)
    if vr.get("picks"):
        vst = _json(root / "nxvote" / "settled" / f"{day}.json") or {}
        net = {t["symbol"]: t.get("net") for t in vst.get("trades", []) if t.get("role") == "picks"}
        out["VOTE"] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"]), "w": p.get("w")} for p in vr["picks"]}
    elif rows and day >= VOTE_FIRST_DAY:      # today, before the close writes the book: from the logged vote scores
        live = _vote_so_far(rows)
        if live:
            out["VOTE"] = live
    er = _json(root / "enshi" / "days" / f"{day}.json") or {}        # ENS-HI (research/prereg/ENSHI.md)
    if er.get("picks"):
        est = _json(root / "enshi" / "settled" / f"{day}.json") or {}
        net = {t["symbol"]: t.get("net") for t in est.get("trades", []) if t.get("role") == "picks"}
        out["ENSHI"] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"])} for p in er["picks"]}
    elif rows and day >= ENSHI_FIRST_DAY:     # today, before the close writes the book: from the logged ENS scores
        live = _enshi_so_far(rows)
        if live:
            out["ENSHI"] = live
    gr = _json(root / "merge1" / "days" / f"{day}.json") or {}       # MERGE1 (research/prereg/MERGE1.md)
    if gr.get("picks"):
        gst = _json(root / "merge1" / "settled" / f"{day}.json") or {}
        net = {t["symbol"]: t.get("net") for t in gst.get("trades", []) if t.get("role") == "picks"}
        out["MERGE1"] = {p["symbol"]: {"side": p.get("side"), "net": net.get(p["symbol"])} for p in gr["picks"]}
    elif rows and day >= MERGE1_FIRST_DAY:    # today, before the close writes the book: from the logged votes
        live = _merge1_so_far(rows)
        if live:
            out["MERGE1"] = live
    allhi = out.get("ALLHI") or {}
    cst = _json(root / "cost1" / "settled" / f"{day}.json") or {}      # COST1: NX3-ALL-HI's kept trades, real spreads
    if cst.get("trades"):
        out["COST1"] = {t["symbol"]: {"side": t.get("side"), "net": t.get("net_m"), "w": t.get("w")}
                        for t in cst["trades"] if t.get("kept")}
    elif allhi and VOTE_FIRST_DAY <= day <= JAN_LAST_DAY:     # before the quotes are read (after settlement): NX3-ALL-HI's picks so far
        out["COST1"] = {k: dict(v, net=None, pending="spread not read yet") for k, v in allhi.items()}
    sst = _json(root / "surv1long" / "settled" / f"{day}.json") or {}  # SURV1-LONG: NX3-ALL-HI, longs held by the model
    if sst.get("trades"):
        out["SURV1"] = {t["symbol"]: {"side": t.get("side"), "net": t.get("net"), "w": t.get("w")} for t in sst["trades"]}
    elif allhi and day >= VOTE_FIRST_DAY:     # held up to 5 closes: open until then
        out["SURV1"] = {k: dict(v, net=None) for k, v in allhi.items()}
    ag = _json(root / "nx3agent" / "days" / f"{day}.json") or {}      # NX3-AGENT: Gemini's TAKE / SKIP / FLIP on each fired event
    if ag.get("events"):
        ast2 = _json(root / "nx3agent" / "settled" / f"{day}.json") or {}
        tnet = {(t["symbol"], t.get("role")): t.get("net") for t in ast2.get("trades", [])}
        picks = {}
        for p in ag["events"]:
            act = p.get("action") or "TAKE"
            if act == "SKIP" or p.get("side") is None:
                continue
            flip = act == "FLIP"
            picks[p["symbol"]] = {"side": -p["side"] if flip else p["side"], "w": p.get("w"), "action": act,
                                  "net": tnet.get((p["symbol"], "flip" if flip else "tree"))}
        out["AGENT"] = picks
    return out


def _hi_so_far(rows, arm):
    """NX3-HI's (3+3 slots) or NX3-ALL-HI's (uncapped, sized) picks from the decisions logged so far, by the same rule as
    tracks/news/nx3hi_live.book / book_all. Sizes are provisional."""
    from tracks.news import nx3hi_live as H
    try:
        cut = float(json.loads(Path("research/results/NX3/nx3_v1_meta.json").read_text())["fire_cut"])
    except (OSError, KeyError, ValueError):
        return {}
    dec = [r for r in rows if r.get("t")]
    picks = (H.book(dec, cut, 0) if arm == "HI" else H.book_all(dec, cut, 0))[0]
    return {p["symbol"]: {"side": p["side"], "net": None, "w": p.get("w"), "live": True} for p in picks}


VOTE_FIRST_DAY = "2026-11-25"
ENSHI_FIRST_DAY = "2026-12-02"


def _enshi_so_far(rows):
    """ENS-HI's picks from the ENS scores logged so far (tracks/news/enshi_live's rule: |score| >= 1.5, the first 3
    longs and 3 shorts in time order, a short only if easy to borrow)."""
    n, out = {1: 0, -1: 0}, {}
    for r in sorted(rows, key=lambda x: (x.get("t") or "", x["symbol"])):
        v = r.get("ens_e")
        if v is None or abs(v) < 1.5:
            continue
        side = 1 if v > 0 else -1
        if n[side] >= 3 or (side < 0 and not r.get("etb")):
            continue
        n[side] += 1
        out[r["symbol"]] = {"side": side, "net": None, "live": True}
    return out


def _merge1_so_far(rows):
    """MERGE1's picks from the votes logged so far (e / NX3's cut and arm_e), by tracks/news/merge1_live's own rule."""
    from tracks.news import merge1_live as G
    try:
        cut = float(json.loads(Path("research/results/NX3/nx3_v1_meta.json").read_text())["fire_cut"])
    except (OSError, KeyError, ValueError):
        return {}
    dec, confs = [], []
    for r in rows:
        v = r.get("arm_e") or {}
        if r.get("t") and r.get("e") is not None and all(a in v and v[a][0] is not None for a in G.VOTERS):
            dec.append(r)
            confs.append([r["e"] / cut] + [v[a][0] / v[a][1] for a in G.VOTERS])
    if not dec:
        return {}
    return {p["symbol"]: {"side": p["side"], "net": None, "live": True} for p in G.picks_of(dec, G.merged(confs))}


def _vote_so_far(rows):
    """NXM-VOTE's picks from the vote scores logged so far (same rule as tracks/news/nxvote_live: |vote| >= 1, a short
    only if easy to borrow, sized by the voters' mean confidence). Sizes are provisional."""
    from tracks.news import nx3_study as S
    picks = []
    for r in sorted(rows, key=lambda x: (x.get("t") or "", x["symbol"])):
        v = r.get("vote_e")
        if v is None or abs(v) < 1:
            continue
        side = 1 if v > 0 else -1
        if side < 0 and not r.get("etb"):
            continue
        picks.append((r["symbol"], side, abs(v)))
    if not picks:
        return {}
    w = S.conf_sizes([c for _, _, c in picks])
    return {sym: {"side": side, "net": None, "w": float(wi), "live": True} for (sym, side, _), wi in zip(picks, w)}


def _arms_so_far(rows, day=""):
    """Each NXM/NXR/NXK arm's capped (3 longs + 3 shorts) and uncapped -ALL picks from the decisions logged so far,
    from the per-arm effects the live job logs (arm_e; same rules as tracks/news/nxm_live.book and book_all: time
    order, a short only if easy to borrow). Provisional until the close writes the books."""
    from tracks.news import nx3_study as S
    from tracks.news import nxm_live as M
    capped, fired = {}, {}
    for r in sorted(rows, key=lambda x: (x.get("t") or "", x["symbol"])):
        for a, (e, cut) in (r.get("arm_e") or {}).items():
            if e is None or not (abs(e) >= cut and abs(e) > 0):
                continue
            side = 1 if e > 0 else -1
            if side < 0 and not r.get("etb"):
                continue
            if day <= M.ALL_LAST:
                fired.setdefault(a, []).append((r["symbol"], side, abs(e) / cut))
            if day > M.LAST.get(a, day):
                continue
            c = capped.setdefault(a, {})
            if sum(1 for v in c.values() if v["side"] == side) < S.PICKS and r["symbol"] not in c:
                c[r["symbol"]] = {"side": side, "net": None, "live": True}
    out = dict(capped)
    for a, p in fired.items():
        w = S.conf_sizes([c for _, _, c in p])
        out[f"{a}-ALL"] = {sym: {"side": side, "net": None, "w": float(wi), "live": True}
                           for (sym, side, _), wi in zip(p, w)}
    return out


def _nx3all_so_far(rows):
    """NX3-ALL's picks from the decisions logged so far (same rule as tracks/news/nx3all_live.book: every fired event,
    a short only if easy to borrow, sized by |e|/cut). Sizes are provisional: the day's total can still be scaled."""
    from tracks.news import nx3_study as S
    try:
        cut = float(json.loads(Path("research/results/NX3/nx3_v1_meta.json").read_text())["fire_cut"])
    except (OSError, KeyError, ValueError):
        return {}
    picks = []
    for r in sorted(rows, key=lambda x: (x.get("t") or "", x["symbol"])):
        e = r.get("e")
        if e is None or not r.get("fired"):
            continue
        side = 1 if e > 0 else -1
        if side < 0 and not r.get("etb"):
            continue
        picks.append((r["symbol"], side, abs(e) / cut))
    if not picks:
        return {}
    w = S.conf_sizes([c for _, _, c in picks])
    return {sym: {"side": side, "net": None, "w": float(wi), "w_llm": None, "live": True}
            for (sym, side, _), wi in zip(picks, w)}


def settled_next(dirs, i, settled):
    """The exit session of a settled day: from its trades (entry_t's next close) or the next logged day."""
    for t in settled.get("trades", []):
        if t.get("days") is not None and t.get("t"):
            return (datetime.fromisoformat(t["t"][:10]) + timedelta(days=int(t["days"]) - 1)).strftime("%Y-%m-%d")
    return dirs[i + 1].name if i + 1 < len(dirs) else None


# ---------- ideas ----------

def ideas(repo_root, books):
    live = {b["idea"] for b in books}
    out = []
    rows = [l for l in (Path(repo_root) / "research" / "IDEAS.md").read_text().splitlines() if l.startswith("| ")]
    now = datetime.now(timezone.utc).date()
    row_ids = {i.strip() for l in rows for i in l.strip().strip("|").split("|")[0].split(",")}
    for l in rows:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if c[0] == "ID" or set(c[0]) <= set("-"):
            continue
        idea_id, outcome = c[0], c[-1]
        prereg = re.findall(r"prereg/([\w-]+)\.md", l)
        ids = [i.strip() for i in idea_id.split(",")]
        base = re.sub(r"-.*", "", ids[0])
        last = last_change(repo_root, ids + [base] + prereg)
        v = [(m.start(), "passed") for m in re.finditer(r"PASS", outcome)] + \
            [(m.start(), "failed") for m in re.finditer(r"FAILED|STOPPED", outcome)]
        if v:
            status = max(v)[1]
        elif not outcome or outcome.startswith("Registered"):
            status = "open"
        else:
            status = "done"     # a finished check with no pass rule (V1-V5) or a stopped book
        # an arm's prefix (NXM in NXM-LGBM) counts only when no row of its own has that id: NX3-EXIT is not live
        # because NX3 is
        is_live = bool(({*ids} | ({base} - (row_ids - set(ids)))) & (LIVE_IDEAS | live))
        if is_live and status != "failed":
            status = "live"
        elif is_live and status == "failed" and ({base} - (row_ids - set(ids))) & LIVE_IDEAS:
            status = "live"     # a near-miss or forward book running after a failed screen (PROTOCOL 19)
        age = (now - datetime.fromisoformat(last).date()).days if last else None
        out.append({"id": idea_id, "track": c[1] if len(c) == 7 else "validation", "registered": c[2] if len(c) == 7 else c[1],
                    "idea": c[3] if len(c) == 7 else c[2], "status": status, "outcome": outcome[:400],
                    "last_change": last, "stalled": status == "open" and age is not None and age > STALE_DAYS,
                    "days_since": age})
    return out


SIM_FILES = {"NXK-KRR": "NX3_fired_trades_KRR.csv", "NXK2-CAT": "NX3_fired_trades_CAT.csv"}   # walk-forward test years, 2019-2025


def history_sim(repo_root, name, book=5000.0, step=5):
    """A switchable history simulation for a shadow book: the model's walk-forward fired trades (net of costs),
    every one taken, sized 5% to 10% of the book by confidence as in NX3-ALL. A picture of the past, not a forecast."""
    f = Path(repo_root) / "research" / "results" / "NX3" / SIM_FILES[name]
    if not f.exists():
        return None
    t = pd.read_csv(f)
    t["net"] = t["net"].clip(-0.5, 0.5)         # one bad price print (-1274%) would swamp the curve
    w = 0.05 + 0.05 * (t["conf"].clip(1.0, 2.0) - 1.0)
    t["w"] = w * w.groupby(t["d"]).transform(lambda x: min(1.0, 1.0 / x.sum()))     # the day's sizes fit the book
    t["pnl"] = book * t["w"] * t["net"]
    day = t.groupby("d")["pnl"].sum().sort_index()
    eq = book + day.cumsum()
    yr = day.groupby(day.index.str[:4]).sum() / book
    return {"label": "History simulation 2019-2025 (walk-forward, after costs, every fired trade, sized by confidence, single trades capped at +-50%)",
            "start": book, "end": float(eq.iloc[-1]), "days": len(day), "trades": len(t),
            "mean_net_per_trade": float(t["net"].mean()), "per_year_pct": {k: float(100 * v) for k, v in yr.items()},
            "curve": [[d, round(float(v), 2)] for d, v in list(eq.items())[::step]]}


def last_change(repo_root, names):
    paths = []
    for n in names:
        for p in (f"research/prereg/{n}.md", f"research/results/{n}"):
            if (Path(repo_root) / p).exists():
                paths.append(p)
    if not paths:
        return None
    r = subprocess.run(["git", "-C", str(repo_root), "log", "-1", "--format=%cs", "--", *paths],
                       capture_output=True, text=True)
    return r.stdout.strip() or None


def lock_tab(repo_root):
    """LOCK1: is the scoring code on main the locked version (core/lock.py)?"""
    from core.lock import status
    return status(repo_root)


def lab_tab(st):
    """OPPS1's nightly summary (lab/run.py writes it on state-lab; research/prereg/OPPS1.md)."""
    return _json(st / "state-lab" / "lab" / "summary.json")


def build(states, out, repo_root=".", repo=None, token=None):
    st = Path(states)
    b1days = _safe(boom1_days, st)
    books = (nx3_books(st) + _safe(fresh_books, st) + _safe(jump_books, st) + _safe(x5_books, st) + _safe(nxe_exl_book, st) + _safe(wire1_books, st) + paper_books(st) + nx1_book(st) + _safe(chrp_book, st) + _safe(day1_book, st) + _safe(boomshort_book, st) + _safe(boomall_books, st) + _safe(crytrend_book, st) + _safe(crytrendvt_book, st) + _safe(rebal1_book, st) + _safe(slowmix_book, st) + _safe(qqqday_book, st) + _safe(fedtlt_book, st) + _safe(stack1_book, st) + _safe(crybasket_books, st) + _safe(newmeme_book, st) + _safe(pick2bad_book, st) + _safe(crydayfwd_book, st) + _safe(cryslow_books, st) + _safe(boom1_book, st, None, b1days) + watch_books(st) + log_books(st) + _safe(fwd_books, st)
             + ai_books(st))
    for b in books:
        if b["name"] in SIM_FILES:
            b["sim"] = _safe(history_sim, repo_root, b["name"])
    nx3 = nx3_days(st, Path(out) / "cache")
    mark_open_nx3(books, nx3)
    res = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "books": books,
           "adaptive": adaptive_status(st), "accounts": account_rows() + [r for r in [_safe(tasty_row, st)] if r], "jobs": job_rows(repo, token),
           "timeouts": workflow_timeouts(repo_root),
           "nx3": nx3, "boomshort": _safe(boomshort_days, st) or [],
           "boom": _safe(boom_tab, st, b1days) or None, "boomall": _safe(boomall_tab, st) or None, "boomsurp": _safe(boomsurp_tab, st) or None, "instant": _safe(instant_feed, st) or [], "boomi": _safe(boomi_feed, st) or [], "ideas": ideas(repo_root, books),
           "loops": _safe(loops, st) or [], "lab": _safe(lab_tab, st), "lock": _safe(lock_tab, repo_root)}
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = Path(out) / "summary.json.tmp"
    tmp.write_text(json.dumps(_clean(res), separators=(",", ":"), default=str))
    tmp.replace(Path(out) / "summary.json")
    print(f"books {len(books)}, ideas {len(res['ideas'])}, nx3 days {len(res['nx3'])}, accounts {len(res['accounts'])}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a.states, a.out, ".", os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN"))


if __name__ == "__main__":
    main()
