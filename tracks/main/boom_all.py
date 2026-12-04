"""BOOM-ALL forward shadow book (research/prereg/BOOMALL.md, Amendment 1). Ledger only: no orders, $5,000 book.

Runs inside BOOM-SHORT's morning job, right after BOOM-SHORT's own decision is logged (its decision is unchanged),
on the same scored universe: the frozen BOOM1 model's scores of every stock at the previous close with the
pre-open news inputs.
1. Picks: the top ceil(L x n) of the n scored stocks (n >= 100), L from BOOMALL_choice.json (chosen on 2019-2023).
2. Pre-market 1-minute SIP bars give each pick's pre-market gap and dollar volume; the frozen D6 model (BOOM-SHORT's)
   scores each pick.
3. Shorts: the k_short lowest D6 scores among picks Alpaca marks shortable and easy to borrow; longs: the k_long
   highest of the rest; at most MAX_SIDE a side, $500 each. Control: as many of the day's other picks at random,
   same side (shorts drawn from the borrowable ones). Logged before 9:35 ET (kind boomall_day).
After the close each day is settled from 1-minute bars as BOOM-SHORT: entry at the first regular-session bar's open,
exit at the +-8% barrier touched first, else the close; NX3's cost model (borrow on shorts). Kind boomall_settle.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.main import boom1_study as B
from tracks.main import boom2_study as B2
from tracks.main import boom_short as BS
from tracks.news import nx3_study as X

CHOICE = Path("research/results/BOOMALL/BOOMALL_choice.json")
SEED = 20261204
PER_TRADE, BOOK = 500.0, 5000.0
MAX_SIDE = 10


def load_choice(path=CHOICE):
    """{line, k_short, k_long} once the history stages have chosen them; None before."""
    p = Path(path)
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    return c if all(k in c for k in ("line", "k_short", "k_long")) else None


# ---------- pure helpers (tested) ----------

def pick_line(u, line):
    """The day's picks: the top ceil(line x n) of the scored universe by BOOM1 score (none if n < 100)."""
    if len(u) < B.TOP * 5:
        return u.iloc[0:0]
    return u.nlargest(int(np.ceil(line * len(u))), "score").reset_index(drop=True)


def choose(picks, k_short, k_long, short_ok, seed):
    """picks with d6 -> (shorts, longs, ctl_short, ctl_long, blocked)."""
    p = picks.sort_values(["d6", "symbol"])
    ok = p["symbol"].isin(short_ok)
    sh = list(p.loc[ok, "symbol"].head(min(k_short, MAX_SIDE)))
    blocked = sorted(p.loc[~ok, "symbol"].head(min(k_short, MAX_SIDE)))
    rest = p[~p["symbol"].isin(sh)]
    lg = list(rest.sort_values(["d6", "symbol"], ascending=[False, True])["symbol"].head(min(k_long, MAX_SIDE)))
    free = sorted(set(p["symbol"]) - set(sh) - set(lg))
    rng = np.random.default_rng(seed)
    free_s = [s for s in free if s in short_ok]
    cs = sorted(rng.choice(free_s, min(len(sh), len(free_s)), replace=False).tolist()) if sh and free_s else []
    free_l = [s for s in free if s not in cs]
    cl = sorted(rng.choice(free_l, min(len(lg), len(free_l)), replace=False).tolist()) if lg and free_l else []
    return sh, lg, cs, cl, blocked


def long_net(entry, exitp):
    return float(B2.net(np.ones(1), [entry], [exitp], [entry])[0])


# ---------- the day ----------

def decide(root, api, ses, u, prevc, m2, clock, choice=None):
    """u: BOOM-SHORT's scored universe for the day (with 'score' and news inputs)."""
    choice = choice or load_choice()
    led = Ledger(Path(root) / "ledger")
    d = f"{ses['date']:%Y-%m-%d}"
    if choice is None or led.has("boomall_day", d):
        print(f"[boom-all] {d}: {'no history choice yet' if choice is None else 'already decided'}")
        return None
    rec = {"status": "decided", "line": choice["line"], "k_short": choice["k_short"], "k_long": choice["k_long"],
           "universe": int(len(u)), "book": BOOK, "per_trade": PER_TRADE}
    p = pick_line(u, choice["line"]) if u is not None and "score" in u else pd.DataFrame()
    if p.empty:
        rec |= {"status": "too few stocks", "picks": [], "shorts": [], "longs": [], "ctl_short": [], "ctl_long": []}
    else:
        now = clock()
        bars = api.minutes(sorted(p["symbol"]), ses["date"] + pd.Timedelta(hours=4), now - pd.Timedelta(minutes=16))
        pm = pd.DataFrame([BS.premarket(bars.get(s), float(prevc.get(s, np.nan)), float(dv), ses["date"])
                           for s, dv in zip(p["symbol"], p["dv20"])])
        p = pd.concat([p, pm], axis=1)
        p["d6"] = BS.d6_score(m2, p)
        a = api.assets()
        ok = set(a.loc[a["shortable"].fillna(False).astype(bool) & a["easy_to_borrow"].fillna(False).astype(bool),
                       "symbol"])
        sh, lg, cs, cl, blocked = choose(p, choice["k_short"], choice["k_long"], ok, BS.day_seed(ses["date"]) + SEED)
        rec |= {"picks": [{"symbol": r.symbol, "boom1": float(r.score), "d6": float(r.d6), "pm_gap": float(r.pm_gap),
                           "pm_bars": int(r.pm_bars), "prev_c": float(prevc.get(r.symbol, np.nan)),
                           "dv20": float(r.dv20)} for r in p.itertuples()],
                "shorts": sh, "longs": lg, "ctl_short": cs, "ctl_long": cl, "blocked_not_etb": blocked}
    fin = clock()
    rec["finished_at"] = fin.isoformat()
    if fin > ses["date"] + BS.LATEST:
        rec |= {"status": "missed", "reason": "decision finished after 9:35 ET", "shorts": [], "longs": [],
                "ctl_short": [], "ctl_long": []}
    elif fin > ses["open_t"]:
        rec["entry_from"] = fin.ceil("min").isoformat()
    led.write_json("boomall_day", d, f"days/{d}.json", rec)
    print(f"[boom-all] {d}: {rec['status']}, shorts {rec['shorts']}, longs {rec['longs']}")
    return rec


def settle(root, api, cal, now=None):
    led = Ledger(Path(root) / "ledger")
    ses = X.sessions(cal).set_index("date")
    for e in led.entries():
        if e["kind"] != "boomall_day" or led.has("boomall_settle", e["date"]):
            continue
        day = pd.Timestamp(e["date"])
        if day not in ses.index:
            continue
        now = now or BS.now_et()
        if now < ses.loc[day, "close_t"] + pd.Timedelta(minutes=20):
            continue
        rec = json.loads((Path(root) / "ledger" / e["file"]).read_text())
        roles = {r: rec.get(r, []) for r in ("shorts", "longs", "ctl_short", "ctl_long")}
        names = sorted(set(sum(roles.values(), [])))
        info = {x["symbol"]: (x["prev_c"], x["dv20"]) for x in rec.get("picks", []) if x["symbol"] in names}
        o_t, c_t = ses.loc[day, "open_t"], ses.loc[day, "close_t"]
        o_e = max(o_t, pd.Timestamp(rec["entry_from"])) if rec.get("entry_from") else o_t
        res = BS.settle_rows(api.minutes(names, day + pd.Timedelta(hours=4), c_t), info, o_e, c_t) if names else {}
        for s in roles["longs"] + roles["ctl_long"]:
            if res.get(s, {}).get("status") == "settled":
                res[s] = res[s] | {"net": long_net(res[s]["entry"], res[s]["exit"])}
        out = {"entry_from": rec.get("entry_from")}
        for r, syms in roles.items():
            out[r] = {s: res[s] for s in syms if s in res}
        for side, ctl in (("shorts", "ctl_short"), ("longs", "ctl_long")):
            bk = [out[side][s]["net"] for s in out[side] if out[side][s].get("status") == "settled"]
            cn = [out[ctl][s]["net"] for s in out[ctl] if out[ctl][s].get("status") == "settled"]
            out[f"{side}_mean"] = float(np.mean(bk)) if bk else None
            out[f"{side}_minus_control"] = float(np.mean(bk) - np.mean(cn)) if bk and cn else None
            out[f"{side}_pnl_usd"] = float(np.sum(bk) * PER_TRADE) if bk else 0.0
        led.write_json("boomall_settle", e["date"], f"settle/{e['date']}.json", out)
        print(f"[boom-all] settled {e['date']}: shorts {out['shorts_mean']}, longs {out['longs_mean']}")


def report(root):
    led = Ledger(Path(root) / "ledger")
    rows = [json.loads((Path(root) / "ledger" / e["file"]).read_text())
            for e in led.entries() if e["kind"] == "boomall_settle"]
    rep = {}
    for side in ("shorts", "longs"):
        n = sum(len([v for v in r[side].values() if v.get("status") == "settled"]) for r in rows)
        m = np.array([r[f"{side}_mean"] for r in rows if r[f"{side}_mean"] is not None], float)
        c = np.array([r[f"{side}_minus_control"] for r in rows if r[f"{side}_minus_control"] is not None], float)
        rep[side] = {"closed_trades": n, "days": len(m), "book": X.tstat(m), "minus_control": X.tstat(c),
                     "pnl_usd": float(sum(r[f"{side}_pnl_usd"] for r in rows))}
    return rep
