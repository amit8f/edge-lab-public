"""OPPS2 loss attribution (research/prereg/OPPS2.md): for NX3's capped book on one day, how much of the result came
from prediction, selection and execution. Descriptive; reads OPPS1's news ledger and NX3's paper order logs only."""
import numpy as np
import pandas as pd

PICKS = 3   # per side, NX3's cap


def _flag(s):
    """True/False from a column of bools with gaps (missing = False), without pandas' downcasting warning."""
    return s.map(lambda v: False if v is None or v is pd.NA or v != v else bool(v)).astype(bool)


def _mean(x):
    x = pd.Series(x, dtype=float).dropna()
    return float(x.mean()) if len(x) else None


def ranked_picks(df):
    """What NX3's cap would hold if it ranked fired events by score instead of first come: the 3 highest e among
    fired longs and the 3 lowest among fired shorts that were easy to borrow."""
    f = df[_flag(df["fired"]) & df["net"].notna()]
    longs = f[f["e"] > 0].sort_values("e", ascending=False).head(PICKS)
    shorts = f[(f["e"] < 0) & (_flag(f["etb"]))].sort_values("e").head(PICKS)
    return pd.concat([longs, shorts])


def spearman(a, b):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    ok = a.notna() & b.notna()
    if ok.sum() < 10:
        return None
    return float(a[ok].rank().corr(b[ok].rank()))


def fills(entry_orders, exit_orders):
    """{symbol: (entry fill, exit fill, side)} from the day's entry orders and the next day's exit orders."""
    out = {}
    for o in entry_orders or []:
        if o.get("kind") != "entry":
            continue
        a, b = o.get("alpaca") or {}, o.get("body") or {}
        px = float(a["filled_avg_price"]) if a.get("filled_avg_price") else None
        out[o["symbol"]] = {"entry_fill": px, "side": -1 if b.get("side") == "sell" else 1,
                            "rejected": None if o.get("http") == 200 else (o.get("message") or f"http {o.get('http')}")}
    for o in exit_orders or []:
        if o.get("kind") == "exit" and o["symbol"] in out:
            a = o.get("alpaca") or {}
            out[o["symbol"]]["exit_fill"] = float(a["filled_avg_price"]) if a.get("filled_avg_price") else None
    return out


def day(df, entry_orders=None, exit_orders=None):
    """One day's attribution for NX3's capped book. `df`: OPPS1 news rows with outcomes."""
    dec = df[df["status"] == "decided"]
    fired = dec[_flag(dec["fired"])]
    picked = dec[dec["picked"].astype(bool)]
    ranked = ranked_picks(dec)
    out = {
        "n": {"decided": int(len(dec)), "fired": int(len(fired)), "picked": int(len(picked)),
              "with_outcome": int(dec["net"].notna().sum())},
        # prediction: does the score order outcomes at all, before any cap?
        "prediction": {
            "ic": spearman(dec["e"], dec["mret"]),
            "fired_hit": _mean((np.sign(fired["e"]) == np.sign(fired["mret"])).where(fired["mret"].notna())),
            "fired_net": _mean(fired["net"]), "below_bar_net": _mean(dec.loc[~dec.index.isin(fired.index), "net"])},
        # selection: what the 3+3 cap did with what fired
        "selection": {"picked_net": _mean(picked["net"]), "all_fired_net": _mean(fired["net"]),
                      "ranked_net": _mean(ranked["net"]),
                      "picked_were_top_ranked": int(len(set(picked["symbol"]) & set(ranked["symbol"]))),
                      "side_full": int((dec["reason"] == "selection: side full").sum())},
        "execution": {"orders": 0, "rejected": [], "entry_slip": None, "exit_slip": None},
    }
    s = out["selection"]
    s["cap_effect"] = None if s["picked_net"] is None or s["all_fired_net"] is None else s["picked_net"] - s["all_fired_net"]
    s["order_effect"] = None if s["picked_net"] is None or s["ranked_net"] is None else s["picked_net"] - s["ranked_net"]
    fx = fills(entry_orders, exit_orders)
    if fx:
        ent, ext = [], []
        p = picked.set_index("symbol")
        for sym, f in fx.items():
            out["execution"]["orders"] += 1
            if f.get("rejected"):
                out["execution"]["rejected"].append({"symbol": sym, "why": f["rejected"][:120]})
                continue
            if sym not in p.index:
                continue
            r = p.loc[sym] if not isinstance(p.loc[sym], pd.DataFrame) else p.loc[sym].iloc[0]
            # positive = the paper fill was better for us than the price the ledger books
            if f.get("entry_fill") and np.isfinite(r.get("entry", np.nan)):
                ent.append(f["side"] * (r["entry"] - f["entry_fill"]) / r["entry"])
            if f.get("exit_fill") and np.isfinite(r.get("exit_ac", np.nan)):
                ext.append(f["side"] * (f["exit_fill"] - r["exit_ac"]) / r["exit_ac"])
        out["execution"]["entry_slip"] = _mean(ent)
        out["execution"]["exit_slip"] = _mean(ext)
        out["execution"]["n_compared"] = len(ent)
    return out


def verdict(a):
    """One plain sentence naming the biggest of the three effects that day (descriptive)."""
    s, p, e = a["selection"], a["prediction"], a["execution"]
    parts = []
    if p["fired_net"] is not None:
        parts.append(("prediction", p["fired_net"], f"everything NX3 fired averaged {100 * p['fired_net']:+.2f}% a trade"))
    if s["order_effect"] is not None:
        parts.append(("selection", s["order_effect"], f"first-come picks vs score-ranked picks {100 * s['order_effect']:+.2f}%"))
    if e["entry_slip"] is not None:
        parts.append(("execution", e["entry_slip"] + (e["exit_slip"] or 0),
                      f"paper fills vs ledger prices {100 * (e['entry_slip'] + (e['exit_slip'] or 0)):+.2f}%"))
    if not parts:
        return "Not enough data for an attribution today."
    worst = min(parts, key=lambda x: x[1])
    return f"Biggest drag: {worst[0]} ({worst[2]})." if worst[1] < 0 else "No step lost money on average today."
