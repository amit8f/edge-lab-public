"""OPPS1 mover census (research/prereg/OPPS1.md): every 8% mover of a day, up and down, how much of the move was
left after it started (reactive view), and what NX3 and BOOM1 knew about it (predictive view, miss labels)."""
import numpy as np
import pandas as pd

from tracks.news import nx1_study as N

SIZE = 0.08
MIN_PRICE = 1.0
DELAYS = (1, 5)


def _flag(s):
    """True/False from a column of bools with gaps (missing = False), without pandas' downcasting warning."""
    return s.map(lambda v: False if v is None or v is pd.NA or v != v else bool(v)).astype(bool)


def tier(price, dv20):
    if price >= 5 and dv20 >= 5e6:
        return "main"
    if 1 <= price < 5 and dv20 >= 1e6:
        return "penny"
    return "thin"


def census(raw, adj, d):
    """Movers on day d from daily bars. `raw`/`adj`: frames with symbol, date, o, h, l, c, v (raw and all-adjusted).
    Returns one row per mover with prev close (raw), 20-day median dollar volume to the previous day, gap, close
    return, high and low against the previous close (all-adjusted), and the move flags."""
    d = pd.Timestamp(d)
    r = raw.sort_values(["symbol", "date"]).copy()
    g = r.groupby("symbol", sort=False)
    r["prev_date"] = g["date"].shift(1)
    r["prev_c"] = g["c"].shift(1)
    r["dv"] = r["c"] * r["v"]
    r["dv20"] = g["dv"].transform(lambda x: x.shift(1).rolling(20, min_periods=5).median())
    r = r[(r["date"] == d) & r["prev_date"].notna()]
    r = r[((d - r["prev_date"]).dt.days <= 15) & (r["prev_c"] >= MIN_PRICE)]   # a gap over 15 days ends a series
    a = adj.sort_values(["symbol", "date"]).copy()
    a["pa"] = a.groupby("symbol", sort=False)["c"].shift(1)
    a["pdate"] = a.groupby("symbol", sort=False)["date"].shift(1)
    a = a[a["date"] == d][["symbol", "o", "h", "l", "c", "pa", "pdate"]]
    m = r[["symbol", "prev_c", "prev_date", "dv20", "v", "c"]].rename(columns={"v": "vol", "c": "close_raw"}) \
        .merge(a, on="symbol", how="inner")
    m = m[(m["pdate"] == m["prev_date"]) & (m["pa"] > 0)]
    out = pd.DataFrame({"symbol": m["symbol"], "prev_c": m["prev_c"], "dv20": m["dv20"].fillna(0.0),
                        "gap": m["o"] / m["pa"] - 1, "ret": m["c"] / m["pa"] - 1, "hi": m["h"] / m["pa"] - 1,
                        "lo": m["l"] / m["pa"] - 1, "vol": m["vol"], "close_raw": m["close_raw"]})
    out["up"] = (out["ret"] >= SIZE) | (out["hi"] >= SIZE)
    out["down"] = (out["ret"] <= -SIZE) | (out["lo"] <= -SIZE)
    out = out[out["up"] | out["down"]].reset_index(drop=True)
    out["tier"] = [tier(p, v) for p, v in zip(out["prev_c"], out["dv20"])]
    return out


def touch(bars, prev_basis):
    """First 8% touch in the regular session from 1-minute bars (t, h, l, c), the price 1 and 5 minutes later and
    the close. `prev_basis` is the previous close on the bars' own (raw) price basis. Direction = first touch."""
    res = {"touch_t": pd.NaT, "dir": None, "touch_px": np.nan, "close_px": np.nan,
           **{f"px_{k}m": np.nan for k in DELAYS}}
    if bars is None or bars.empty or not np.isfinite(prev_basis) or prev_basis <= 0:
        return res
    b = bars.sort_values("t").reset_index(drop=True)
    res["close_px"] = float(b["c"].iloc[-1])
    up = b.index[b["h"] >= prev_basis * (1 + SIZE)]
    dn = b.index[b["l"] <= prev_basis * (1 - SIZE)]
    if not len(up) and not len(dn):
        return res
    iu = up[0] if len(up) else None
    idn = dn[0] if len(dn) else None
    if idn is None or (iu is not None and iu <= idn):
        i, res["dir"], res["touch_px"] = iu, "up", prev_basis * (1 + SIZE)
    else:
        i, res["dir"], res["touch_px"] = idn, "down", prev_basis * (1 - SIZE)
    res["touch_t"] = b["t"].iloc[i]
    for k in DELAYS:
        # the touch is known when its bar ends (touch_t + 1 min); enter at the open of the bar k minutes later
        later = b[b["t"] >= res["touch_t"] + pd.Timedelta(minutes=k + 1)]
        res[f"px_{k}m"] = float(later["o"].iloc[0]) if len(later) else np.nan
    return res


def reactive(m):
    """Remaining move to the close after entering 1 and 5 minutes after the touch, in the move's direction, gross
    and after costs (`config/risk.yaml` via NX3's cost function, one day held)."""
    m = m.copy()
    sign = np.where(m["dir"] == "up", 1, np.where(m["dir"] == "down", -1, np.nan))
    for k in DELAYS:
        px = m[f"px_{k}m"].astype(float)
        g = sign * (m["close_px"].astype(float) / px - 1)
        m[f"rest_{k}m"] = g
        m[f"rest_{k}m_net"] = g - N.cost_frac(px.to_numpy(), sign < 0, np.ones(len(m)))
    return m


def label(row, news, boom):
    """OPPS1's miss label for one mover: `news` = that symbol's NX3 log rows for the day (OPPS1 news columns),
    `boom` = BOOM1 pick dict or None (reported separately)."""
    sign = 1 if row["dir_final"] == "up" else -1
    if news is None or news.empty:
        return "observation: no news"
    dec = news[news["status"] == "decided"]
    if len(dec):
        if dec["picked"].any():
            return "picked"
        f = dec[_flag(dec["fired"])]
        if len(f):
            same = f[np.sign(f["e"]) == sign]
            if len(same):
                sk = set(same["skip"].dropna())
                if "side full" in sk:
                    return "selection: side full"
                if "not easy to borrow" in sk:
                    return "execution: not borrowable"
                return "selection: other"
            return "prediction: wrong side"
        first = news["seen_at"].min()
        if pd.notna(row.get("touch_t")) and pd.notna(first) and first > row["touch_t"]:
            return "observation: late"
        return "prediction: below bar"
    first = news["seen_at"].min()
    if pd.notna(row.get("touch_t")) and pd.notna(first) and first > row["touch_t"]:
        return "observation: late"
    return "observation: filtered"


def attribute(movers, news, boom_picks):
    """Adds NX3 and BOOM1 columns and the miss label to the census. `news`: OPPS1 news frame for the day (may be
    None when the log is missing: then the columns stay empty and `news_log` is False)."""
    m = movers.copy()
    m["dir_final"] = m["dir"].where(m["dir"].notna(), np.where(m["ret"] > 0, "up", "down"))
    bp = {p["symbol"]: (k + 1, p) for k, p in enumerate(boom_picks or [])}
    m["boom_pick"] = m["symbol"].map(lambda s: s in bp) if boom_picks is not None else None
    m["boom_rank"] = m["symbol"].map(lambda s: bp[s][0] if s in bp else None)
    m["boom_p"] = m["symbol"].map(lambda s: bp[s][1].get("boom1") if s in bp else None)
    m["news_log"] = news is not None
    cols = {"n_events": None, "first_seen": pd.NaT, "seen_before_touch": None, "best_e": None, "fired": None,
            "picked": None, "label": None}
    for c, v in cols.items():
        m[c] = v
    if news is None:
        m["label"] = "unknown: news log missing"
        return m
    by = {s: g for s, g in news.groupby("symbol")}
    for i, r in m.iterrows():
        g = by.get(r["symbol"])
        if g is not None:
            m.at[i, "n_events"] = int(len(g))
            m.at[i, "first_seen"] = g["seen_at"].min()
            if pd.notna(r["touch_t"]):
                m.at[i, "seen_before_touch"] = bool(g["seen_at"].min() <= r["touch_t"])
            e = g["e"].dropna()
            if len(e):
                m.at[i, "best_e"] = float(e.iloc[np.argmax(np.abs(e.to_numpy()))])
            m.at[i, "fired"] = bool(_flag(g["fired"]).any())
            m.at[i, "picked"] = bool(g["picked"].any())
        m.at[i, "label"] = label(r, g, bp.get(r["symbol"]))
    return m


def day_summary(m):
    """Counts by tier, direction and label, and the reactive view's mean remaining move (descriptive)."""
    out = {"movers": int(len(m)), "by_tier": {}, "by_label": {}, "reactive": {}, "boom": {}}
    for t, x in m.groupby("tier"):
        out["by_tier"][t] = {"up": int((x["dir_final"] == "up").sum()), "down": int((x["dir_final"] == "down").sum())}
    tradable = m[m["tier"] != "thin"]
    for lab, x in tradable.groupby("label"):
        out["by_label"][lab] = int(len(x))
    for k in DELAYS:
        c = f"rest_{k}m_net"
        if c in tradable:
            v = tradable[c].dropna()
            out["reactive"][f"{k}m"] = {"n": int(len(v)), "mean_net": float(v.mean()) if len(v) else None,
                                        "share_positive": float((v > 0).mean()) if len(v) else None}
    if "boom_pick" in m and m["boom_pick"].notna().any():
        out["boom"] = {"picks_that_moved": int(_flag(m["boom_pick"]).sum())}
    return out
