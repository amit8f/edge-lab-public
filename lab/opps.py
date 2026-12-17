"""OPPS1 news opportunity ledger (research/prereg/OPPS1.md): one row per event in NX3's live day log, picked or
not, with the outcome every decided event would have had under NX3's own rule. Reads the log only."""
import numpy as np
import pandas as pd

from tracks.news import nx1_study as N

ARMS = ["XGBR", "RFR", "LGBM", "LIN", "MLP", "ENS", "CAT", "KRR"]
BUG_DAYS = {"2026-10-26", "2026-10-27", "2026-10-28"}
COLS = ["day", "symbol", "key", "t", "seen_at", "seen_src", "decided_at", "status", "e", "fire_cut", "fired",
        "side", "picked", "skip", "reason", "entry_iex", "dv20", "prev_c", "etb", *[f"arm_{a}" for a in ARMS],
        "origin", "log_written_utc", "bug_day"]


def _flag(s):
    """True/False from a column of bools with gaps (missing = False), without pandas' downcasting warning."""
    return s.map(lambda v: False if v is None or v is pd.NA or v != v else bool(v)).astype(bool)


def reason(ev, picked):
    """Why a logged event was or wasn't traded, in OPPS1's words."""
    st = ev.get("status")
    if st == "not in universe":
        return "observation: not in universe"
    if st == "missed":
        return "observation: missed"
    if picked:
        return "picked"
    if not ev.get("fired"):
        return "prediction: below bar"
    sk = ev.get("skip")
    if sk == "side full":
        return "selection: side full"
    if sk == "not easy to borrow":
        return "execution: not borrowable"
    return f"other: {sk}"


def news_rows(rec):
    """The day log `rec` (nx3_day) as a frame with OPPS1's columns."""
    day = rec["day"]
    picks = {(p["symbol"], str(p["t"])) for p in rec.get("picks", [])}
    out = []
    for ev in rec.get("events", []):
        picked = (ev["symbol"], str(ev["t"])) in picks
        e = ev.get("e")
        arms = ev.get("arm_e") or {}
        out.append({
            "day": day, "symbol": ev["symbol"], "key": ev.get("key"), "t": ev["t"],
            "seen_at": ev.get("seen_at") or ev.get("decided_at"),
            "seen_src": "seen_at" if ev.get("seen_at") else "decided_at",
            "decided_at": ev.get("decided_at"), "status": ev.get("status"), "e": e,
            "fire_cut": rec.get("fire_cut"), "fired": ev.get("fired"),
            "side": (1 if e > 0 else -1) if e is not None and np.isfinite(e) else None,
            "picked": picked, "skip": ev.get("skip"), "reason": reason(ev, picked),
            "entry_iex": ev.get("entry_iex"), "dv20": ev.get("dv20"), "prev_c": ev.get("prev_c"), "etb": ev.get("etb"),
            **{f"arm_{a}": (arms[a][0] if a in arms else None) for a in ARMS},
            "origin": "live_log", "log_written_utc": rec.get("written_utc"), "bug_day": day in BUG_DAYS})
    df = pd.DataFrame(out, columns=COLS)
    for c in ("t", "seen_at", "decided_at"):
        df[c] = pd.to_datetime(df[c])
    return df


def add_outcomes(df, trades):
    """Joins NX3-rule outcomes (`tracks.news.nx3_study.month_trades` rows: symbol, t, side, entry_t, entry,
    exit_ac, ret, spy_ret, mret, price, days) onto the decided rows and adds the net after costs."""
    df = df.copy()
    df["entry_t"] = pd.NaT
    for c in ("entry", "exit_ac", "ret", "mret", "net"):
        df[c] = np.nan
    if trades is None or not len(trades):
        return df
    t = trades.copy()
    t["net"] = N.net(t)
    t["t"] = pd.to_datetime(t["t"])
    m = df[["symbol", "t"]].reset_index().merge(t[["symbol", "t", "entry_t", "entry", "exit_ac", "ret", "mret", "net"]]
                                                .drop_duplicates(["symbol", "t"]), on=["symbol", "t"], how="inner")
    df.loc[m["index"], "entry_t"] = pd.to_datetime(m["entry_t"], errors="coerce").to_numpy()
    for c in ("entry", "exit_ac", "ret", "mret", "net"):
        df.loc[m["index"], c] = m[c].to_numpy()
    return df


def outcome_events(df, d, nxt):
    """The decided rows as month_trades input (side = sign of e)."""
    x = df[(df["status"] == "decided") & df["side"].notna() & df["prev_c"].notna()].copy()
    x = x.drop_duplicates(["symbol", "t"])
    return pd.DataFrame({"symbol": x["symbol"], "d": pd.Timestamp(d), "t": x["t"], "dv20": x["dv20"],
                         "prev_c": x["prev_c"], "side": x["side"].astype(int), "next": pd.Timestamp(nxt)})


def day_summary(df):
    """Counts and mean net by reason (descriptive)."""
    g = df.groupby("reason")
    out = {"events": int(len(df)), "decided": int((df["status"] == "decided").sum()),
           "fired": int(_flag(df["fired"]).sum()), "picked": int(df["picked"].sum()),
           "with_outcome": int(df["net"].notna().sum()) if "net" in df else 0, "by_reason": {}}
    for r, x in g:
        n = x["net"] if "net" in x else pd.Series(dtype=float)
        out["by_reason"][r] = {"n": int(len(x)), "n_outcome": int(n.notna().sum()),
                               "mean_net": float(n.mean()) if n.notna().any() else None}
    return out
