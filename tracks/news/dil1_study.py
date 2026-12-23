"""DIL1 (research/prereg/DIL1.md): do NX3-ALL-HI's buys lose when the company keeps selling new shares?

    python -m tracks.news.dil1_study --cache cache/nx1 --out research/results/DIL1

EDGAR quarterly form indexes (cached per quarter) and the point-in-time ticker map; trades and measured spreads as COST1.
Prints the funnel before any return. Writes summaries only.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from core import sec
from tracks.main.longterm import sec_data
from tracks.news import cost1_study as Q
from tracks.news import costhi_study as H
from tracks.news import models5_study as M
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

REG = {"S-3", "S-3/A", "F-3", "F-3/A", "S-1", "S-1/A", "F-1", "F-1/A"}
ASR = {"S-3ASR", "F-3ASR"}
SALE = {"424B3", "424B4", "424B5"}
REG_DAYS, SALE_DAYS, AFTER_DAYS = 3 * 365, 365, 14
FIRST_Q, LAST_Q = "2016Q1", "2025Q3"
MIN_VETOED = 100
LINE = re.compile(r"^(\S+(?: \S+)*?)\s{2,}(.*?)\s{2,}(\d+)\s+(\d{4}-?\d{2}-?\d{2})\s+(\S+)\s*$")


# ---------- pure helpers (tested) ----------

def share_rows(text):
    """(kind, cik, filed) of the registration, shelf and sale filings in one EDGAR form.idx."""
    rows = []
    for ln in text.splitlines():
        if ln[:3] not in ("S-1", "S-3", "F-1", "F-3", "424"):
            continue
        m = LINE.match(ln)
        if m:
            f = m.group(1)
            kind = "reg" if f in REG else "asr" if f in ASR else "sale" if f in SALE else None
            if kind:
                rows.append((kind, int(m.group(3)), pd.Timestamp(m.group(4))))
    return pd.DataFrame(rows, columns=["kind", "cik", "filed"]).drop_duplicates()


def has(cik, d, dates, lo, hi):
    """True where the company has a date in [d + lo, d + hi] (days). dates: {cik: sorted datetime64 array}."""
    out = np.zeros(len(cik), bool)
    for i, (c, t) in enumerate(zip(cik, np.asarray(d, "datetime64[D]"), strict=True)):
        f = dates.get(int(c)) if np.isfinite(c) else None
        if f is not None:
            j = np.searchsorted(f, t + np.timedelta64(lo, "D"))
            out[i] = j < len(f) and f[j] <= t + np.timedelta64(hi, "D")
    return out


def veto(cik, d, by):
    """DIL1's rule from filings dated before d."""
    return (has(cik, d, by["reg"], -REG_DAYS, -1) & has(cik, d, by["sale"], -SALE_DAYS, -1)
            & ~has(cik, d, by["asr"], -REG_DAYS, -1))


def index_by(rows):
    return {k: {int(c): np.sort(g["filed"].to_numpy("datetime64[D]")) for c, g in rows[rows["kind"] == k].groupby("cik")}
            for k in ("reg", "asr", "sale")}


def gap(net, v, d):
    """Vetoed minus kept mean net, and its t with errors clustered by day."""
    net, v = np.asarray(net, float), np.asarray(v, bool)
    if v.sum() < 2 or (~v).sum() < 2:
        return {"n": int(len(v)), "vetoed": int(v.sum())}
    b, var = _slope(net, v.astype(float), pd.DatetimeIndex(d).asi8)
    return {"n": int(len(v)), "vetoed": int(v.sum()), "vetoed_net": float(net[v].mean()), "kept_net": float(net[~v].mean()),
            "gap": b, "t_day": b / np.sqrt(var)}


def _slope(y, x, g):
    """Slope of y on [1, x] and its cluster-robust variance."""
    A = np.column_stack([np.ones(len(y)), x])
    inv = np.linalg.inv(A.T @ A)
    b = inv @ A.T @ y
    s = pd.DataFrame(A * (y - A @ b)[:, None]).groupby(np.asarray(g)).sum().to_numpy()
    k = len(s)
    V = inv @ (s.T @ s) @ inv * k / (k - 1) * (len(y) - 1) / (len(y) - 2)
    return float(b[1]), float(V[1, 1])


# ---------- data ----------

def filings(cache):
    out = Path(cache) / "nx3" / "dil1"
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for p in pd.period_range(FIRST_Q, LAST_Q, freq="Q"):
        f = out / f"idx_{p}.parquet"
        if not f.exists():
            r = sec.get(f"https://www.sec.gov/Archives/edgar/full-index/{p.year}/QTR{p.quarter}/form.idx")
            if r is None:
                raise SystemExit(f"EDGAR has no form index for {p}")
            N.atomic_parquet(share_rows(r.content.decode("latin-1")), f)
        x = pd.read_parquet(f)
        print(f"[dil1] {p}: {x['kind'].value_counts().to_dict()}", flush=True)
        if x.empty:
            raise SystemExit(f"{p}: no filing parsed")
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def buys(cache):
    p = pd.read_parquet(M.mdir(cache) / "picks.parquet")
    p = p[p["side"] > 0].reset_index(drop=True)
    q = pd.concat([pd.read_parquet(f) for f in sorted(Q.cdir(cache).glob("q_*.parquet"))], ignore_index=True)
    n = len(p)
    p = p.merge(q, on=["symbol", "d", "t"], how="left")
    assert len(p) == n and p["mins_open"].notna().any(), "COST1 quotes missing or doubled"
    return p


def add_net(p):
    flat = N.cost_frac(p["price"], p["side"] < 0, p["days"])
    p["net_m"] = Q.measured_net(p["side"] * p["ret"], flat, p["price"], p["hs_in"], p["hs_out"])
    return p


# ---------- the test ----------

def tails(x):
    x = np.sort(np.asarray(x, float))
    k = max(1, len(x) // 20)
    return {"median": float(np.median(x)), "worst_5pct": float(x[:k].mean()), "best_5pct": float(x[-k:].mean())}


def run(p, v, mapped, after):
    days = pd.DatetimeIndex(sorted(p["d"].unique()))
    net = p["net_m"].to_numpy(float)
    plain, kept = H.slots(p, np.ones(len(p), bool)), H.slots(p, ~v)
    a, b = H.daily(p, plain, days), H.daily(p, kept, days)
    rep = {"gap": gap(net, v, p["d"]), "slots_gain_daily": X.tstat(b - a),
           "slots_plain": {"trades": int(plain.sum()), "net": float(net[plain].mean()), "daily": X.tstat(a)},
           "slots_veto": {"trades": int(kept.sum()), "net": float(net[kept].mean()), "daily": X.tstat(b)},
           "sale_within_14_days": {"vetoed": float(after[v].mean()), "kept_mapped": float(after[~v & mapped].mean())},
           "tails": {"vetoed": tails(net[v]), "kept": tails(net[~v])},
           "by_price": {n: gap(net[m], v[m], p["d"][m]) for n, m in (("5_up", (p["price"] >= 5).to_numpy()),
                                                                      ("under_5", (p["price"] < 5).to_numpy())) if m.any()},
           "per_year": {int(y): gap(net[ix], v[ix], p["d"].iloc[ix]) for y, ix in p.groupby("year").indices.items()},
           "unmapped": {"n": int((~mapped).sum()), "net": float(net[~mapped].mean()) if (~mapped).any() else None}}
    g, s = rep["gap"], rep["slots_gain_daily"]
    rep["checks"] = {"vetoed_lose": bool(g["vetoed_net"] < 0), "gap": bool(g["gap"] < 0 and g["t_day"] <= -3),
                     "slots": bool(s["mean"] > 0 and s["t_nw"] >= 2)}
    rep["verdict"] = "passed" if all(rep["checks"].values()) else "failed"
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--out", default="research/results/DIL1")
    a = ap.parse_args()
    cache = Path(a.cache)
    p = buys(cache)
    tmap = sec_data.dera_ticker_map(2016, pd.Period(LAST_Q), cache / "nx3" / "dil1" / "dera")
    cik = np.asarray(sec_data.map_ciks(p[["symbol", "d"]].rename(columns={"d": "date"}), tmap), float)
    by = index_by(filings(cache))
    v, mapped = veto(cik, p["d"], by), np.isfinite(cik)
    fun = {"buys": int(len(p)), "mapped": int(mapped.sum()), "vetoed": int(v.sum()),
           "has_registration": int(has(cik, p["d"], by["reg"], -REG_DAYS, -1).sum()),
           "has_sale": int(has(cik, p["d"], by["sale"], -SALE_DAYS, -1).sum()),
           "large_issuer": int(has(cik, p["d"], by["asr"], -REG_DAYS, -1).sum()),
           "vetoed_per_year": {int(y): int(v[ix].sum()) for y, ix in p.groupby("year").indices.items()}}
    print("[dil1] funnel", json.dumps(fun), flush=True)
    if v.sum() < MIN_VETOED:
        rep = {"verdict": "no verdict: under 100 vetoed buys"}
    else:
        rep = run(add_net(p), v, mapped, has(cik, p["d"], by["sale"], 0, AFTER_DAYS))
    rep = {"funnel": fun, **rep}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "DIL1_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
