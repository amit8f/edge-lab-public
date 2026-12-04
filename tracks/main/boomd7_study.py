"""BOOM-D7 (research/prereg/BOOMALL.md, D7 arm, Amendment 2): a direction model for BOOM picks that reads the market.

Stages (nx3-study workflow, on main, after BOOM-ALL's three stages):
- boomd7_data: for every BOOM2 top-20 pick and every BOOM-ALL pick at line L, the market inputs known by 9:14 ET:
  SPY's and QQQ's pre-market move from the previous close, and the mean pre-market move of the pick's related stocks
  (same SIC-3 plus its 10 most correlated over the 250 sessions before the year, ALIGN's related()), from raw
  1-minute SIP bars 4:00-9:15 -> cache nx3/boomd7/months. Resumes by month; rerun until "done".
- boomd7: D7 = D6's inputs + those market inputs (D6's own inputs already hold SPY's 20-day volatility, SPY's
  previous-day return and the pick's 5-day return), CatBoost with D6's settings, trained on BOOM2's picks.
  Fit 2019-2022, k per side chosen on 2023 by BOOM-ALL's rank rule; refit 2019-2023, one look 2024-01..2025-09:
  a side passes with net > 0, NW t >= 2, 100+ trades and a higher daily mean than D6's rank rule (BOOM-ALL's k) on
  the same days. -> research/results/BOOMD7/BOOMD7_result.json. Scores and counts only.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core.env import alpaca_headers
from tracks.main import boom1_study as B
from tracks.main import boom2_study as B2
from tracks.main import boomall_study as A
from tracks.main import dir_peer as DP
from tracks.news import align_related as AR
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X
from tracks.news import nxe_study as E

MKT = ["spy_pm", "qqq_pm", "rel_pm"]
TRAIN_END, CHOOSE_END = pd.Timestamp("2022-12-31"), pd.Timestamp("2023-12-31")
TEST_END = pd.Timestamp("2025-09-30")
SEED = 20261205
T_MIN, MIN_TRADES = 2.0, 100
OUT = Path("research/results/BOOMD7")


def ddir(cache):
    return X.nx3dir(cache) / "boomd7"


# ---------- pure helpers (tested) ----------

def pm_move(b, prev_c, day):
    """Last 1-minute close at or before 9:14 over the previous close, minus 1; NaN without a pre-market bar."""
    if b is None or not len(b) or not (prev_c > 0):
        return np.nan
    pm = b[(b["t"] < day + pd.Timedelta(hours=9, minutes=30)) & (b["t"] <= day + B2.PM_LAST)]
    return float(pm["c"].iloc[-1]) / prev_c - 1 if len(pm) else np.nan


def market_row(sym, rel, moves):
    """One pick's market inputs from {symbol: pre-market move}."""
    r = np.array([moves.get(s, np.nan) for s in rel if s != sym], float)
    ok = np.isfinite(r)
    return {"spy_pm": moves.get("SPY", np.nan), "qqq_pm": moves.get("QQQ", np.nan),
            "rel_pm": float(r[ok].mean()) if ok.any() else np.nan, "rel_n": int(ok.sum())}


def d7_cols():
    return [*B.INPUTS, "score", "pm_gap", "pm_dv", "pre_offering", *MKT]


def fit(tr, cols, seed=SEED):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=10.0, random_seed=seed,
                           verbose=0, thread_count=-1, allow_writing_files=False, loss_function="MultiClass")
    m.fit(tr[cols].to_numpy(np.float32), tr["lab"].to_numpy(int))
    return m


def score(m, d, cols):
    pr = m.predict_proba(d[cols].to_numpy(np.float32))
    k = [int(c) for c in m.classes_]
    up = pr[:, k.index(1)] if 1 in k else 0
    dn = pr[:, k.index(-1)] if -1 in k else 0
    return up - dn


# ---------- stages ----------

def targets(cache):
    p2 = B2.load_all(cache)[["symbol", "nxt"]]
    try:
        pa, _ = A.picks_at_line(cache)
        p2 = pd.concat([p2, pa[["symbol", "nxt"]]], ignore_index=True)
    except FileNotFoundError:
        pass
    return p2.drop_duplicates().sort_values(["nxt", "symbol"]).reset_index(drop=True)


def sic3_map(cache):
    uf = DP.pdir(cache) / "universe.parquet"
    if not uf.exists():
        return {}
    from core import industry
    u = pd.read_parquet(uf, columns=["symbol", "cik"]).dropna().drop_duplicates("symbol", keep="last")
    sic = industry.sic_codes(set(u["cik"].astype(int)), DP.pdir(cache))
    return {s: str(sic[int(c)])[:3] for s, c in zip(u["symbol"], u["cik"]) if sic.get(int(c))}


def stage_data(cache, deadline):
    from core.bars import fetch_daily_bars, to_frames
    tg = targets(cache)
    tg = tg[tg["nxt"] <= TEST_END]
    df = B.load(cache)[["symbol", "d", "nxt", "c", "ac"]]
    rets = df.pivot_table(index="d", columns="symbol", values="ac").sort_index().pct_change(fill_method=None)
    prevc = df.set_index(["symbol", "nxt"])["c"]                 # raw close of the session before nxt
    h = alpaca_headers()
    idx = to_frames(fetch_daily_bars(["SPY", "QQQ"], "2018-12-01", "2025-10-01", adjustment="raw", headers=h))
    idx_c = {s: x["c"] for s, x in idx.items()}
    sic3 = sic3_map(cache)
    ses = X.sessions(X.calendar(cache)).set_index("date")
    rel_by_year = {}
    for m, gm in tg.groupby(tg["nxt"].dt.to_period("M"), sort=True):
        f = ddir(cache) / "months" / f"m_{m}.parquet"
        if f.exists():
            continue
        if time.monotonic() > deadline:
            return False
        y = m.year
        if y not in rel_by_year:
            rel_by_year[y] = AR.related(rets, sic3, y, k=10)
        rel = rel_by_year[y]
        out = []
        for day, g in gm.groupby("nxt"):
            if day not in ses.index:
                continue
            prev = ses.loc[day, "prev"]
            syms = sorted(set(g["symbol"]) | {s for p in g["symbol"] for s in rel.get(p, [])})
            bars = E.bars_1min(sorted(set(syms) | {"SPY", "QQQ"}), day + pd.Timedelta(hours=4),
                               day + pd.Timedelta(hours=9, minutes=15), h)
            mv = {}
            for s in syms:
                pc = prevc.get((s, day), np.nan)
                mv[s] = pm_move(bars.get(s), float(pc) if np.isfinite(pc) else np.nan, day)
            for s in ("SPY", "QQQ"):
                c = idx_c.get(s)
                pc = float(c[c.index < day].iloc[-1]) if c is not None and (c.index < day).any() else np.nan
                mv[s] = pm_move(bars.get(s), pc, day)
            for p in g["symbol"]:
                out.append({"symbol": p, "nxt": day, "prev": prev} | market_row(p, rel.get(p, []), mv))
        N.atomic_parquet(pd.DataFrame(out), f)
        print(f"[boomd7 data] {m}: {len(gm)} picks", flush=True)
    return True


def load_market(cache):
    mf = sorted((ddir(cache) / "months").glob("m_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in mf], ignore_index=True).drop_duplicates(["symbol", "nxt"])


def all_picks(cache, mk):
    """BOOM-ALL's picks at L with their minutes (open, exit, lab, pm_gap, pm_dv) and market inputs."""
    picks, _ = A.picks_at_line(cache)
    mm = pd.concat([pd.read_parquet(f) for f in sorted((A.adir(cache) / "minutes").glob("m_*.parquet"))],
                   ignore_index=True).drop_duplicates(["symbol", "nxt"])
    df = picks.merge(mm, on=["symbol", "nxt"], how="inner").merge(mk, on=["symbol", "nxt"], how="left")
    df = df[(df["lab"] != 2) & np.isfinite(df["exit"]) & (df["nxt"] <= TEST_END)].reset_index(drop=True)
    df["year"], df["d"] = df["nxt"].dt.year, df["nxt"]
    return df


def stage_run(cache, out=OUT):
    choice = json.loads((A.OUT / "BOOMALL_choice.json").read_text())
    mk = load_market(cache)
    tr_all = B2.load_all(cache)
    tr_all = tr_all[(tr_all["lab"] != 2) & (tr_all["nxt"] <= TEST_END)].merge(mk, on=["symbol", "nxt"], how="left")
    pa = all_picks(cache, mk)
    cols = d7_cols()
    rep = {"rule": "BOOM-D7 passes per side if its rank rule (k lowest shorted, k highest bought among BOOM-ALL's "
                   "picks) has net > 0 after costs, NW t >= 2, 100+ trades and a higher daily mean than D6's rank rule "
                   "on the same days, 2024-01..2025-09",
           "inputs_added": MKT, "train_rows_2019_2022": int((tr_all["nxt"] <= TRAIN_END).sum()),
           "market_coverage": {c: float(tr_all[c].notna().mean()) for c in MKT}, "line": choice["line"]}
    m1 = fit(tr_all[tr_all["nxt"] <= TRAIN_END], cols)
    ch = pa[(pa["nxt"] > TRAIN_END) & (pa["nxt"] <= CHOOSE_END)].reset_index(drop=True)
    ch["d7"] = score(m1, ch, cols)
    best, rep["choice_2023"] = {}, {}
    for name, sd in (("short", -1.0), ("long", 1.0)):
        rows = {}
        for k in A.KS:
            s = A.rank_sides(ch, k, col="d7")
            rows[k] = A.side_summary(ch, s, A.control_sides(ch, s), sd)
        rep["choice_2023"][name] = {str(k): v for k, v in rows.items()}
        best[name] = max(A.KS, key=lambda k: ((rows[k] or {}).get("net_per_trade", -np.inf), -k))
    m2 = fit(tr_all[tr_all["nxt"] <= CHOOSE_END], cols)
    te = pa[pa["nxt"] > CHOOSE_END].reset_index(drop=True)
    te["d7"] = score(m2, te, cols)
    te["d6"] = np.nan
    for y in sorted(te["year"].unique()):                       # D6 as in BOOM-ALL: trained on years before y
        ix = np.flatnonzero(te["year"] == y)
        _, s6, _ = B2.side_d6(tr_all[tr_all["year"] < y], te.iloc[ix])
        te.loc[te.index[ix], "d6"] = s6
    rep["k"] = best
    rep["test"], verdicts = {}, {}
    for name, sd, kd6 in (("short", -1.0, choice["k_short"]), ("long", 1.0, choice["k_long"])):
        s7 = A.rank_sides(te, best[name], col="d7")
        s6 = A.rank_sides(te, kd6, col="d6")
        r = A.side_summary(te, s7, A.control_sides(te, s7), sd)
        net7 = pd.Series(B2.net(s7, te["open"], te["exit"], te["open"]), index=te["d"]).where(s7 == sd)
        net6 = pd.Series(B2.net(s6, te["open"], te["exit"], te["open"]), index=te["d"]).where(s6 == sd)
        diff = (net7.groupby(level=0).mean() - net6.groupby(level=0).mean()).dropna()
        if r:
            r["minus_d6"] = X.tstat(diff.to_numpy(float))
        rep["test"][name] = r
        verdicts[name] = bool(r and r["trades"] >= MIN_TRADES and r["net_per_trade"] > 0
                              and r["day"]["t_nw"] >= T_MIN and r["minus_d6"]["mean"] > 0)
    rep["verdict"] = {"sides": verdicts, "passes": any(verdicts.values()),
                      "result": "passed" if any(verdicts.values()) else "failed"}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "BOOMD7.tmp"
    tmp.write_text(json.dumps(rep, indent=1, default=float))
    tmp.replace(out / "BOOMD7_result.json")
    print(json.dumps(rep, indent=1, default=float), flush=True)
    return rep


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "run"], required=True)
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--budget-min", type=float, default=300)
    a = ap.parse_args()
    if a.stage == "data":
        done = stage_data(a.cache, time.monotonic() + 60 * a.budget_min)
        print("data done" if done else "data stopped at the time budget; rerun the stage", flush=True)
    else:
        stage_run(a.cache)


if __name__ == "__main__":
    main()
