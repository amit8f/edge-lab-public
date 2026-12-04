"""BOOM-ALL history choices (research/prereg/BOOMALL.md, Amendment 1): the pick line L and the rank depth k.

Stages (nx3-study workflow, run on main in order):
- boomall_picks: BOOM1's walk-forward re-run (as boom2_study.stage_picks), each day's top 3% by BOOM1 score kept
  (days with 100+ scored stocks) -> cache nx3/boomall/picks.parquet; L chosen on 2019-2023 ->
  research/results/BOOMALL/BOOMALL_choice.json.
- boomall_minutes: 1-minute SIP bars for the picks at L (as boom2_study.stage_minutes; BOOM2's rows reused) ->
  cache nx3/boomall/minutes. Resumes by month; rerun until "done".
- boomall: D6 walk-forward (trained on BOOM2's top-20 picks of earlier years, as boom2_study.side_d6), each day's k
  lowest D6 shorted and k highest bought, k per side chosen on 2020-2023; 2024-Sep 2025 reported, not deciding.
  Adds k to BOOMALL_choice.json; summary in BOOMALL_history.json.
Scores and counts only, never headline text.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core.env import alpaca_headers
from tracks.main import boom1_study as B
from tracks.main import boom2_study as B2
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X
from tracks.news import nxe_study as E

LINES = (0.01, 0.02, 0.03)
KS = (3, 5)
MIN_PER_DAY = 10
CHOOSE_LAST = pd.Timestamp("2023-12-31")
SEED = 20261204
OUT = Path("research/results/BOOMALL")


def adir(cache):
    return X.nx3dir(cache) / "boomall"


# ---------- pure helpers (tested) ----------

def top_share(g, line):
    """The day's picks at line L: the top ceil(L * n) of the scored universe by BOOM1 score."""
    k = int(np.ceil(line * len(g)))
    return g.nlargest(k, "score")


def choose_line(p, lines=LINES, min_per_day=MIN_PER_DAY):
    """p: per day the top 3% with `q` (rank / day count) and `boom`. -> (chosen L, table). L = the highest share of
    8%+ movers among lines averaging >= min_per_day picks a day; ties to the smaller line."""
    rows = {}
    for line in lines:
        x = p[p["q"] <= line]
        per_day = x.groupby("d").size()
        rows[line] = {"hit": float(x["boom"].mean()) if len(x) else 0.0, "per_day": float(per_day.mean()) if len(per_day) else 0.0}
    ok = [ln for ln in lines if rows[ln]["per_day"] >= min_per_day]
    best = max(ok, key=lambda ln: (rows[ln]["hit"], -ln)) if ok else max(lines)
    return best, rows


def rank_sides(df, k, col="d6"):
    """Per day: side -1 for the k lowest `col`, +1 for the k highest (no stock both ways), 0 otherwise."""
    side = np.zeros(len(df))
    pos = {i: n for n, i in enumerate(df.index)}
    for _, g in df.groupby("d", sort=False):
        g = g.sort_values([col, "symbol"])
        lo = list(g.index[:k])
        hi = [i for i in g.index[::-1][:k] if i not in lo]
        for i in lo:
            side[pos[i]] = -1.0
        for i in hi:
            side[pos[i]] = 1.0
    return side


def control_sides(df, side, seed=SEED):
    """Per day and side: as many of the day's other picks at random, same side."""
    rng = np.random.default_rng(seed)
    ctl = np.zeros(len(df))
    pos = {i: n for n, i in enumerate(df.index)}
    for _, g in df.groupby("d", sort=True):
        s = np.array([side[pos[i]] for i in g.index])
        free = list(g.index[s == 0])
        for sd in (-1.0, 1.0):
            n = min(int((s == sd).sum()), len(free))
            if n:
                pick = rng.choice(len(free), n, replace=False)
                for j in sorted(pick, reverse=True):
                    ctl[pos[free[j]]] = sd
                    free.pop(j)
    return ctl


def side_summary(df, side, ctl, sd):
    m = side == sd
    if not m.any():
        return None
    net = B2.net(side[m], df["open"][m], df["exit"][m], df["open"][m])
    cm = ctl == sd
    cnet = B2.net(ctl[cm], df["open"][cm], df["exit"][cm], df["open"][cm])
    dm = pd.Series(net, index=df["d"][m].to_numpy()).groupby(level=0).mean()
    dc = pd.Series(cnet, index=df["d"][cm].to_numpy()).groupby(level=0).mean().reindex(dm.index)
    return {"trades": int(m.sum()), "days": int(len(dm)), "net_per_trade": float(np.nanmean(net)),
            "hit": float(np.mean(df["lab"][m].to_numpy() == sd)), "day": X.tstat(dm.to_numpy(float)),
            "minus_control": X.tstat((dm - dc).dropna().to_numpy(float))}


# ---------- stages ----------

def stage_picks(cache, out=OUT):
    df = B.load(cache)
    caldates = pd.DatetimeIndex(X.calendar(cache)["date"])
    off = B2.offering_flags(cache)
    keep = []
    for yr in N.TEST_YEARS:
        start = pd.Timestamp(f"{yr}-01-01")
        cut_d = caldates[max(caldates.searchsorted(start) - N.PURGE - 1, 0)]
        tr = df[df["d"] <= cut_d]
        te = df[(df["d"] >= start) & (df["d"] < pd.Timestamp(f"{yr + 1}-01-01"))]
        if tr.empty or te.empty:
            continue
        if len(tr) > B.TRAIN_ROWS:
            tr = tr.iloc[np.sort(np.random.default_rng(B.SEED + yr).choice(len(tr), B.TRAIN_ROWS, replace=False))]
        m = B.classifier().fit(tr[B.INPUTS].to_numpy(np.float32), tr["boom"].to_numpy())
        te = te.assign(score=m.predict_proba(te[B.INPUTS].to_numpy(np.float32))[:, 1])
        for _, g in te.groupby("d", sort=True):
            if len(g) >= B.TOP * 5:
                t = top_share(g, max(LINES))
                rk = t["score"].rank(ascending=False, method="first")
                keep.append(t.assign(q=rk / len(g), n_day=len(g)))
        print(f"[boomall picks] {yr}: {sum(len(x) for x in keep)} picks so far", flush=True)
    p = pd.concat(keep, ignore_index=True).merge(off, on=["symbol", "nxt"], how="left")
    p["pre_offering"] = p["pre_offering"].fillna(0.0)
    N.atomic_parquet(p, adir(cache) / "picks.parquet")
    line, table = choose_line(p[p["d"] <= CHOOSE_LAST])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"line": line, "line_table_2019_2023": {str(k): v for k, v in table.items()}}
    (out / "BOOMALL_choice.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1), flush=True)
    return p


def picks_at_line(cache, out=OUT):
    line = json.loads((Path(out) / "BOOMALL_choice.json").read_text())["line"]
    p = pd.read_parquet(adir(cache) / "picks.parquet")
    return p[p["q"] <= line].reset_index(drop=True), line


def stage_minutes(cache, deadline, out=OUT):
    picks, _ = picks_at_line(cache, out)
    ses = X.sessions(X.calendar(cache)).set_index("date")
    old = [pd.read_parquet(f) for f in sorted((B2.bdir(cache) / "minutes").glob("m_*.parquet"))]
    old = pd.concat(old, ignore_index=True) if old else pd.DataFrame(columns=["symbol", "nxt"])
    have = set(zip(old["symbol"], old["nxt"]))
    h = alpaca_headers()
    for m, gm in picks.groupby(picks["nxt"].dt.to_period("M"), sort=True):
        f = adir(cache) / "minutes" / f"m_{m}.parquet"
        if f.exists():
            continue
        if time.monotonic() > deadline:
            return False
        reuse = old[old["nxt"].dt.to_period("M") == m] if len(old) else old
        out_rows = []
        for day, g in gm.groupby("nxt"):
            if day not in ses.index:
                continue
            need = g[[(s, day) not in have for s in g["symbol"]]]
            if need.empty:
                continue
            o_t, c_t = ses.loc[day, "open_t"], ses.loc[day, "close_t"]
            bars = E.bars_1min(sorted(need["symbol"]), day + pd.Timedelta(hours=4), c_t, h)
            for r in need.itertuples(index=False):
                b = bars.get(r.symbol)
                rec = B2.pick_row(b, float(r.c), o_t, c_t, float(r.dv20)) if b is not None and len(b) else None
                if rec:
                    out_rows.append({"symbol": r.symbol, "nxt": day} | rec)
        new = pd.DataFrame(out_rows)
        allm = pd.concat([x for x in (reuse, new) if len(x)], ignore_index=True) if len(reuse) or len(new) else new
        N.atomic_parquet(allm, f)
        print(f"[boomall minutes] {m}: {len(gm)} picks, {len(new)} fetched, {len(reuse)} reused", flush=True)
    return True


def stage_run(cache, out=OUT):
    picks, line = picks_at_line(cache, out)
    mf = sorted((adir(cache) / "minutes").glob("m_*.parquet"))
    if len(mf) < picks["nxt"].dt.to_period("M").nunique():
        raise SystemExit("boomall minutes not complete; rerun stage boomall_minutes")
    mm = pd.concat([pd.read_parquet(f) for f in mf], ignore_index=True).drop_duplicates(["symbol", "nxt"])
    df = picks.merge(mm, on=["symbol", "nxt"], how="inner")
    df = df[(df["lab"] != 2) & np.isfinite(df["exit"])].reset_index(drop=True)
    df["year"], df["d"] = df["nxt"].dt.year, df["nxt"]
    tr_all = B2.load_all(cache)
    tr_all = tr_all[tr_all["lab"] != 2]
    df["d6"] = np.nan
    for y in sorted(df["year"].unique()):
        tr = tr_all[tr_all["year"] < y]
        ix = np.flatnonzero(df["year"] == y)
        if tr.empty or not len(ix):
            continue
        _, s, _ = B2.side_d6(tr, df.iloc[ix])
        df.loc[df.index[ix], "d6"] = s
        print(f"[boomall] D6 {y}: {len(ix)} picks scored", flush=True)
    df = df[df["d6"].notna()].reset_index(drop=True)
    choose, test = df[df["d"] <= CHOOSE_LAST], df[df["d"] > CHOOSE_LAST]
    rep = {"line": line, "picks_scored": int(len(df)), "first_day": str(df["d"].min().date()),
           "last_day": str(df["d"].max().date()), "choice_2020_2023": {}, "reported_2024_2025_09": {}}
    best = {}
    for name, sd in (("short", -1.0), ("long", 1.0)):
        rows = {}
        for k in KS:
            s = rank_sides(choose, k)
            rows[k] = side_summary(choose, s, control_sides(choose, s), sd)
        rep["choice_2020_2023"][name] = {str(k): v for k, v in rows.items()}
        best[name] = max(KS, key=lambda k: ((rows[k] or {}).get("net_per_trade", -np.inf), -k))
    for name, sd in (("short", -1.0), ("long", 1.0)):
        s = rank_sides(test, best[name])
        rep["reported_2024_2025_09"][name] = side_summary(test, s, control_sides(test, s), sd)
    out = Path(out)
    ch = json.loads((out / "BOOMALL_choice.json").read_text())
    ch |= {"k_short": int(best["short"]), "k_long": int(best["long"])}
    (out / "BOOMALL_choice.json").write_text(json.dumps(ch, indent=1))
    (out / "BOOMALL_history.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(ch | rep, indent=1, default=float), flush=True)
    return rep


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["picks", "minutes", "run"], required=True)
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--budget-min", type=float, default=300)
    a = ap.parse_args()
    if a.stage == "picks":
        stage_picks(a.cache)
    elif a.stage == "minutes":
        done = stage_minutes(a.cache, time.monotonic() + 60 * a.budget_min)
        print("minutes done" if done else "minutes stopped at the time budget; rerun the stage", flush=True)
    else:
        stage_run(a.cache)


if __name__ == "__main__":
    main()
