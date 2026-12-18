"""MKTMOM1 (research/prereg/MKTMOM1.md): market intraday momentum in high-beta stocks.

Stages (cache under <state>, resumable):
  basket  - from W1's daily cache (read only): each session's 20 highest 60-day-beta main stocks (raw previous close
            >= $5, previous dv20 >= $5M), betas from daily all-adjusted returns up to the previous close.
  minutes - per session: SPY's 9:59 bar and the basket's 15:30 and 15:59 one-minute SIP bars (raw), one year file
            at a time.
  test    - the one look: daily net of the basket traded in the sign of SPY's previous-close-to-10:00 return.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca
from core.env import alpaca_headers
from core.stats import ols_hac
from tracks.news import w1_data as W

ET = "America/New_York"
FIRST, LAST = pd.Timestamp("2019-01-02"), pd.Timestamp("2025-09-30")
BETA_FROM = pd.Timestamp("2018-08-01")
WIN, MIN_OBS, TOP = 60, 50, 20
MIN_PX, MIN_DV = 5.0, 5e6
RT_COST, BORROW_YR, SPY_COST = 0.002, 0.03, 0.0002
SEED, DRAWS = 222, 2000
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"


# ---------- pure helpers (tested) ----------

def betas(r, m, win=WIN, min_obs=MIN_OBS):
    """Rolling beta of each column of r (dates x symbols, daily returns) to market m over the previous `win` rows,
    known before each row (shifted one row). NaN where fewer than min_obs pairs."""
    ok = r.notna()
    mm = pd.DataFrame(np.where(ok, m.values[:, None], np.nan), index=r.index, columns=r.columns)
    n = ok.rolling(win, min_periods=1).sum()
    sx, sy = mm.rolling(win, min_periods=1).sum(), r.rolling(win, min_periods=1).sum()
    sxy, sxx = (mm * r).rolling(win, min_periods=1).sum(), (mm * mm).rolling(win, min_periods=1).sum()
    cov, var = sxy - sx * sy / n, sxx - sx * sx / n
    b = (cov / var.where(var > 0)).where(n >= min_obs)
    return b.shift(1)


def pick_basket(cands, top=TOP):
    """cands: (date, symbol, beta) rows, eligible only -> top `top` betas per date."""
    return (cands.sort_values(["date", "beta", "symbol"], ascending=[True, False, True])
            .groupby("date", sort=False).head(top).reset_index(drop=True))


def day_returns(days, rt=RT_COST, borrow=BORROW_YR):
    """days: rows (date, symbol, r1, entry, exit) -> per-date net of the basket traded in sign(r1), plus the random
    control's (one random side per day). Shorts pay one day of borrow."""
    d = days.dropna(subset=["entry", "exit"]).copy()
    d = d[(d["r1"] != 0) & (d["entry"] > 0)]
    d["move"] = d["exit"] / d["entry"] - 1
    side = np.sign(d["r1"])
    d["net"] = side * d["move"] - rt - np.where(side < 0, borrow / 360, 0.0)
    out = d.groupby("date").agg(net=("net", "mean"), move=("move", "mean"), n=("symbol", "size"),
                                r1=("r1", "first")).reset_index()
    rng = np.random.default_rng(SEED)
    rs = rng.choice([-1.0, 1.0], size=len(out))
    out["ctrl"] = rs * out["move"] - rt - np.where(rs < 0, borrow / 360, 0.0)
    return out


def nw_mean(x, lags=5):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"mean": float(x.mean()) if len(x) else None, "t": None, "n": int(len(x))}
    r = ols_hac(x, np.zeros((len(x), 0)), lags)
    return {"mean": r["alpha"], "t": r["t"], "n": r["n"]}


def boot_ci(x, draws=DRAWS, seed=SEED):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    ms = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(draws)])
    return [float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))]


def verdict(d):
    own, diff = nw_mean(d["net"]), nw_mean(d["net"] - d["ctrl"])
    ci = boot_ci(d["net"].values)
    yrs = d.assign(y=pd.to_datetime(d["date"]).dt.year).groupby("y")["net"].mean()
    rules = {"mean > 0": own["mean"] > 0, "NW t >= 3": (own["t"] or 0) >= 3, "bootstrap CI > 0": ci[0] > 0,
             "beats random (mean > 0, NW t >= 2)": diff["mean"] > 0 and (diff["t"] or 0) >= 2,
             "4 of 7 years positive": int((yrs > 0).sum()) >= 4}
    return {"own": own, "ci": ci, "vs_random": diff, "years": {int(k): float(v) for k, v in yrs.items()},
            "rules": rules, "pass": all(rules.values()),
            "near_miss": (not all(rules.values())) and own["mean"] > 0 and (own["t"] or 0) >= 2}


# ---------- stages ----------

def spy_daily(h):
    j, rows, tok = None, [], None
    while True:
        p = {"symbols": "SPY", "timeframe": "1Day", "start": str(BETA_FROM.date()), "end": str(LAST.date()),
             "feed": "sip", "adjustment": "all", "limit": 10000}
        if tok:
            p["page_token"] = tok
        j = alpaca.get(BARS_URL, p, headers=h)
        rows += [(b["t"], b["c"]) for b in (j.get("bars") or {}).get("SPY", [])]
        tok = j.get("next_page_token")
        if not tok:
            break
    s = pd.DataFrame(rows, columns=["t", "ac"])
    s["date"] = pd.to_datetime(s["t"], utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    return s.set_index("date")["ac"]


def stage_basket(w1, state, h):
    out = Path(state) / "basket.parquet"
    if out.exists():
        print("basket: done")
        return
    done = Path(w1) / "bars_done"
    if not done.exists():
        print("basket: building W1's daily bars into the study's own cache (W1's cache was evicted); resumes by batch")
        W.stage_bars(w1)
        done.write_text("ok")
    spy = spy_daily(h)
    m = spy.pct_change()
    cands = []
    f = [("date", ">=", BETA_FROM), ("date", "<=", LAST)]
    for p in W.batch_files(w1):
        u = pd.read_parquet(p, columns=["symbol", "date", "c", "ac", "dv20", "seg"], filters=f)
        if not len(u):
            continue
        u = u.sort_values(["symbol", "date"])
        g = u.groupby(["symbol", "seg"])
        u["r"] = g["ac"].pct_change()
        u["prev_c"], u["prev_dv"] = g["c"].shift(1), g["dv20"].shift(1)
        r = u.pivot_table(index="date", columns="symbol", values="r").reindex(m.index)
        b = betas(r, m).stack().rename("beta").reset_index()
        b = b.merge(u[["symbol", "date", "prev_c", "prev_dv"]], on=["symbol", "date"])
        b = b[(b["prev_c"] >= MIN_PX) & (b["prev_dv"] >= MIN_DV) & (b["date"] >= FIRST)]
        cands.append(pick_basket(b[["date", "symbol", "beta"]]))
        print(f"basket: {p.name} {len(b)} eligible rows")
    bk = pick_basket(pd.concat(cands, ignore_index=True))
    tmp = out.with_suffix(".tmp")
    bk.to_parquet(tmp)
    tmp.replace(out)
    print(f"basket: {bk['date'].nunique()} days, {len(bk)} rows")


def minute_bars(symbols, day, t0, t1, h):
    s, e = (pd.Timestamp(f"{day.date()} {t}", tz=ET).tz_convert("UTC") for t in (t0, t1))
    rows, tok = [], None
    while True:
        p = {"symbols": ",".join(symbols), "timeframe": "1Min", "start": s.isoformat(), "end": e.isoformat(),
             "feed": "sip", "adjustment": "raw", "limit": 10000}
        if tok:
            p["page_token"] = tok
        j = alpaca.get(BARS_URL, p, headers=h)
        for sym, bs in (j.get("bars") or {}).items():
            rows += [(sym, b["t"], b["o"], b["c"]) for b in bs]
        tok = j.get("next_page_token")
        if not tok:
            break
    d = pd.DataFrame(rows, columns=["symbol", "t", "o", "c"])
    d["hm"] = pd.to_datetime(d["t"]).dt.tz_convert(ET).dt.strftime("%H:%M")
    return d


def stage_minutes(state, h, deadline):
    bk = pd.read_parquet(Path(state) / "basket.parquet")
    d = Path(state) / "minutes"
    d.mkdir(exist_ok=True)
    spy_raw = None
    for y in range(FIRST.year, LAST.year + 1):
        f = d / f"m_{y}.parquet"
        if f.exists():
            continue
        if spy_raw is None:
            spy_raw = spy_close_raw(h)
        rows = []
        for day, g in bk[bk["date"].dt.year == y].groupby("date"):
            if time.time() > deadline:
                print("time budget used")
                return
            syms = sorted(g["symbol"])
            s10 = minute_bars(["SPY"], day, "09:59", "10:00", h)
            s10 = s10.loc[s10["hm"] == "09:59", "c"]
            pc = spy_raw.get(day)
            r1 = float(s10.iloc[0] / pc - 1) if len(s10) and pc else np.nan
            late = minute_bars(syms, day, "15:30", "16:00", h)
            ent = late[late["hm"] == "15:30"].set_index("symbol")["o"]
            ext = late[late["hm"] == "15:59"].set_index("symbol")["c"]
            rows += [{"date": day, "symbol": s, "r1": r1, "entry": ent.get(s), "exit": ext.get(s)} for s in syms]
        tmp = f.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp)
        tmp.replace(f)
        print(f"minutes: {y} done ({len(rows)} rows)")


def spy_close_raw(h):
    """{session date: previous session's raw SPY close}."""
    rows, tok = [], None
    while True:
        p = {"symbols": "SPY", "timeframe": "1Day", "start": str((FIRST - pd.Timedelta(days=10)).date()),
             "end": str(LAST.date()), "feed": "sip", "adjustment": "raw", "limit": 10000}
        if tok:
            p["page_token"] = tok
        j = alpaca.get(BARS_URL, p, headers=h)
        rows += [(b["t"], b["c"]) for b in (j.get("bars") or {}).get("SPY", [])]
        tok = j.get("next_page_token")
        if not tok:
            break
    s = pd.DataFrame(rows, columns=["t", "c"])
    s["date"] = pd.to_datetime(s["t"], utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    s = s.set_index("date")["c"]
    return s.shift(1).to_dict()


def stage_test(state, out):
    files = sorted((Path(state) / "minutes").glob("m_*.parquet"))
    if len(files) != LAST.year - FIRST.year + 1:
        raise SystemExit(f"minutes incomplete: {len(files)} year files")
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    funnel = {"basket rows": int(len(raw)), "days": int(raw["date"].nunique()),
              "days without SPY 10:00": int(raw.groupby("date")["r1"].first().isna().sum()),
              "rows missing a bar": int(raw[["entry", "exit"]].isna().any(axis=1).sum())}
    d = day_returns(raw)
    res = {"idea": "MKTMOM1", "count": "222 (237 with phase 1)", "funnel": funnel, "primary": verdict(d)}
    big = d[d["r1"].abs() >= 0.005]
    res["exploratory"] = {
        "abs r1 >= 0.5%": nw_mean(big["net"]) | {"days": int(len(big))},
        "up days": nw_mean(d.loc[d["r1"] > 0, "net"]), "down days": nw_mean(d.loc[d["r1"] < 0, "net"]),
        "gross (before costs)": nw_mean(np.sign(d["r1"]) * d["move"]),
        "2025": nw_mean(d.loc[pd.to_datetime(d["date"]).dt.year == 2025, "net"]),
    }
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "MKTMOM1_result.json").write_text(json.dumps(res, indent=1, default=float))
    d.to_csv(o / "MKTMOM1_days.csv", index=False)
    print(json.dumps(res, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["basket", "minutes", "test"])
    ap.add_argument("--w1", default="cache/w1")
    ap.add_argument("--state", default="cache/mktmom1")
    ap.add_argument("--out", default="research/results/MKTMOM1")
    ap.add_argument("--budget-min", type=float, default=300)
    a = ap.parse_args(argv)
    Path(a.state).mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 60 * a.budget_min
    if a.stage == "basket":
        stage_basket(a.w1, a.state, alpaca_headers())
    elif a.stage == "minutes":
        stage_minutes(a.state, alpaca_headers(), deadline)
    else:
        stage_test(a.state, a.out)


if __name__ == "__main__":
    main()
