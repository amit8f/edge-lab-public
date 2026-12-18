"""REACT1 (research/prereg/REACT1.md): which 8% intraday moves are worth reacting to?

Stages (cache under <state>, resumable):
  events  - from W1's daily bars (MKTMOM1's rebuilt copy, read only): every main/penny stock-day whose high or low
            reached 8% from the previous raw close, 2019-01-02..2025-09-30, with daily inputs.
  minutes - one-minute SIP raw bars per event day: first touch, entry 5 (and 1) minutes later, 15:59 close, volume
            to the touch, SPY's move to the touch. One month file at a time.
  fit     - LightGBM on 2019-2022, trade cut chosen on 2023 -> research/results/REACT1/REACT1_choice.json.
  test    - the one look on 2024-01-02..2025-09-30 -> REACT1_result.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import alpaca
from core.env import alpaca_headers
from tracks.main import mktmom1_study as MK
from tracks.news import nx1_study as N1
from tracks.news import w1_data as W

ET = "America/New_York"
FIRST, LAST = pd.Timestamp("2019-01-02"), pd.Timestamp("2025-09-30")
TRAIN_END, CHOICE_YEAR, TEST_FIRST = pd.Timestamp("2022-12-31"), 2023, pd.Timestamp("2024-01-02")
SIZE, LAST_TOUCH, DELAY, WAIT = 0.08, "15:00", 5, 10
CUTS = [0.0, 0.0025, 0.005, 0.01, 0.02]
MIN_TRADES, SEED = 100, 223
FEATS = ["main", "log_px", "log_dv", "s", "min_touch", "gap_s", "open_touch_s", "relvol", "spy_s", "prev_ret_s",
         "vol20", "slip_s"]
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=200, random_state=SEED,
              verbose=-1)


# ---------- pure helpers (tested) ----------

def daily_events(u):
    """W1 daily rows of one batch -> 8% event rows with daily inputs (all known before the session)."""
    u = u.sort_values(["symbol", "date"]).copy()
    g = u.groupby(["symbol", "seg"])
    u["prev_c"], u["prev_dv"] = g["c"].shift(1), g["dv20"].shift(1)
    u["ratio"] = u["ac"] / u["c"]
    u["ratio_chg"] = (u["ratio"] / g["ratio"].shift(1) - 1).abs()
    r = g["ac"].pct_change()
    u["prev_ret"] = r.groupby([u["symbol"], u["seg"]]).shift(1)
    u["vol20"] = r.groupby([u["symbol"], u["seg"]]).transform(lambda x: x.shift(1).rolling(20, min_periods=15).std())
    main = (u["prev_c"] >= 5) & (u["prev_dv"] >= 5e6)
    penny = (u["prev_c"] >= 1) & (u["prev_c"] < 5) & (u["prev_dv"] >= 1e6)
    hit = (u["h"] >= u["prev_c"] * (1 + SIZE)) | (u["l"] <= u["prev_c"] * (1 - SIZE))
    ok = hit & (main | penny) & (u["ratio_chg"] < 0.01) & u["date"].between(FIRST, LAST)
    e = u[ok].assign(main=main[ok].astype(int))
    return e[["symbol", "date", "o", "prev_c", "prev_dv", "prev_ret", "vol20", "main"]]


def event_row(b, ev, spy, spy_prev, delay=DELAY):
    """One event from its one-minute bars b (t UTC, o h l c v, sorted) -> touch, entries, close and inputs, or None."""
    if b is None or b.empty:
        return None
    pc = ev["prev_c"]
    up = b.index[b["h"] >= pc * (1 + SIZE)]
    dn = b.index[b["l"] <= pc * (1 - SIZE)]
    if not len(up) and not len(dn):
        return None
    iu, idn = (up[0] if len(up) else None), (dn[0] if len(dn) else None)
    if idn is None or (iu is not None and iu <= idn):
        i, s, tpx = iu, 1, pc * (1 + SIZE)
    else:
        i, s, tpx = idn, -1, pc * (1 - SIZE)
    tt = b.loc[i, "t"]
    et = tt.tz_convert(ET)
    if et.strftime("%H:%M") > LAST_TOUCH:
        return None
    out = {"symbol": ev["symbol"], "date": ev["date"], "s": s, "touch_t": tt, "touch_px": tpx}
    for k, name in ((delay, "entry"), (1, "entry1")):
        w = b[(b["t"] >= tt + pd.Timedelta(minutes=k + 1)) & (b["t"] <= tt + pd.Timedelta(minutes=k + 1 + WAIT))]
        out[name] = float(w["o"].iloc[0]) if len(w) else np.nan
    last = b[b["t"].dt.tz_convert(ET).dt.strftime("%H:%M") <= "15:59"]
    out["close"] = float(last["c"].iloc[-1]) if len(last) else np.nan
    o = float(b["o"].iloc[0])
    sp = spy[spy["t"] <= tt]
    adv = ev["prev_dv"] / pc
    out.update({
        "main": ev["main"], "log_px": np.log(pc), "log_dv": np.log(ev["prev_dv"]),
        "min_touch": (et - et.normalize()).total_seconds() / 60 - 570,
        "gap_s": s * (o / pc - 1), "open_touch_s": s * (tpx / o - 1),
        "relvol": float(b.loc[:i, "v"].sum()) / adv if adv > 0 else np.nan,
        "spy_s": s * (float(sp["c"].iloc[-1]) / spy_prev - 1) if len(sp) and spy_prev else np.nan,
        "prev_ret_s": s * ev["prev_ret"] if pd.notna(ev["prev_ret"]) else np.nan, "vol20": ev["vol20"],
        "slip_s": s * (out["entry"] / tpx - 1) if np.isfinite(out["entry"]) else np.nan,
        "prev_c": pc})
    return out


def outcomes(f):
    """Gross move entry->close in the move's direction and the costs of continuing or fading it."""
    f = f.dropna(subset=["entry", "close"]).copy()
    f = f[f["entry"] > 0]
    f["gross"] = f["s"] * (f["close"] / f["entry"] - 1)
    one = np.ones(len(f))
    f["cost_cont"] = N1.cost_frac(f["entry"].to_numpy(), (f["s"] < 0).to_numpy(), one)
    f["cost_fade"] = N1.cost_frac(f["entry"].to_numpy(), (f["s"] > 0).to_numpy(), one)
    f["net_cont"] = f["gross"] - f["cost_cont"]
    f["net_fade"] = -f["gross"] - f["cost_fade"]
    return f


def trades(f, pred, cut):
    """Rows the rule trades and their net: continue when pred - cost >= cut, fade when -pred - cost >= cut."""
    f = f.assign(pred=pred)
    cont = f["pred"] - f["cost_cont"] >= cut
    fade = (-f["pred"] - f["cost_fade"] >= cut) & ~cont
    t = pd.concat([f[cont].assign(side="continue", net=f.loc[cont, "net_cont"]),
                   f[fade].assign(side="fade", net=f.loc[fade, "net_fade"])])
    return t.sort_values(["date", "touch_t"])


def choose_cut(f, pred, cuts=CUTS, min_trades=MIN_TRADES):
    rows = []
    for c in cuts:
        t = trades(f, pred, c)
        rows.append({"cut": c, "trades": int(len(t)), "mean_net": float(t["net"].mean()) if len(t) else None})
    ok = [r for r in rows if r["trades"] >= min_trades]
    best = max(ok, key=lambda r: (r["mean_net"], r["cut"])) if ok else None
    return (best["cut"] if best else None), rows


def daily_with_control(t, f, seed=SEED):
    """Per-day mean net of trades, and a same-day random control: as many of that day's events, picked at random,
    traded in the move's direction."""
    rng = np.random.default_rng(seed)
    by_day = {d: g for d, g in f.groupby("date")}
    rows = []
    for d, g in t.groupby("date"):
        pool = by_day[d]
        k = min(len(g), len(pool))
        pick = pool.iloc[rng.choice(len(pool), size=k, replace=False)]
        rows.append({"date": d, "net": g["net"].mean(), "ctrl": pick["net_cont"].mean(), "n": len(g)})
    return pd.DataFrame(rows)


# ---------- stages ----------

def stage_events(w1, state):
    out = Path(state) / "events.parquet"
    if out.exists():
        print("events: done")
        return
    f = [("date", ">=", FIRST - pd.Timedelta(days=60)), ("date", "<=", LAST)]
    parts = []
    for p in W.batch_files(w1):
        u = pd.read_parquet(p, columns=["symbol", "date", "o", "h", "l", "c", "ac", "dv20", "seg"], filters=f)
        if len(u):
            parts.append(daily_events(u))
    ev = pd.concat(parts, ignore_index=True).sort_values(["date", "symbol"])
    tmp = out.with_suffix(".tmp")
    ev.to_parquet(tmp)
    tmp.replace(out)
    print(f"events: {len(ev)} stock-days on {ev['date'].nunique()} sessions")


def bars(symbols, day, h, chunk=200):
    s = pd.Timestamp(f"{day.date()} 09:30", tz=ET).tz_convert("UTC")
    e = pd.Timestamp(f"{day.date()} 16:00", tz=ET).tz_convert("UTC")
    rows = []
    for i in range(0, len(symbols), chunk):
        tok = None
        while True:
            p = {"symbols": ",".join(symbols[i:i + chunk]), "timeframe": "1Min", "start": s.isoformat(),
                 "end": e.isoformat(), "feed": "sip", "adjustment": "raw", "limit": 10000}
            if tok:
                p["page_token"] = tok
            j = alpaca.get(MK.BARS_URL, p, headers=h)
            for sym, bs in (j.get("bars") or {}).items():
                rows += [(sym, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in bs]
            tok = j.get("next_page_token")
            if not tok:
                break
    d = pd.DataFrame(rows, columns=["symbol", "t", "o", "h", "l", "c", "v"])
    d["t"] = pd.to_datetime(d["t"], utc=True)
    return d


def stage_minutes(state, h, deadline):
    ev = pd.read_parquet(Path(state) / "events.parquet")
    d = Path(state) / "minutes"
    d.mkdir(exist_ok=True)
    spy_prev = MK.spy_close_raw(h)
    for m, mg in ev.groupby(ev["date"].dt.to_period("M")):
        f = d / f"m_{m}.parquet"
        if f.exists():
            continue
        if time.time() > deadline:
            print("time budget used")
            return
        rows = []
        for day, g in mg.groupby("date"):
            b = bars(sorted(g["symbol"]) + ["SPY"], day, h)
            spy = b[b["symbol"] == "SPY"].sort_values("t")
            by = {s: x.sort_values("t").reset_index(drop=True) for s, x in b.groupby("symbol")}
            for ev_row in g.to_dict("records"):
                r = event_row(by.get(ev_row["symbol"]), ev_row, spy, spy_prev.get(day))
                if r:
                    rows.append(r)
        tmp = f.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp)
        tmp.replace(f)
        print(f"minutes: {m} {len(rows)} touches")


def load(state):
    files = sorted((Path(state) / "minutes").glob("m_*.parquet"))
    months = pd.period_range(FIRST, LAST, freq="M")
    if len(files) != len(months):
        raise SystemExit(f"minutes incomplete: {len(files)} of {len(months)} months")
    f = pd.concat([pd.read_parquet(x) for x in files], ignore_index=True)
    f["date"] = pd.to_datetime(f["date"])
    return outcomes(f)


def model():
    import lightgbm as lgb
    return lgb.LGBMRegressor(**PARAMS)


def stage_fit(state, out):
    f = load(state)
    tr = f[f["date"] <= TRAIN_END]
    ch = f[f["date"].dt.year == CHOICE_YEAR]
    mdl = model().fit(tr[FEATS], tr["gross"])
    mdl.booster_.save_model(str(Path(state) / "react1_model.txt"))
    cut, rows = choose_cut(ch, mdl.predict(ch[FEATS]))
    res = {"idea": "REACT1", "train_events": int(len(tr)), "choice_events": int(len(ch)), "cut": cut, "grid": rows,
           "naive_continue_2023_net": float(ch["net_cont"].mean()),
           "importance": dict(zip(FEATS, [int(x) for x in mdl.feature_importances_]))}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "REACT1_choice.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def stage_test(state, out):
    import lightgbm as lgb
    choice = json.loads((Path(out) / "REACT1_choice.json").read_text())
    f = load(state)
    te = f[f["date"] >= TEST_FIRST]
    res = {"idea": "REACT1", "count": "223 (238 with phase 1)", "cut": choice["cut"], "test_events": int(len(te)),
           "naive_continue_net": MK.nw_mean(te.groupby("date")["net_cont"].mean())}
    if choice["cut"] is None:
        res.update({"pass": False, "why": "no cut reached 100 trades in 2023"})
    else:
        pred = lgb.Booster(model_file=str(Path(state) / "react1_model.txt")).predict(te[FEATS])
        t = trades(te, pred, choice["cut"])
        d = daily_with_control(t, te)
        v = MK.verdict(d)
        yrs = v["years"]
        v["rules"].pop("4 of 7 years positive")
        v["rules"][">= 100 trades"] = len(t) >= MIN_TRADES
        v["rules"]["2024 and 2025 positive"] = yrs.get(2024, -1) > 0 and yrs.get(2025, -1) > 0
        v["pass"] = all(v["rules"].values())
        res.update({"trades": int(len(t)), "per_trade_net": float(t["net"].mean()), "primary": v,
                    "exploratory": {
                        "continue only": MK.nw_mean(t.loc[t.side == "continue"].groupby("date")["net"].mean()),
                        "fade only": MK.nw_mean(t.loc[t.side == "fade"].groupby("date")["net"].mean()),
                        "main only": MK.nw_mean(t.loc[t["main"] == 1].groupby("date")["net"].mean()),
                        "penny only": MK.nw_mean(t.loc[t["main"] == 0].groupby("date")["net"].mean()),
                        "first 6 a day": MK.nw_mean(t.groupby("date").head(6).groupby("date")["net"].mean())}})
        t.drop(columns=["touch_t"]).to_csv(Path(out) / "REACT1_trades.csv", index=False)
    (Path(out) / "REACT1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["events", "minutes", "fit", "test"])
    ap.add_argument("--w1", default="cache/mktmom1/src")
    ap.add_argument("--state", default="cache/react1")
    ap.add_argument("--out", default="research/results/REACT1")
    ap.add_argument("--budget-min", type=float, default=320)
    a = ap.parse_args(argv)
    Path(a.state).mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 60 * a.budget_min
    if a.stage == "events":
        stage_events(a.w1, a.state)
    elif a.stage == "minutes":
        stage_minutes(a.state, alpaca_headers(), deadline)
    elif a.stage == "fit":
        stage_fit(a.state, a.out)
    else:
        stage_test(a.state, a.out)


if __name__ == "__main__":
    main()
