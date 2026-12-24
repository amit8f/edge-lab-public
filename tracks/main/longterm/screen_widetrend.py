"""WIDETREND1 (research/prereg/WIDETREND1.md): follow 12-month trends, up or down, in 13 stock, bond and currency markets.

The data check runs first and stops the job before any strategy return if a series is missing or doesn't match its real fund.

Usage: python -m tracks.main.longterm.screen_widetrend [--out research/results/WIDETREND1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core import stats
from tracks.main.longterm.screen_slowmix import after_tax, describe, month_ends, monthly, on_days, part, simulate
from tracks.main.rebal1_study import HOLDOUT
from tracks.main.sector2_study import FRED, parse_fred
from tracks.main.tom1_study import etf_returns

STOCKS = {"us": None, "europe": "Europe_3_Factors_Daily", "japan": "Japan_3_Factors_Daily", "pacific": "Asia_Pacific_ex_Japan_3_Factors_Daily"}
BONDS = {"y5": ("DGS5", 5), "y10": ("DGS10", 10), "y20": ("DGS20", 20)}
FX = {"eur": ("DEXUSEU", False, "EZ"), "jpy": ("DEXJPUS", True, "JP"), "gbp": ("DEXUSUK", False, "GB"),       # True: quoted per dollar
      "cad": ("DEXCAUS", True, "CA"), "aud": ("DEXUSAL", False, "AU"), "chf": ("DEXSZUS", True, "CH")}
CLASSES = {"stocks": list(STOCKS), "bonds": list(BONDS), "currencies": list(FX)}
FUNDS = {"us": "SPY", "europe": "VGK", "japan": "EWJ", "pacific": "EPP", "y5": "IEI", "y10": "IEF", "y20": "TLT",
         "eur": "FXE", "jpy": "FXY", "gbp": "FXB", "cad": "FXC", "aud": "FXA", "chf": "FXF"}
MIN_CORR, LATEST_START, RATE_TO = 0.85, pd.Timestamp("2003-01-31"), "2025-06-01"
COST, FEE, LAGS, LOOKBACK, VOL, SCALE, SEED, DRAWS = 0.0002, 0.0085, 6, 12, 0.10, 2.0, 234, 1000
FIRST_DATA, SINCE, MIX = pd.Timestamp("1990-07-01"), pd.Timestamp("2010-01-01"), 0.30
REAL = ["DBMF", "KMLM", "CTA", "WTMF"]


# ---------- pure helpers (tested) ----------

def par_bond(y, days, years):
    """Daily total return of a par Treasury of this maturity bought at the last close. y: yields in percent by date."""
    y = (y.reindex(y.index.union(days)).ffill().reindex(days) / 100).to_numpy()
    y0, y1 = y[:-1], y[1:]
    disc = (1 + y1 / 2) ** (-2 * years)
    gap = np.diff(days.to_numpy()) / np.timedelta64(1, "D")
    return pd.Series(y0 / y1 * (1 - disc) + disc - 1 + y0 * gap / 365, index=days[1:])


def after_holes(s, days=15):
    """A series from its last gap of more than this many calendar days on, so no gap is ever filled with a stale value."""
    s = s.dropna()
    gaps = np.flatnonzero(s.index.to_series().diff().dt.days.to_numpy() > days)
    return s.iloc[gaps[-1]:] if len(gaps) else s


def currency(spot, per_dollar, rate, rf, days):
    """Daily return over T-bills of holding a currency at its own short rate. rate: percent a year by month, used from the month after."""
    s = (1 / spot if per_dollar else spot).dropna()
    s = s.reindex(s.index.union(days)).ffill().reindex(days)
    r = rate.dropna()
    r.index = r.index.to_period("M") + 1
    carry = pd.Series(r.reindex(pd.period_range(r.index[0], days[-1], freq="M")).ffill().reindex(days.to_period("M")).to_numpy(), index=days)
    return s.pct_change() + carry / 100 / 252 - rf.reindex(days)


def weights(x, classes=CLASSES, scale=SCALE):
    """{month: weights for that month}, known at the previous month's last close. x: daily returns over T-bills.
    Each class gets a third of the risk; in it, each market +-VOL / its own swing. A market joins after 12 whole months."""
    lev, ends = np.log1p(x.fillna(0)).cumsum(), month_ends(x.index)
    vol = x.ewm(com=60, min_periods=120).std() * np.sqrt(252)
    born = {c: x[c].first_valid_index() for c in x}
    out = {}
    for m in ends:
        a, b = ends.get(m - 1), ends.get(m - 1 - LOOKBACK)
        if a is None or b is None:
            continue
        ok = [c for c in x if born[c] is not None and born[c] <= x.index[b] and vol[c].iloc[a] > 0]
        live = {k: [c for c in v if c in ok] for k, v in classes.items()}
        n = sum(bool(v) for v in live.values())
        w = pd.Series(0.0, index=x.columns)
        for v in live.values():
            for c in v:
                sign = 1.0 if lev[c].iloc[a] > lev[c].iloc[b] else -1.0
                w[c] = sign * VOL / vol[c].iloc[a] / len(v) / n * scale
        out[m] = w
    return out


def sleeve(x, w, cost=COST, fee=FEE):
    """Daily return over T-bills after costs. A month's weights start at its first close, so they earn from its second session."""
    held = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    ends = month_ends(x.index)
    for m, v in w.items():
        held.iloc[ends[m - 1] + 2 if ends[m - 1] + 2 <= ends[m] else ends[m]] = v
    start = held.first_valid_index()
    held = held.ffill().loc[start:]
    moved = held.diff().abs().sum(axis=1)
    moved.iloc[0] = held.iloc[0].abs().sum()
    return (held * x.loc[start:].fillna(0)).sum(axis=1) - cost * moved - fee / 252


def by_month(d):
    return np.expm1(np.log1p(d).groupby(d.index.to_period("M")).sum())


def boot(v, draws=5000):
    v, rng = np.asarray(v, float), np.random.default_rng(SEED)
    return [float(q) for q in np.quantile(v[rng.integers(0, len(v), (draws, len(v)))].mean(1), [0.025, 0.975])]


def mean_t(m):
    o = stats.ols_hac(np.asarray(m, float), np.zeros((len(m), 0)), LAGS)
    return {"months": len(m), "mean": o["alpha"], "t": o["t"]}


def random_signs(x, w, actual):
    """Share of books with coin-flip directions, one flip a market a month, that earn at least as much."""
    rng, ends, got = np.random.default_rng(SEED), month_ends(x.index), []
    gross = pd.DataFrame({m: v.abs() for m, v in w.items()}).T
    per = x.fillna(0).groupby(x.index.to_period("M")).sum().reindex(gross.index).to_numpy()
    size = gross.to_numpy()
    for _ in range(DRAWS):
        s = size * rng.choice([-1.0, 1.0], size.shape)
        turn = np.abs(np.diff(np.vstack([np.zeros(s.shape[1]), s]), axis=0)).sum(1)
        got.append(((s * per).sum(1) - COST * turn - FEE / 12).mean())
    return {"p": float((np.array(got) >= actual).mean()), "mean": float(np.mean(got))}


def with_stocks(us, slv, rf, share=MIX):
    """Daily value of $1: 1 - share in US stocks, share in the trend book, reset monthly."""
    r = pd.concat([us.rename("s"), slv.rename("t")], axis=1).dropna()
    ends = month_ends(r.index)
    firsts = [0] + [e + 1 for e in list(ends.values())[:-1]]
    return simulate(r, rf.reindex(r.index), {f: np.array([1 - share, share]) for f in firsts}, 0, len(r) - 1)[0]


def judge(m, late, alpha, p, falls):
    """falls: {period: (mix description, holding description)}"""
    ci = boot(m)
    a, b = mean_t(m), mean_t(late)
    mix = all(x["sharpe"] > h["sharpe"] and x["largest_fall"] < h["largest_fall"] for x, h in falls.values())
    c = {"1_t3": a["mean"] > 0 and a["t"] >= 3 and ci[0] > 0, "2_factor_alpha": alpha["alpha"] > 0 and alpha["t"] >= 2,
         "3_since_2010": b["mean"] > 0 and b["t"] >= 1, "4_beats_random": p < 0.01, "5_helps_stocks": mix}
    near = a["mean"] > 0 and a["t"] >= 1.5 and b["mean"] > 0 and mix
    return {**a, "ci95": ci, "since_2010": b, "conditions": c, "verdict": "PASS" if all(c.values()) else "NEAR-MISS (rule 19)" if near else "FAILED"}


# ---------- data ----------

def fred(name):
    g = requests.get(FRED.format(name), timeout=60)
    g.raise_for_status()
    return parse_fred(g.text, name).dropna()


def short_rate(cc):
    """The overnight rate, and the 3-month one where it's missing (both FRED/OECD, monthly)."""
    got = None
    for n in (f"IRSTCI01{cc}M156N", f"IR3TIB01{cc}M156N"):
        try:
            s = fred(n)
        except (requests.HTTPError, ValueError):
            print(f"[widetrend] {n}: not available")
            continue
        got = s if got is None else got.combine_first(s)
    return got


def load():
    us, sha = stats.fetch_french(stats.FF5 + "_daily")
    us.index = pd.DatetimeIndex(us.index)
    us = us[(us.index >= FIRST_DATA) & (us.index < HOLDOUT)]
    days, rf, shas = us.index, us["RF"], {"us": sha}
    x = {"us": us["Mkt-RF"]}
    for k, name in STOCKS.items():
        if name:
            f, shas[k] = stats.fetch_french(name)
            f.index = pd.DatetimeIndex(f.index)
            x[k] = on_days((f["Mkt-RF"] + f["RF"])[lambda s: s.index < HOLDOUT], days) - rf
    for k, (name, years) in BONDS.items():
        y = after_holes(fred(name))
        x[k] = par_bond(y, days[days >= y.index[0]], years) - rf
    rates = {}
    for k, (name, per_dollar, cc) in FX.items():
        rate = short_rate(cc)
        rates[k] = [str(rate.index[0].date()), str(rate.index[-1].date())]
        x[k] = currency(after_holes(fred(name)), per_dollar, rate, rf, days)
    return pd.DataFrame(x).reindex(days)[[c for v in CLASSES.values() for c in v]], rf, shas, rates


def data_check(x, rates):
    out = {}
    for c in x:
        v = x[c].dropna()
        five = pd.concat([v, etf_returns(FUNDS[c]).rename("fund")], axis=1).dropna().rolling(5).sum().dropna()
        out[c] = {"from": str(v.index[0].date()), "to": str(v.index[-1].date()), "holes": int(x[c].loc[v.index[0]:].isna().sum()),
                  "corr_5day": float(five.corr().iloc[0, 1]), "days": len(five)}
        out[c]["short_rate"] = rates.get(c)
        fresh = c not in rates or rates[c][1] >= RATE_TO
        out[c]["ok"] = bool(fresh and out[c]["corr_5day"] >= MIN_CORR and v.index[0] <= LATEST_START and v.index[-1] >= HOLDOUT - pd.Timedelta(days=10) and out[c]["holes"] == 0)
    return out


# ---------- job ----------

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    x, rf, shas, rates = load()
    chk = data_check(x, rates)
    res = {"idea": "WIDETREND1", "count": "234 (249 with phase 1)", "sha256": shas, "data_check": chk}
    if not all(v["ok"] for v in chk.values()):
        res["stopped"] = "data check failed; no strategy return was computed"
    else:
        (ff5, s1), (umd, s2) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
        shas.update(ff5=s1, umd=s2)
        w = weights(x)
        d = sleeve(x, w)
        whole = lambda s: s[s.index.to_period("M") > s.index[0].to_period("M")]     # the first month is partly in cash
        d = whole(d)
        m = by_month(d)
        us = (x["us"] + rf).reindex(d.index)
        total = d + rf.reindex(d.index)
        hold, book = (1 + us).cumprod(), (1 + total).cumprod()
        mix = with_stocks(us, total, rf)
        late = lambda e: part(e, SINCE, HOLDOUT)
        falls = {"all": (describe(mix, rf), describe(hold, rf)), "since_2010": (describe(late(mix), rf), describe(late(hold), rf))}
        rnd = random_signs(x, w, float(m.mean()))
        res |= judge(m, m[m.index >= SINCE.to_period("M")], stats.factor_alpha(m, m.index, ff5, umd, LAGS), rnd["p"], falls)
        res["factor_alpha"], res["random"] = stats.factor_alpha(m, m.index, ff5, umd, LAGS), rnd
        res["deflated_sharpe"] = stats.deflated_sharpe(m, 249)
        year = lambda e: {int(y): float(v) for y, v in (1 + monthly(e)).groupby(monthly(e).index.year).prod().sub(1).items()}
        only = lambda k: whole(sleeve(x[CLASSES[k]], weights(x[CLASSES[k]], {k: CLASSES[k]})))
        flat = {}
        for mth, v in w.items():
            on = {k: [c for c in cs if v[c] != 0] for k, cs in CLASSES.items()}
            n = sum(bool(cs) for cs in on.values())
            flat[mth] = pd.Series({c: (float(v[c] > 0) / len(on[k]) / n if c in on[k] else 0.0) for k, cs in CLASSES.items() for c in cs})[x.columns]
        self_made = (1 + whole(sleeve(x, flat, fee=0.0)) + rf.reindex(d.index)).cumprod()
        real = {}
        for s in REAL:
            f = etf_returns(s)
            f = f[f.index < HOLDOUT]
            e, h = (1 + f).cumprod(), (1 + us.reindex(f.index).fillna(0)).cumprod()
            both = pd.concat([by_month(f), by_month(total.reindex(f.index).fillna(0))], axis=1).iloc[1:]
            real[s] = {"from": str(f.index[0].date()), "fund": describe(e, rf), "holding_stocks": describe(h, rf), "corr_with_book_monthly": float(both.corr().iloc[0, 1])}
        res["reported"] = {"book": describe(book, rf), "hold": falls["all"][1], "mix_70_30": falls["all"][0], "since_2010": {"book": describe(late(book), rf), "hold": falls["since_2010"][1], "mix_70_30": falls["since_2010"][0]},
                           "after_tax_growth": {"mix_70_30": after_tax(mix, True), "hold": after_tax(hold, False), "self_made_long_only": after_tax(self_made, True)},
                           "self_made_long_only": {"all": describe(self_made, rf), "since_2010": describe(late(self_made), rf)},
                           "classes": {k: {**mean_t(by_month(only(k))), "since_2010": mean_t(by_month(only(k)[SINCE:]))} for k in CLASSES},
                           "no_fee": mean_t(by_month(whole(sleeve(x, w, fee=0.0)))), "costs_x5": mean_t(by_month(whole(sleeve(x, w, cost=5 * COST)))),
                           "gross_exposure": float(np.mean([v.abs().sum() for v in w.values()])), "by_year": {"book": year(book), "hold": year(hold), "mix_70_30": year(mix)},
                           "real_funds": real}
    (out / "WIDETREND1_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results/WIDETREND1")
    ap.add_argument("--cache")                      # the study job passes these two; nothing here is cached
    ap.add_argument("--budget-min")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
