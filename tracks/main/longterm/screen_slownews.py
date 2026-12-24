"""SLOWNEWS1 (research/prereg/SLOWNEWS1.md): monthly ranking on six months of Benzinga headlines with a ridge text model.

Usage: python -m tracks.main.longterm.screen_slownews --cache cache/m4 [--out research/results/SLOWNEWS1]
Needs the headline months in <cache>/news (deploy/news_restore.sh). Writes summaries only, never a headline.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from core import stats
from tracks.main import m3_screen as M3
from tracks.news import lm

FIRST_MONTH, LAST_MONTH = "2017-01", "2025-08"         # M3's panel has its first full month-end in 2017-01
FIRST_FIT, FIRST_TEST = 2018, pd.Timestamp("2019-01-01")
TOP_N, LOOKBACK, COST, SEED = 50, 6, 0.0041, 20261224
IBKR_20 = 0.0028                          # 2 x $0.35 on $250
MIN_STOCKS, ALPHAS = 100, (1.0, 10.0, 100.0, 1000.0)
MAX_AUC_GAP = 0.10
DEDUP_DAYS = 3
TOKEN = r"(?u)\b[a-z][a-z&'-]+\b|#"


# ---------- pure helpers (tested) ----------

def clean(h):
    return " ".join(re.sub(r"\$?\d[\d,.]*%?", " # ", str(h or "").lower()).split())


def signal_month(days, month_ends):
    """First month-end on or after each day (NaT after the last one)."""
    me = pd.DatetimeIndex(month_ends)
    k = me.searchsorted(pd.DatetimeIndex(days))
    return pd.DatetimeIndex([me[i] if i < len(me) else pd.NaT for i in k])


def documents(articles, month_ends):
    """articles (created_at, headline, symbols) -> one row per (symbol, date): text, LM positive minus negative words."""
    a = articles[articles["symbols"].fillna("").ne("") & ~articles["symbols"].fillna("").str.contains(",")]
    a = a[a["headline"].fillna("").str.strip().ne("")]
    t = pd.to_datetime(a["created_at"], utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)
    d = pd.DataFrame({"symbol": a["symbols"].to_numpy(), "t": t.to_numpy(), "text": a["headline"].map(clean).to_numpy()})
    d["key"] = [hashlib.sha1(x.encode()).hexdigest()[:16] for x in d["text"]]
    d = d.sort_values(["symbol", "key", "t"])
    gap = d.groupby(["symbol", "key"])["t"].diff()
    d = d[~(gap <= pd.Timedelta(days=DEDUP_DAYS))]
    d["date"] = signal_month(d["t"].dt.normalize(), month_ends)
    d = d.dropna(subset=["date"]).sort_values("t")
    neg, pos = lm.lists()
    w = [[x.upper() for x in lm.TOKEN.findall(s)] for s in d["text"]]
    d["tone"] = [sum(x in pos for x in s) - sum(x in neg for x in s) for s in w]
    return d.groupby(["symbol", "date"], sort=True).agg(text=("text", " . ".join), tone=("tone", "sum"),
                                                        n=("text", "size")).reset_index()


class TextModel:
    """Ridge on log-count x idf documents of unit length; terms limited to those seen in enough training stocks."""

    def __init__(self, counts, y, stock, alpha):
        b = (counts > 0).astype(np.float64)
        g = sp.csr_matrix((np.ones(len(stock)), (pd.factorize(stock)[0], np.arange(len(stock)))))
        stocks = np.asarray(((g @ b) > 0).sum(axis=0)).ravel()
        self.keep = np.flatnonzero(stocks >= MIN_STOCKS)
        df = np.asarray(b[:, self.keep].sum(axis=0)).ravel()
        self.idf = np.log((1 + counts.shape[0]) / (1 + df)) + 1
        self.m = Ridge(alpha=alpha, solver="sparse_cg", random_state=SEED).fit(self._x(counts), y)

    def _x(self, counts):
        x = counts[:, self.keep].astype(np.float64).tocsr()
        x.data = np.log1p(x.data)
        x = x @ sp.diags(self.idf)
        n = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        return sp.diags(1 / np.where(n > 0, n, 1)) @ x

    def predict(self, counts):
        return self.m.predict(self._x(counts)) - self.m.intercept_


def rank_ic(pred, y, date):
    d = pd.DataFrame({"p": pred, "y": y, "d": np.asarray(date)})
    return float(d.groupby("d").apply(lambda g: g["p"].rank().corr(g["y"].rank()), include_groups=False).mean())


def pick_alpha(counts, y, stock, date, alphas=ALPHAS):
    """Best mean monthly rank correlation on the last quarter of the months, fitted on the months before."""
    months = np.unique(date)
    cut = months[len(months) - max(1, len(months) // 4)]
    a, b = np.flatnonzero(date < cut), np.flatnonzero(date >= cut)
    ics = {al: rank_ic(TextModel(counts[a], y[a], stock[a], al).predict(counts[b]), y[b], date[b]) for al in alphas}
    return max(ics, key=ics.get), ics


def rolling_score(docs, col, dates, lookback=LOOKBACK):
    """(symbol, date) score: mean of `col` over the last `lookback` month-ends, 0 where a month has no document; only
    stocks with at least one document in the window."""
    w = docs.pivot(index="date", columns="symbol", values=col).reindex(pd.DatetimeIndex(dates))
    has = w.notna().rolling(lookback, min_periods=1).sum() > 0
    s = w.fillna(0.0).rolling(lookback, min_periods=lookback).mean().where(has)
    s = s.rename_axis(index="date", columns="symbol").stack().rename("score")
    return s.reset_index()


def series(uni, col, n=TOP_N, ret="ret1", seed=None, bottom=False, extra=0.0):
    """Per month: the picks' mean return, the universe's, the share of names replaced and the net excess."""
    rows, prev = [], set()
    for t, g in uni.groupby("date", sort=True):
        s = g.dropna(subset=[col])
        if seed is not None:
            s = s.sort_values("symbol")
            top = s.iloc[np.random.default_rng(seed + t.toordinal()).choice(len(s), size=min(n, len(s)), replace=False)]
        else:
            top = s.sort_values([col, "symbol"], ascending=[bottom, True]).head(n)
        if not top[ret].notna().any():
            continue
        names = set(top["symbol"])
        turn = len(names - prev) / len(names)
        prev = names
        rows.append({"date": t, "picks": top[ret].mean(), "universe": g[ret].mean(), "turnover": turn,
                     "excess": top[ret].mean() - g[ret].mean() - turn * (COST + extra),
                     "own": top[ret].mean() - turn * (COST + extra), "gross": top[ret].mean() - g[ret].mean()})
    return pd.DataFrame(rows)


def summ(x, lags=3):
    return M3.summary(pd.DataFrame({"excess": np.asarray(x, float)}), lags)


# ---------- walk-forward ----------

def walk(docs, counts, labels, years):
    """At-the-time predictions for every document of `years` (each year's model sees only months whose return was known
    before that year), plus training and test AUC and the last model."""
    lab = docs.merge(labels, on=["symbol", "date"], how="left")["y"].to_numpy(float)
    date, stock = docs["date"].to_numpy(), docs["symbol"].to_numpy()
    month_ends = np.unique(date)
    pred, info, aucs, model = np.full(len(docs), np.nan), {}, [], None
    for yr in years:
        start = np.datetime64(f"{yr}-01-01")
        known = month_ends[:-1][month_ends[1:] < start]          # a month's return is known at the next month-end
        tr = np.flatnonzero(np.isin(date, known) & np.isfinite(lab))
        te = np.flatnonzero((date >= start) & (date < np.datetime64(f"{yr + 1}-01-01")))
        al, ics = pick_alpha(counts[tr], lab[tr], stock[tr], date[tr])
        model = TextModel(counts[tr], lab[tr], stock[tr], al)
        pred[te] = model.predict(counts[te])
        ok = te[np.isfinite(lab[te])]
        a_in = roc_auc_score(lab[tr] > 0, model.predict(counts[tr]))
        a_out = roc_auc_score(lab[ok] > 0, pred[ok])
        info[int(yr)] = {"train_docs": int(len(tr)), "terms": int(len(model.keep)), "alpha": al,
                         "validation_ic": {str(k): v for k, v in ics.items()}, "auc_train": a_in, "auc_test": a_out,
                         "rank_ic_test": rank_ic(pred[ok], lab[ok], date[ok])}
        if yr >= FIRST_TEST.year:
            aucs.append((a_in, a_out, len(ok)))
        print(f"[walk] {yr}: {info[int(yr)]}", flush=True)
    w = np.array([a[2] for a in aucs], float)
    gap = float(np.average([a[0] - a[1] for a in aucs], weights=w))
    return pred, info, gap, model


def result(uni, docs, spy_ret, factors, replication, gap, both):
    """Everything after the model: uni has date, symbol, ret1, ret3, mcap; docs has pred and tone."""
    dates = sorted(set(docs["date"]) | set(uni["date"]))
    u = uni[["symbol", "date", "ret1", "ret3", "mcap"]].copy()        # M3's panel has a "score" of its own
    for name, col, back in (("score", "pred", LOOKBACK), ("tone6", "tone", LOOKBACK), ("score1", "pred", 1)):
        s = rolling_score(docs, col, dates, back).rename(columns={"score": name})
        u = u.merge(s, on=["symbol", "date"], how="left")
    u = u[u["date"] >= FIRST_TEST]
    u1 = u[u["date"].isin(u.loc[u["ret1"].notna(), "date"].unique())]
    ex = series(u1, "score")
    ff5, umd = factors
    alpha = stats.factor_alpha(ex["excess"], stats.month_after(ex["date"]), ff5, umd, 3)
    prim = summ(ex["excess"])
    prim |= {"factor_alpha": alpha, "deflated_sharpe": stats.deflated_sharpe(ex["excess"], both)}
    checks = {"screen": stats.screen_pass(prim, alpha), "replication": bool(replication["passes"]),
              "not_overfit": bool(gap <= MAX_AUC_GAP)}
    tone, rnd = series(u1, "tone6"), series(u1, "score", seed=SEED)
    big = u1[u1.groupby("date")["mcap"].rank(ascending=False) <= 500]
    pool = u1[u1["score"].notna()].groupby("date")["ret1"].mean() - u1.groupby("date")["ret1"].mean()
    n10 = {t: max(1, int(g["score"].notna().sum() // 10)) for t, g in u1.groupby("date")}
    ls = [g.nlargest(n10[t], "score")["ret1"].mean() - g.nsmallest(n10[t], "score")["ret1"].mean()
          for t, g in u1.groupby("date")]
    u3 = u[u["date"].isin(u.loc[u["ret3"].notna(), "date"].unique())]
    t20 = series(u1, "score", n=20, extra=IBKR_20)
    rep = {"primary": prim, "checks": checks, "verdict": "passed" if all(checks.values()) else "failed",
           "gross_excess": summ(ex["gross"]), "turnover": float(ex["turnover"].mean()),
           "own_net_per_month": float(ex["own"].mean()), "minus_spy": summ(ex["own"] - ex["date"].map(spy_ret)),
           "control_random": summ(rnd["excess"]), "picks_minus_random": summ(ex["excess"] - rnd["excess"]),
           "rival_tone": summ(tone["excess"]), "picks_minus_tone": summ(ex["excess"] - tone["excess"]),
           "months": int(len(ex)), "scored_per_month": float(u1.groupby("date")["score"].count().mean()),
           "universe_per_month": float(u1.groupby("date").size().mean()),
           "exploratory": {"one_month_of_news": summ(series(u1, "score1")["excess"]),
                           "hold_3m": summ(series(u3, "score", ret="ret3")["excess"], 5),
                           "top20_ibkr_minimum": summ(t20["excess"]),
                           "largest_500": summ(series(big, "score")["excess"]),
                           "top_minus_bottom_tenth_gross": summ(ls),
                           "all_scored_minus_universe": float(pool.mean()),
                           "per_year": ex.groupby(ex["date"].dt.year)["excess"].mean().to_dict()}}
    return rep


def run(cache, out):
    cache, out = Path(cache), Path(out)
    p = M3.prepare(cache)
    uni = p["uni"]
    s1 = uni[uni["date"].isin(p["ends1"].keys())]
    (ff5, sha5), (umd, shau) = stats.fetch_french(stats.FF5), stats.fetch_french(stats.UMD)
    replication = M3.replication(s1, ff5, umd)
    print("REPLICATION", json.dumps(replication), flush=True)
    me = sorted(pd.Timestamp(t) for t in uni["date"].unique())
    if me[0].to_period("M") != pd.Period(FIRST_MONTH, "M"):
        raise SystemExit(f"the panel starts in {me[0]:%Y-%m}, the registration says {FIRST_MONTH}")
    parts = []
    for per in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        parts.append(pd.read_parquet(cache / "news" / f"news_{per}.parquet", columns=["created_at", "headline", "symbols"]))
        parts[-1] = parts[-1][~parts[-1]["symbols"].fillna("").str.contains(",")]
    docs = documents(pd.concat(parts, ignore_index=True), me)
    del parts
    y = s1.dropna(subset=["ret1"])
    labels = y[["symbol", "date"]].assign(y=y.groupby("date")["ret1"].rank(pct=True) - 0.5)
    vec = CountVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=MIN_STOCKS, lowercase=False, dtype=np.int32)
    counts = vec.fit_transform(docs["text"]).tocsr()
    funnel = p["funnel"] | {"documents": int(len(docs)), "headlines": int(docs["n"].sum()), "terms": int(counts.shape[1]),
                            "labelled_documents": int(docs.merge(labels, on=["symbol", "date"]).shape[0])}
    print("FUNNEL", json.dumps(funnel), flush=True)
    docs["pred"], info, gap, model = walk(docs, counts, labels, range(FIRST_FIT, 2026))
    docs = docs.dropna(subset=["pred"])
    spy = p["spy"]
    spy_ret = {t: M3.forward(spy, np.zeros(len(spy)), spy.index.get_loc(t), e) for t, e in p["ends1"].items()}
    p2, both = 229, 244                   # this registration's own count (prereg)
    rep = {"idea": "SLOWNEWS1", "prereg": "research/prereg/SLOWNEWS1.md", "phase2_count": p2, "phase1_plus_phase2": both,
           "replication": replication, "ff5_sha256": sha5, "umd_sha256": shau, "funnel": funnel, "models": info,
           "auc_gap_train_minus_test": gap}
    rep |= result(uni, docs, spy_ret, (ff5, umd), replication, gap, both)
    names, w = vec.get_feature_names_out()[model.keep], model.m.coef_
    o = np.argsort(w)
    rep["words"] = {"lowest": list(names[o[:15]]), "highest": list(names[o[::-1][:15]])}
    out.mkdir(parents=True, exist_ok=True)
    (out / "SLOWNEWS1_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="research/results/SLOWNEWS1")
    ap.add_argument("--budget-min", type=float, default=0, help="unused; study.yml passes it")
    a = ap.parse_args()
    run(a.cache, a.out)


if __name__ == "__main__":
    main()
