"""LLMQ1 (research/prereg/LLMQ1.md): Llama 3.1 8B answers 20 fixed yes/no questions about each NX3 pre-open event's
first headline; a ridge model on the answers (fit 2022-2023) trades a 3+3 book on 2024-01..2025-09.

Stages (llmq1 workflow):
  items   NX3's real pre-open events 2022-01..2025-09 -> their first counted headline, ticker and name masked
          (cache only: headline text never leaves the Actions cache)
  answer  one shard of the items: P(yes) for each question from the model's yes/no next-token scores, written
          to answers_<shard>.parquet (numbers only); resumable, rerun until every shard is done
  test    one look: ridge on 2022-2023, the 3+3 book and its random control on 2024-01..2025-09
          -> research/results/LLMQ1/LLMQ1_result.json

    python -m tracks.news.llmq1_study --stage items --cache cache/nx1 --state cache/llmq1
    python -m tracks.news.llmq1_study --stage answer --state cache/llmq1 --answers ans --shard 0 --model m.gguf
    python -m tracks.news.llmq1_study --stage test --cache cache/nx1 --answers ans --out research/results/LLMQ1
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

FIRST, FIT_END, TEST_FIRST, LAST = (pd.Timestamp(x) for x in ("2022-01-01", "2023-12-31", "2024-01-01", "2025-09-30"))
SHARDS = 12
ALPHA, LINE, CAP, DRAWS, SEED = 10.0, 0.005, 3, 200, 20261216
PASS_T, NEAR_T = 2.0, 1.5
SHORT_MIN_DV, SHORT_MIN_PX = 20e6, 5.0        # history has no borrow data: liquidity stands in for easy to borrow
MODEL_FILE = "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
QUESTIONS = [
    "report earnings or revenue above expectations",
    "report earnings or revenue below expectations",
    "raise guidance",
    "lower or withdraw guidance",
    "announce a share offering, placement or other dilution",
    "announce a buyback or dividend increase",
    "say the company will be acquired",
    "say the company is acquiring another company",
    "report a regulatory approval (FDA or other)",
    "report a regulatory rejection, warning or delay",
    "report positive trial or study results",
    "report negative trial or study results",
    "announce a new contract, order or partnership",
    "report a lawsuit, investigation or fine against the company",
    "report an analyst upgrade or price target raise",
    "report an analyst downgrade or price target cut",
    "report a management departure",
    "seem likely to raise the company's revenue materially",
    "seem surprising rather than expected",
    "seem clearly good for the stock price",
]
QCOLS = [f"q{i + 1}" for i in range(len(QUESTIONS))]
SYSTEM = "You are a financial news analyst. Answer each question about the news with Yes or No."


# ---------- pure helpers (tested) ----------

def user_text(headline):
    qs = "\n".join(f"{i + 1}. Does the news {q}?" for i, q in enumerate(QUESTIONS))
    return f"News headline about the company:\n{' '.join(str(headline).split())}\n\nQuestions:\n{qs}\n\n"


def prefix_prompt(headline):
    """Llama 3.1 chat format up to the shared part of the user turn (the headline and all 20 questions)."""
    return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + SYSTEM + "<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n" + user_text(headline))


def suffix_prompt(i):
    """The rest of the prompt for question i (1-based): the model's next token is its Yes or No."""
    return (f"Answer question {i} with Yes or No.<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")


def p_yes(logits, yes_id, no_id):
    a, b = float(logits[yes_id]), float(logits[no_id])
    return 1.0 / (1.0 + np.exp(b - a))


def shard_of(item_id, shards=SHARDS):
    return int(hashlib.sha1(item_id.encode()).hexdigest(), 16) % shards


def masked(text, symbol, name):
    from tracks.news.dir_llm import mask
    return mask(text, symbol, name).replace("Company X's", "the company's").replace("Company X", "the company")


def first_headline_ids(rows, ev):
    """rows: counted headline rows (id, symbol, t); ev: events (symbol, d, t, prev_close_t). The id of each event's
    first headline in (previous close, t], or missing."""
    r = rows.merge(ev[["symbol", "d", "t", "prev_close_t"]].rename(columns={"t": "t_ev"}), on="symbol")
    r = r[(r["t"] > r["prev_close_t"]) & (r["t"] <= r["t_ev"])]
    r = r.sort_values(["t", "id"], kind="stable").drop_duplicates(["symbol", "d"])
    return ev.merge(r[["symbol", "d", "id"]], on=["symbol", "d"], how="left")


def standardise(fit, x):
    mu, sd = fit.mean(axis=0), fit.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (x - mu) / sd


def ridge_predict(xfit, yfit, xtest, alpha=ALPHA):
    """Ridge with an intercept on answers standardised on the fit rows."""
    zf, zt = standardise(xfit, xfit), standardise(xfit, xtest)
    a = np.c_[np.ones(len(zf)), zf]
    pen = alpha * np.eye(a.shape[1])
    pen[0, 0] = 0.0
    w = np.linalg.solve(a.T @ a + pen, a.T @ yfit)
    return np.c_[np.ones(len(zt)), zt] @ w, w


def book_day(day, line=LINE, cap=CAP):
    """One day's trades: the `cap` highest predictions above +line long, the `cap` lowest below -line short
    (shorts only where liquid). Pre-open events share the decision time, so the prediction orders them."""
    lo = day[day["pred"] > line].sort_values(["pred", "symbol"], ascending=[False, True]).head(cap)
    sh = day[(day["pred"] < -line) & day["liquid"]].sort_values(["pred", "symbol"]).head(cap)
    return lo, sh


def control_day(day, n_long, n_short, rng, draws=DRAWS):
    """Mean P&L of `draws` random books with the same numbers of longs (from the day's events) and shorts (from
    its liquid events)."""
    nl, ns = day["net_long"].to_numpy(float), day.loc[day["liquid"], "net_short"].to_numpy(float)
    if n_long > len(nl) or n_short > len(ns):
        return np.nan
    tot = 0.0
    for _ in range(draws):
        tot += nl[rng.choice(len(nl), n_long, replace=False)].sum() if n_long else 0.0
        tot += ns[rng.choice(len(ns), n_short, replace=False)].sum() if n_short else 0.0
    return tot / draws


def run_book(test, line=LINE, cap=CAP, draws=DRAWS, seed=SEED, sides=(1, -1)):
    """Daily P&L of the book and of its control over every test day (0 where the book makes no trade)."""
    rng = np.random.default_rng(seed)
    rows, trades = [], []
    for d, day in test.groupby("d", sort=True):
        lo, sh = book_day(day, line, cap)
        lo, sh = (lo if 1 in sides else lo.iloc[0:0]), (sh if -1 in sides else sh.iloc[0:0])
        pnl = float(lo["net_long"].sum() + sh["net_short"].sum())
        ctl = control_day(day, len(lo), len(sh), rng, draws) if len(lo) + len(sh) else 0.0
        rows.append({"d": d, "pnl": pnl, "control": ctl, "n": len(lo) + len(sh)})
        trades.append(pd.concat([lo.assign(side=1, net=lo["net_long"]), sh.assign(side=-1, net=sh["net_short"])]))
    t = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=["side", "net"])
    return pd.DataFrame(rows), t


# ---------- stages ----------

def load_events(cache):
    from tracks.news import nx1_study as N
    from tracks.news import nx3_study as X
    d3 = X.nx3dir(cache)
    ev = pd.concat([pd.read_parquet(f) for f in sorted((d3 / X.TRADES).glob("t_*.parquet"))], ignore_index=True)
    ev = ev[(ev["kind"] == "real") & np.isfinite(ev["mret"]) & (ev["mins_open"] <= 0) & (ev["d"] >= FIRST)
            & (ev["next"] <= min(LAST, N.LAST_EXIT))]
    return ev.drop_duplicates(["symbol", "d"]).reset_index(drop=True)


def stage_items(cache, state):
    from core.alpaca import TRADE, get
    from tracks.news import nx1_study as N
    from tracks.news import nx3_study as X
    from tracks.news import w1_data as W
    st = Path(state)
    st.mkdir(parents=True, exist_ok=True)
    ev = load_events(cache)
    ses = X.sessions(X.calendar(cache))[["date", "prev_close_t"]].rename(columns={"date": "d"})
    ev = ev.merge(ses, on="d", how="left")
    files = sorted((N.nx1dir(cache) / "tone").glob("tone_*.parquet"))
    last, parts = {}, []
    for x in files:                      # NX3's 3-day repeat rule, carried across months as NX3 does
        mon = pd.Period(x.stem.removeprefix("tone_"), freq="M")
        if mon > pd.Period(LAST, freq="M"):
            break
        rows = N.dedup(pd.read_parquet(x, columns=["id", "symbol", "t", "hkey"]), last)
        if len(rows):
            cut = rows["t"].max() - pd.Timedelta(days=3)
            last = {k: t for k, t in last.items() if t >= cut}
        if mon >= pd.Period(FIRST, freq="M") - 1:
            parts.append(rows[["id", "symbol", "t"]])
    rows = pd.concat(parts, ignore_index=True)
    n_ev = len(ev)
    ev = first_headline_ids(rows, ev)
    ev = ev[ev["id"].notna()].astype({"id": rows["id"].dtype})
    want = set(ev["id"])
    text = {}
    for per in pd.period_range(pd.Period(FIRST, freq="M") - 1, pd.Period(LAST, freq="M"), freq="M"):
        n = W.news_month(cache, per)
        n = n[n["id"].isin(want)]
        text.update(zip(n["id"], n["headline"]))
    names = {}
    for status in ("inactive", "active"):          # active last: a reused ticker takes its current company's name
        for a in get(f"{TRADE}/assets", {"status": status, "asset_class": "us_equity"}):
            names[a["symbol"]] = a.get("name") or ""
    items = []
    for r in ev.itertuples(index=False):
        h = text.get(r.id)
        if not isinstance(h, str) or not h.strip():
            continue
        iid = f"{r.symbol}|{r.d:%Y-%m-%d}"
        items.append({"id": iid, "d": r.d, "symbol": r.symbol, "text": masked(h, r.symbol, names.get(r.symbol)),
                      "shard": shard_of(iid)})
    it = pd.DataFrame(items)
    N.atomic_parquet(it, st / "items.parquet")
    meta = {"events": int(n_ev), "with_headline_id": int(len(ev)), "items": int(len(it)),
            "per_year": {int(y): int(n) for y, n in it["d"].dt.year.value_counts().sort_index().items()},
            "per_shard": {int(s): int(n) for s, n in it["shard"].value_counts().sort_index().items()}}
    (st / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def save_answers(rows, path):
    from tracks.news import nx1_study as N
    N.atomic_parquet(pd.DataFrame(rows), path)


def stage_answer(state, answers, shard, model, deadline, limit=None):
    from llama_cpp import Llama
    it = pd.read_parquet(Path(state) / "items.parquet")
    it = it[it["shard"] == shard].sort_values("id").reset_index(drop=True)
    out = Path(answers) / f"answers_{shard}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["id", *QCOLS, "model_sha256"])
    sha = file_sha256(model)
    if len(done) and set(done["model_sha256"]) != {sha}:
        raise SystemExit(f"model file changed: {sorted(set(done['model_sha256']))} vs {sha}")
    rows = done.to_dict("records")
    todo = it[~it["id"].isin(set(done["id"]))]
    if limit:
        todo = todo.head(limit)
    print(f"[llmq1 answer] shard {shard}: {len(it)} items, {len(done)} done, {len(todo)} to go; model {sha[:12]}")
    llm = Llama(model_path=str(model), n_ctx=1024, n_batch=512, logits_all=True, n_threads=os.cpu_count(),
                seed=0, verbose=False)
    yes_id = llm.tokenize(b"Yes", add_bos=False, special=False)[0]
    no_id = llm.tokenize(b"No", add_bos=False, special=False)[0]
    sufs = [llm.tokenize(suffix_prompt(i + 1).encode(), add_bos=False, special=True) for i in range(len(QUESTIONS))]
    t0, n = time.monotonic(), 0
    for r in todo.itertuples(index=False):
        if time.monotonic() > deadline:
            break
        llm.reset()
        llm.eval(llm.tokenize(prefix_prompt(r.text).encode(), add_bos=False, special=True))
        base = llm.n_tokens
        row = {"id": r.id}
        for i, s in enumerate(sufs):
            llm.n_tokens = base
            llm.eval(s)
            row[QCOLS[i]] = p_yes(llm.scores[llm.n_tokens - 1], yes_id, no_id)
        row["model_sha256"] = sha
        rows.append(row)
        n += 1
        if n % 25 == 0:
            save_answers(rows, out)
            print(f"[llmq1 answer] shard {shard}: {n} answered, {(time.monotonic() - t0) / n:.1f}s each")
    save_answers(rows, out)
    left = len(it) - len(rows)
    print(f"[llmq1 answer] shard {shard}: {len(rows)} of {len(it)} answered, {left} left")
    return left == 0


def stage_test(cache, answers, out):
    from tracks.news import nx1_study as N
    from tracks.news import nx3_study as X
    a = pd.concat([pd.read_parquet(f) for f in sorted(Path(answers).glob("answers_*.parquet"))], ignore_index=True)
    shas = sorted(set(a["model_sha256"]))
    ev = load_events(cache)
    ev["id"] = ev["symbol"] + "|" + ev["d"].dt.strftime("%Y-%m-%d")
    df = ev.merge(a.drop(columns="model_sha256"), on="id", how="inner")
    df["net_long"] = N.net(df.assign(side=1)).to_numpy(float)
    df["net_short"] = N.net(df.assign(side=-1)).to_numpy(float)
    df["liquid"] = (df["log_dv"] >= np.log(SHORT_MIN_DV)) & (df["log_px"] >= np.log(SHORT_MIN_PX))
    fit = df[df["d"] <= FIT_END]
    test = df[(df["d"] >= TEST_FIRST) & (df["d"] <= LAST)].copy()
    test["pred"], w = ridge_predict(fit[QCOLS].to_numpy(float), fit["mret"].to_numpy(float),
                                    test[QCOLS].to_numpy(float))
    days, tr = run_book(test)
    own = X.tstat(days["pnl"].to_numpy(float))
    vs = X.tstat((days["pnl"] - days["control"]).to_numpy(float))
    passed = own["mean"] > 0 and own["t_nw"] >= PASS_T and vs["mean"] > 0 and vs["t_nw"] >= PASS_T
    near = (not passed) and own["mean"] > 0 and vs["mean"] > 0 and own["t_nw"] >= NEAR_T and vs["t_nw"] >= NEAR_T
    rep = {"model_sha256": shas, "answered": int(len(a)), "fit_events": int(len(fit)), "test_events": int(len(test)),
           "test_days": int(len(days)), "trades": int(len(tr)),
           "net_per_trade": float(tr["net"].mean()) if len(tr) else None,
           "primary_daily": own, "primary_daily_minus_control": vs,
           "verdict": "passed" if passed else ("near miss" if near else "failed"),
           "ridge_weights": {"intercept": float(w[0]), **{q: float(x) for q, x in zip(QCOLS, w[1:])}},
           "exploratory": {}}
    ex = rep["exploratory"]
    for name, sides in (("longs_only", (1,)), ("shorts_only", (-1,))):
        dd, tt = run_book(test, sides=sides)
        ex[name] = {"trades": int(len(tt)), "net_per_trade": float(tt["net"].mean()) if len(tt) else None,
                    "daily": X.tstat(dd["pnl"].to_numpy(float)),
                    "daily_minus_control": X.tstat((dd["pnl"] - dd["control"]).to_numpy(float))}
    ex["test_corr_pred_label"] = float(np.corrcoef(test["pred"], test["mret"])[0, 1])
    ex["answer_corr_with_finbert"] = {q: {k: float(np.corrcoef(df[q], df[k])[0, 1]) for k in ("fb_pos", "fb_neg", "lm_net")}
                                      for q in QCOLS}
    ex["mean_answer"] = {q: float(df[q].mean()) for q in QCOLS}
    ex["added_to_nx3_inputs"] = "not run (exploratory; a later registration if the primary passes)"
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "LLMQ1_result.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["items", "answer", "test"])
    ap.add_argument("--cache", default="cache/nx1")
    ap.add_argument("--state", default="cache/llmq1")
    ap.add_argument("--answers", default="ans")
    ap.add_argument("--out", default="research/results/LLMQ1")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--model", default=MODEL_FILE)
    ap.add_argument("--budget-min", type=float, default=320)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.stage == "items":
        stage_items(a.cache, a.state)
    elif a.stage == "answer":
        stage_answer(a.state, a.answers, a.shard, a.model, time.monotonic() + a.budget_min * 60, a.limit)
    else:
        stage_test(a.cache, a.answers, a.out)


if __name__ == "__main__":
    main()
