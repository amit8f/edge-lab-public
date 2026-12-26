"""V10 (research/prereg/V10.md): can N1B's two models tell what year a headline is from?

  years       both models guess the year of every both-NEG headline of N1B's sample and of 1,500 random headlines
              from 2021-2025 (20 requests a model a run; answers, no headline text, go to <out>/years_<model>.jsonl)
  years_test  once every guess is in and N1B's returns stage has run: recognition table and the split of N1B's trades

Usage: python -m tracks.news.v10_year_check --stage years|years_test --cache cache/n1 --news <news dir> --out <dir>
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tracks.news import llm
from tracks.news import n1_screen as N1

SYSTEM = ("Each numbered line is a news headline about the named company. For each one, give the year it was "
          "published. Always answer with one four-digit year, your best guess, even when you are unsure. Answer "
          "only with lines 'number: YEAR'.")
YEARS = range(2021, 2026)
PER_YEAR = 300
FIRST_MD, LAST_MD = "02-01", "09-24"                  # the same months of every year as N1B's window
TRUE_YEAR = 2025
SEED = 20261226
DRAWS = 10_000
MAX_REQ = 20
MIN_TRADES = 50
YEAR_IN_TEXT = re.compile(r"\b(?:19|20)\d\d\b|\bFY\s?'?\d\d\b|'\d\d\b", re.I)


def parse_years(text, n):
    """Years 1..n from a reply; None where the line is missing or isn't a year."""
    out = [None] * n
    for m in re.finditer(r"^\s*(\d+)\s*[:.)-]\s*\**\s*((?:19|20)\d\d)\b", text or "", re.M):
        i = int(m.group(1))
        if 1 <= i <= n:
            out[i - 1] = int(m.group(2))
    return out


def control_rows(news_by_year):
    """PER_YEAR random single-symbol headlines a year, none with a year written in it."""
    parts = []
    for y, news in news_by_year.items():
        r = N1.headline_rows(news, pd.Timestamp(f"{y}-{FIRST_MD}"), pd.Timestamp(f"{y}-{LAST_MD}"))
        r = r[~r["headline"].str.contains(YEAR_IN_TEXT)]
        parts.append(r.sample(min(PER_YEAR, len(r)), random_state=SEED + y).assign(year=y, group="control"))
    return pd.concat(parts, ignore_index=True)


def load_guesses(path):
    p = Path(path)
    rows = [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []
    return {(d["group"], d["key"]): d["guess"] for d in rows}


def ask_years(items, provider, model, path, call=None, max_requests=MAX_REQ):
    """Asks for every item without an answer yet, in mixed batches. True when nothing is left."""
    call = call or (lambda m, t: llm.CALLERS[provider](m, t, system=SYSTEM))
    done = load_guesses(path)
    todo = [r for r in items.itertuples() if (r.group, r.key) not in done]
    print(f"[v10 {provider}] {len(done)} answered, {len(todo)} to ask")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    last = 0.0
    for b in range(0, len(todo), llm.BATCH):
        if b // llm.BATCH >= max_requests:
            return False
        chunk = todo[b:b + llm.BATCH]
        time.sleep(max(0.0, N1.GAPS[provider] - (time.monotonic() - last)) if last else 0)
        last = time.monotonic()
        try:
            text = call(model, llm.user_text([(r.symbol, r.headline) for r in chunk]))
        except llm.QuotaExhausted as e:
            print(f"[v10 {provider}] daily quota reached: {e}")
            return False
        with open(path, "a", encoding="utf-8") as f:
            for r, g in zip(chunk, parse_years(text, len(chunk))):
                f.write(json.dumps({"group": r.group, "key": r.key, "year": int(r.year), "guess": g}) + "\n")
    return True


def recognition(ctrl):
    """ctrl: columns year, guess. Share of 2025 headlines called 2025 minus the share of older ones called 2025."""
    said = (ctrl["guess"] == TRUE_YEAR).to_numpy(float)
    new = (ctrl["year"] == TRUE_YEAR).to_numpy()
    a, b = said[new], said[~new]
    rng = np.random.default_rng(SEED)
    d = rng.choice(a, (DRAWS, len(a))).mean(axis=1) - rng.choice(b, (DRAWS, len(b))).mean(axis=1)
    old = ctrl[~new]
    return {"says_2025_when_2025": float(a.mean()), "says_2025_when_older": float(b.mean()),
            "gap": float(a.mean() - b.mean()), "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])],
            "right_year_2021_2024": float((old["guess"] == old["year"]).mean()),
            "right_year_by_year": {int(y): float((g["guess"] == y).mean()) for y, g in ctrl.groupby("year")},
            "no_answer": int(ctrl["guess"].isna().sum()), "n": int(len(ctrl))}


def split_trades(tr, col="short3"):
    """tr: columns entry, `col`, knew (bool). Mean net return where the model said 2025 minus where it didn't, with a
    bootstrap that resamples whole entry days."""
    out = {"knew": {"n": int(tr["knew"].sum()), "mean": float(tr.loc[tr["knew"], col].mean())},
           "did_not": {"n": int((~tr["knew"]).sum()), "mean": float(tr.loc[~tr["knew"], col].mean())}}
    if min(out["knew"]["n"], out["did_not"]["n"]) < MIN_TRADES:
        return {**out, "verdict": "too few trades to say"}
    k = tr["knew"].to_numpy(float)
    r = tr[col].to_numpy(float)
    day = pd.DataFrame({"e": tr["entry"].to_numpy(), "kn": k, "kr": k * r, "un": 1 - k, "ur": (1 - k) * r})
    day = day.groupby("e")[["kn", "kr", "un", "ur"]].sum().to_numpy()
    rng = np.random.default_rng(SEED)
    s = np.stack([day[rng.integers(0, len(day), len(day))].sum(axis=0) for _ in range(DRAWS)])
    s = s[(s[:, 0] > 0) & (s[:, 2] > 0)]
    lo, hi = np.percentile(s[:, 1] / s[:, 0] - s[:, 3] / s[:, 2], [2.5, 97.5])
    return {**out, "difference": out["knew"]["mean"] - out["did_not"]["mean"], "ci95": [float(lo), float(hi)],
            "verdict": "memory warning" if lo > 0 else "no sign of memory"}


def both_neg(cache, models):
    cfg = N1.IDEAS["n1b"]
    inu, _ = N1.items_in_universe(cache, models, cfg)
    la, lb = (llm.load_cache(cache / f"{cfg['prefix']}{p}.jsonl") for p in ("gemini", "groq"))
    g, q = inu["key"].map(la), inu["key"].map(lb)
    if g.isna().any() or q.isna().any():
        raise SystemExit("N1B's labels are incomplete: V10 starts after them")
    return inu[(g == "NEG") & (q == "NEG")].assign(year=TRUE_YEAR, group="n1b")


def stage_years(cache, news, out, models):
    neg = both_neg(cache, models)
    by_year = {y: pd.concat([pd.read_parquet(news / f"news_{y}-{m:02d}.parquet") for m in range(2, 10)],
                            ignore_index=True) for y in YEARS}
    cols = ["group", "key", "symbol", "headline", "year"]
    items = pd.concat([neg[cols], control_rows(by_year)[cols]], ignore_index=True)
    items = items.sample(frac=1, random_state=SEED)             # years mixed within every request
    print(f"[v10] {len(neg)} both-NEG headlines, {len(items) - len(neg)} random ones")
    done = [ask_years(items, p, models[p]["model"], out / f"years_{p}.jsonl") for p in ("gemini", "groq")]
    print("V10: every guess is in; run years_test" if all(done) else "V10: guesses left, run years again tomorrow")


def stage_test(cache, out, models):
    neg = both_neg(cache, models)
    trades = pd.read_csv("research/results/N1B/N1B_trades.csv", parse_dates=["entry"])
    neg["dated"] = neg["headline"].str.contains(YEAR_IN_TEXT)
    res = {"prereg": "research/prereg/V10.md", "true_year": TRUE_YEAR, "models": {}}
    for p in ("gemini", "groq"):
        rows = pd.DataFrame([json.loads(x) for x in (out / f"years_{p}.jsonl").read_text().splitlines()])
        g = neg["key"].map({k: v for (grp, k), v in load_guesses(out / f"years_{p}.jsonl").items() if grp == "n1b"})
        t = neg.assign(knew=g == TRUE_YEAR).groupby(["symbol", "entry"]).agg(knew=("knew", "any"), dated=("dated", "any"))
        tr = trades.merge(t.reset_index(), on=["symbol", "entry"], how="left", validate="one_to_one")
        assert tr["knew"].notna().all(), "a trade has no both-NEG headline"
        tr = tr.astype({"knew": bool, "dated": bool})
        res["models"][p] = {"recognition": recognition(rows[rows["group"] == "control"]),
                            "trades": split_trades(tr[~tr["dated"]]),
                            "trades_with_a_year_in_the_headline": int(tr["dated"].sum())}
    res["verdict"] = res["models"]["gemini"]["trades"]["verdict"]
    (out / "V10_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["years", "years_test"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--news", default="cache/nx1/g1/news")
    ap.add_argument("--out", default="research/results/V10")
    a = ap.parse_args()
    models = json.loads(N1.IDEAS["n1b"]["models"].read_text())["models"]
    if a.stage == "years":
        stage_years(Path(a.cache), Path(a.news), Path(a.out), models)
    else:
        stage_test(Path(a.cache), Path(a.out), models)


if __name__ == "__main__":
    main()
