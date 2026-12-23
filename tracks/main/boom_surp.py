"""BOOM-SURPRISE forward list (research/prereg/BOOMSURP.md, Amendment 1). Log only: no trades, no orders.

Runs inside BOOM-SHORT's morning job after BOOM-SHORT and BOOM-ALL have logged their own decisions (neither changes),
on the same stocks and inputs. The frozen surprise model names the day's 20 stocks most likely to move 8%+ from the
open and at least twice their own average daily range. Beside them: BOOM1's 20 and 20 stocks drawn at random.
Logged by 9:35 ET (kind boomsurp_day). After the close each stock's move comes from its daily SIP bar (raw open, high
and low; kind boomsurp_settle).

    python -m tracks.main.boom_surp --freeze --cache cache/nx1      (once: trains and saves models/boom_surp)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.ledger import Ledger
from tracks.main import boom1_study as B
from tracks.main import boom_short as BS
from tracks.main import boomsurp_study as S
from tracks.news import nx1_study as N
from tracks.news import nx3_study as X

MODEL_DIR = Path("models/boom_surp")
FOLD = 2025                       # the walk-forward fold whose model is frozen, as BOOM1's
SEED = 20261223
MAX_DRIFT = 0.02                  # the refit's 2025 surprise rate may differ this much from the study's
LISTS = ("surprise", "boom1", "random")


def freeze(cache, out=MODEL_DIR, study="research/results/BOOMSURP/BOOMSURP_result.json"):
    """Refits the study's 2025 fold (same rows, seed and settings) and saves it, if its 2025 rate matches the study's."""
    df = B.load(cache)
    df["surp"] = S.label(df)
    cal = pd.DatetimeIndex(X.calendar(cache)["date"])
    start = pd.Timestamp(f"{FOLD}-01-01")
    tr = df[df["d"] <= cal[max(cal.searchsorted(start) - N.PURGE - 1, 0)]]
    te = df[(df["d"] >= start) & (df["d"] < pd.Timestamp(f"{FOLD + 1}-01-01"))]
    if len(tr) > B.TRAIN_ROWS:
        tr = tr.iloc[np.sort(np.random.default_rng(B.SEED + FOLD).choice(len(tr), B.TRAIN_ROWS, replace=False))]
    m = B.classifier().fit(tr[B.INPUTS].to_numpy(np.float32), tr["surp"].to_numpy())
    p = S.top_picks(te, m.predict_proba(te[B.INPUTS].to_numpy(np.float32))[:, 1])
    rate = float(p.groupby("d")["surp"].mean().mean())
    want = json.loads(Path(study).read_text())["arms"]["MODEL"]["per_year"][str(FOLD)]
    print(f"[boom-surp] refit 2025 rate {rate:.4f}, study {want:.4f}")
    if abs(rate - want) > MAX_DRIFT:
        raise SystemExit("[boom-surp] the refit doesn't match the study")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m.save_model(str(out / "surprise.cbm"))
    man = {"fold": FOLD, "train_rows": len(tr), "train_last_day": f"{tr['d'].max():%Y-%m-%d}", "rate_2025": rate,
           "study_rate_2025": want, "inputs": B.INPUTS,
           "sha256": {"surprise.cbm": hashlib.sha256((out / "surprise.cbm").read_bytes()).hexdigest()}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def load_frozen(dirpath=MODEL_DIR):
    from catboost import CatBoostClassifier
    d = Path(dirpath)
    man = json.loads((d / "manifest.json").read_text())
    if hashlib.sha256((d / "surprise.cbm").read_bytes()).hexdigest() != man["sha256"]["surprise.cbm"]:
        raise SystemExit("[boom-surp] surprise.cbm does not match the manifest")
    if man["inputs"] != B.INPUTS:
        raise SystemExit("[boom-surp] the inputs have changed since the freeze")
    m = CatBoostClassifier()
    m.load_model(str(d / "surprise.cbm"))
    return man, m


def lists(u, score, seed):
    """The three lists of 20 from the day's scored stocks (u has BOOM1's 'score')."""
    top = lambda s: list(u.assign(s=np.asarray(s, float)).sort_values(["s", "symbol"], ascending=[False, True])
                         ["symbol"].head(B.TOP))                                                    # noqa: E731
    rnd = np.random.default_rng(seed).choice(sorted(u["symbol"]), B.TOP, replace=False)
    return {"surprise": top(score), "boom1": top(u["score"]), "random": sorted(rnd.tolist())}


def decide(root, ses, u, clock, frozen=None):
    led = Ledger(Path(root) / "ledger")
    d = f"{ses['date']:%Y-%m-%d}"
    if led.has("boomsurp_day", d):
        return None
    man, m = frozen or load_frozen()
    rec = {"status": "decided", "universe": int(len(u)), "model_sha256": man["sha256"]["surprise.cbm"], "lists": {}}
    if len(u) < B.TOP * 5:
        rec["status"] = "too few stocks"
    else:
        x = u.assign(p=m.predict_proba(u[B.INPUTS].to_numpy(np.float32))[:, 1])
        rec["lists"] = lists(x, x["p"], BS.day_seed(ses["date"]) + SEED)
        x = x.set_index("symbol")
        rec["stocks"] = {s: {"chance": float(x.at[s, "p"]), "atr14": float(x.at[s, "atr14"]),
                             "pre_news": bool(x.at[s, "pre_news"]), "tone": float(x.at[s, "pre_lm_net"])
                             if np.isfinite(x.at[s, "pre_lm_net"]) else None}
                         for s in sorted(set().union(*rec["lists"].values()))}
    fin = clock()
    rec["finished_at"] = fin.isoformat()
    if fin > ses["date"] + BS.LATEST:
        rec |= {"status": "missed", "reason": "list finished after 9:35 ET"}
    elif rec["lists"]:              # display only: the 3 inputs that pushed each pick up or down most
        try:
            t = x.loc[rec["lists"]["surprise"], B.INPUTS]
            for s, w in zip(t.index, BS.reasons(m, t, B.INPUTS)):
                rec["stocks"][s]["why"] = w
        except Exception as e:  # noqa: BLE001 -- never let the explanation stop the record
            print(f"[boom-surp] reasons failed: {e}")
    led.write_json("boomsurp_day", d, f"days/{d}.json", rec)
    print(f"[boom-surp] {d}: {rec['status']}, {rec['lists'].get('surprise')}")
    return rec


def settle(root, api, cal, now=None):
    led = Ledger(Path(root) / "ledger")
    ses = X.sessions(cal).set_index("date")
    now = now or BS.now_et()
    for e in led.entries():
        if e["kind"] != "boomsurp_day" or led.has("boomsurp_settle", e["date"]):
            continue
        day = pd.Timestamp(e["date"])
        rec = json.loads((Path(root) / "ledger" / e["file"]).read_text())
        if rec["status"] != "decided" or day not in ses.index or now < ses.loc[day, "close_t"] + pd.Timedelta(minutes=20):
            continue
        b = api.daily(sorted(rec["stocks"]), day, day)
        b = b[(b["date"] == day) & (b["v"] > 0) & (b["o"] > 0)].set_index("symbol")
        if b.empty:
            print(f"[boom-surp] {e['date']}: no daily bars yet; a later run settles it")
            continue
        out = {}
        for s, r in b.iterrows():
            up, down = float(r["h"] / r["o"] - 1), float(1 - r["l"] / r["o"])
            far = max(up, down)
            out[s] = {"up": up, "down": down, "close": float(r["c"] / r["o"] - 1), "boom": bool(far >= B.BOOM),
                      "surprise": bool(far >= B.BOOM and far >= S.K * rec["stocks"][s]["atr14"])}
        rate = {k: float(np.mean([out[s]["surprise"] for s in v if s in out])) if any(s in out for s in v) else None
                for k, v in rec["lists"].items()}
        led.write_json("boomsurp_settle", e["date"], f"settle/{e['date']}.json",
                       {"moves": out, "rate": rate, "no_bar": sorted(set(rec["stocks"]) - set(out))})
        print(f"[boom-surp] settled {e['date']}: {rate}")


def report(root):
    led = Ledger(Path(root) / "ledger")
    rows = [json.loads((Path(root) / "ledger" / e["file"]).read_text())["rate"]
            for e in led.entries() if e["kind"] == "boomsurp_settle"]
    rows = [r for r in rows if all(r[k] is not None for k in LISTS)]
    gap = np.array([r["surprise"] - r["boom1"] for r in rows], float)
    return {"days": len(rows), "need_days": 60, "rate": {k: float(np.mean([r[k] for r in rows])) if rows else None for k in LISTS},
            "minus_boom1": X.tstat(gap)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", required=True)
    ap.add_argument("--cache", default="cache/nx1")
    a = ap.parse_args()
    print(json.dumps({k: v for k, v in freeze(a.cache).items() if k != "inputs"}, indent=1))
