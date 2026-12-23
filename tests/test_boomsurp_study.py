"""BOOM-SURPRISE on synthetic data (no network): the label, the daily top 20, repeats and the verdict rule."""
import numpy as np
import pandas as pd

from tracks.main import boom1_study as B
from tracks.main import boomsurp_study as S


def test_label_needs_a_big_move_that_is_also_big_for_the_stock():
    df = pd.DataFrame({"up_move": [0.09, 0.09, 0.01, 0.05], "down_move": [0.01, 0.01, 0.20, 0.0],
                       "atr14": [0.04, 0.05, 0.10, 0.01]})
    assert S.label(df).tolist() == [1, 0, 1, 0]


def frame(days=30, n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = np.repeat(pd.bdate_range("2024-01-02", periods=days), n)
    df = pd.DataFrame({"d": d, "symbol": [f"S{i:03d}" for i in range(n)] * days, "sig": rng.normal(size=days * n)})
    df["surp"] = (df["sig"] + rng.normal(size=len(df)) > 2.8).astype(int)
    df["boom"] = df["surp"]
    df["up_move"], df["down_move"], df["move"] = 0.1 * df["surp"], 0.0, 0.05 * df["surp"]
    return df.assign(pre_news=1.0, pre_lm_net=1.0)


def test_top_picks_takes_20_a_day_and_skips_thin_days():
    df = frame()
    df = pd.concat([df, df.head(50).assign(d=pd.Timestamp("2025-01-02"))])
    p = S.top_picks(df, df["sig"])
    assert (p.groupby("d").size() == B.TOP).all() and pd.Timestamp("2025-01-02") not in set(p["d"])
    same = S.repeats(S.top_picks(df, -df["symbol"].str[1:].astype(int)))
    assert same["repeat_from_day_before"] == 1 and same["distinct_per_20_days"] == B.TOP


def test_verdict_passes_a_real_signal_and_fails_noise():
    df, rng = frame(), np.random.default_rng(1)
    noise = {a: S.top_picks(df, rng.random(len(df))) for a in (*S.BASES, "RANDOM")}
    base = df.groupby("d")["surp"].mean()
    good = S.report({"MODEL": S.top_picks(df, df["sig"]), **noise}, base)
    assert good["verdict"] == "passed" and good["arms"]["MODEL"]["up_share"] == 1
    assert abs(good["direction_exploratory"]["mean"] - 0.05 * good["arms"]["MODEL"]["hit_8pct"]) < 1e-9
    assert S.report({"MODEL": S.top_picks(df, rng.random(len(df))), **noise}, base)["verdict"] == "failed"
