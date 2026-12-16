import numpy as np
import pandas as pd

from tracks.news import llmq1_study as L


def test_prompts_share_prefix_and_list_all_questions():
    p = L.prefix_prompt("Acme beats   estimates")
    assert "Acme beats estimates" in p and "20. Does the news seem clearly good for the stock price?" in p
    assert L.suffix_prompt(3).startswith("Answer question 3 with Yes or No.")
    assert len(L.QUESTIONS) == 20 and len(L.QCOLS) == 20


def test_p_yes():
    lg = np.zeros(10)
    lg[3], lg[7] = 2.0, 0.0
    assert np.isclose(L.p_yes(lg, 3, 7), 1 / (1 + np.exp(-2)))


def test_masked_replaces_ticker_and_name():
    t = L.masked("Moderna Inc's MRNA vaccine approved", "MRNA", "Moderna, Inc.")
    assert "MRNA" not in t and "Moderna" not in t and "the company" in t


def test_first_headline_in_window():
    t0 = pd.Timestamp("2024-01-03 09:30")
    ev = pd.DataFrame({"symbol": ["A"], "d": [pd.Timestamp("2024-01-03")], "t": [t0],
                       "prev_close_t": [pd.Timestamp("2024-01-02 16:00")]})
    rows = pd.DataFrame({"id": [1, 2, 3], "symbol": ["A"] * 3,
                         "t": pd.to_datetime(["2024-01-02 15:00", "2024-01-03 07:00", "2024-01-03 08:00"])})
    out = L.first_headline_ids(rows, ev)
    assert out["id"].iloc[0] == 2


def test_ridge_recovers_sign():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    y = 0.01 * x[:, 0] + rng.normal(0, 0.001, 500)
    pred, w = L.ridge_predict(x, y, x[:5])
    assert w[1] > 0 and abs(w[2]) < w[1]


def test_book_and_control():
    day = pd.DataFrame({"symbol": list("ABCDEFG"), "pred": [0.02, 0.01, 0.006, 0.004, -0.01, -0.02, -0.03],
                        "liquid": [True, True, True, True, True, False, True],
                        "net_long": [0.01] * 7, "net_short": [0.02] * 7, "d": pd.Timestamp("2024-01-03")})
    lo, sh = L.book_day(day)
    assert list(lo["symbol"]) == ["A", "B", "C"] and list(sh["symbol"]) == ["G", "E"]
    c = L.control_day(day, 3, 2, np.random.default_rng(0), draws=10)
    assert np.isclose(c, 0.07)
    days, tr = L.run_book(day, draws=5)
    assert np.isclose(days["pnl"].iloc[0], 0.07) and len(tr) == 5


def test_shard_is_stable():
    assert L.shard_of("AAPL|2024-01-03") == L.shard_of("AAPL|2024-01-03")
    assert 0 <= L.shard_of("X|2022-01-03") < L.SHARDS
