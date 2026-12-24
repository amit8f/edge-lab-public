import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer

from tracks.main.longterm import screen_slownews as S

ME = pd.DatetimeIndex(["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-30"])


def test_clean_hides_numbers():
    assert S.clean("Acme Raises FY24 EPS To $1.25, Up 12.5%") == "acme raises fy # eps to # up #"


def test_an_article_goes_to_the_first_month_end_on_or_after_it():
    m = S.signal_month(pd.to_datetime(["2024-01-31", "2024-02-01", "2024-03-29", "2024-05-01"]), ME)
    assert list(m[:3]) == [ME[0], ME[1], ME[3]] and pd.isna(m[3])


def test_documents_keep_one_stock_articles_and_drop_quick_repeats():
    a = pd.DataFrame([("2024-01-10T15:00:00Z", "Acme wins big contract", "ACME"),
                      ("2024-01-11T15:00:00Z", "Acme  wins big contract", "ACME"),
                      ("2024-01-20T15:00:00Z", "Acme wins big contract", "ACME"),
                      ("2024-02-01T02:00:00Z", "Acme faces lawsuit loss", "ACME"),      # Jan 31 in New York
                      ("2024-01-12T15:00:00Z", "Acme and Beta merge", "ACME,BETA"),
                      ("2024-05-12T15:00:00Z", "Too late", "ACME")], columns=["created_at", "headline", "symbols"])
    d = S.documents(a, ME)
    assert len(d) == 1 and d["n"][0] == 3 and d["date"][0] == ME[0]
    assert S.documents(a.iloc[[3]], ME)["tone"][0] == -1          # "loss"; "lawsuit" isn't on the list


def test_company_words_never_reach_the_model(monkeypatch):
    monkeypatch.setattr(S, "MIN_STOCKS", 5)
    text = [f"name{'abcdefghij'[i % 10]} {'good' if i % 2 else 'bad'} news" for i in range(200)]
    stock = np.array([i % 10 for i in range(200)])
    v = CountVectorizer(token_pattern=S.TOKEN)
    c = v.fit_transform(text).tocsr()
    y = np.array([0.4 if i % 2 else -0.4 for i in range(200)])
    m = S.TextModel(c, y, stock, 1.0)
    names = v.get_feature_names_out()[m.keep]
    assert "good" in names and not any(n.startswith("name") for n in names)
    p = m.predict(c)
    assert p[1] > 0 > p[0]


def test_score_averages_the_window_with_zero_for_quiet_months():
    d = pd.DataFrame({"symbol": ["A", "A", "B"], "date": [ME[0], ME[2], ME[0]], "pred": [0.3, 0.6, 0.9]})
    s = S.rolling_score(d, "pred", ME, lookback=2).set_index(["symbol", "date"])["score"]
    assert np.isclose(s["A", ME[1]], 0.15) and np.isclose(s["A", ME[2]], 0.3) and np.isclose(s["A", ME[3]], 0.3)
    assert ("B", ME[2]) not in s.index and np.isclose(s["B", ME[1]], 0.45)


def test_costs_follow_the_names_replaced():
    u = pd.DataFrame({"date": np.repeat(ME[:2], 3), "symbol": list("ABC") * 2, "score": [3, 2, 1, 3, 1, 2],
                      "ret1": [0.03, 0.03, 0.0, 0.03, 0.0, 0.03]})
    x = S.series(u, "score", n=2)
    assert list(x["turnover"]) == [1.0, 0.5]
    assert np.allclose(x["excess"], [0.01 - S.COST, 0.01 - S.COST / 2])


def market(signal, seed=0):
    """60 months, 120 stocks; each month's word predicts the next month's return with strength `signal`."""
    rng = np.random.default_rng(seed)
    me = pd.date_range("2017-01-31", "2021-12-31", freq="BME")
    docs, uni = [], []
    for t in me:
        z = rng.integers(0, 2, 120)
        for i in range(120):
            docs.append({"symbol": f"S{i}", "date": t, "text": "strong demand" if z[i] else "weak demand", "tone": 0, "n": 1})
            uni.append({"symbol": f"S{i}", "date": t, "ret1": signal * (z[i] - 0.5) + rng.normal(0, 0.03),
                        "ret3": rng.normal(0, 0.05), "mcap": 1e9 + i, "score": 0.0})
    return pd.DataFrame(docs), pd.DataFrame(uni), me


@pytest.mark.parametrize("signal,good", [(0.05, True), (0.0, False)])
def test_the_walk_finds_a_planted_signal_and_nothing_in_noise(monkeypatch, signal, good):
    monkeypatch.setattr(S, "MIN_STOCKS", 5)
    docs, uni, me = market(signal)
    y = uni[["symbol", "date"]].assign(y=uni.groupby("date")["ret1"].rank(pct=True) - 0.5)
    c = CountVectorizer(token_pattern=S.TOKEN).fit_transform(docs["text"]).tocsr()
    docs["pred"], info, gap, _ = S.walk(docs, c, y, range(2018, 2022))
    assert docs.loc[docs["date"] < "2018-01-01", "pred"].isna().all()
    assert info[2018]["train_docs"] == 11 * 120          # December 2017's return isn't known on January 1
    docs = docs.dropna(subset=["pred"])
    m = pd.PeriodIndex(sorted(set(me.to_period("M"))), freq="M")
    r = np.random.default_rng(3).normal(0, 0.02, (len(m) + 1, 6))
    ix = m.append(pd.PeriodIndex([m[-1] + 1]))
    f = (pd.DataFrame(r[:, :5], index=ix, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA"]),
         pd.DataFrame(r[:, 5:], index=ix, columns=["Mom"]))
    monkeypatch.setattr(S, "TOP_N", 20)
    rep = S.result(uni, docs, {t: 0.0 for t in me}, f, {"passes": True}, gap, 244)
    assert rep["months"] == 36
    one = S.series(uni.drop(columns="score").merge(S.rolling_score(docs, "pred", list(me), 1), on=["symbol", "date"]), "score", n=20)
    assert (one["gross"].mean() > 0.015) == good
    assert rep["verdict"] == "failed" or good
