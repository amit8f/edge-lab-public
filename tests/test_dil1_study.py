import numpy as np
import pandas as pd

from core.stats import ols_cluster
from tracks.news import dil1_study as D

IDX = """Form Type   Company Name                 CIK         Date Filed  File Name
---------------------------------------------------------------------------------
424B2       BIG BANK CORP                 19617       2024-01-05  edgar/data/19617/a.txt
424B5       SMALL CO INC                  1234567     2024-01-05  edgar/data/1234567/b.txt
S-3         SMALL CO INC                  1234567     2023-05-02  edgar/data/1234567/c.txt
S-3ASR      LARGE CO                      77          2023-05-02  edgar/data/77/d.txt
S-3/A       OTHER  CO                     88          20230502  edgar/data/88/e.txt
S-8         SMALL CO INC                  1234567     2023-05-02  edgar/data/1234567/f.txt
"""


def test_share_rows_keeps_only_the_registered_forms():
    r = D.share_rows(IDX)
    assert sorted(zip(r["kind"], r["cik"])) == [("asr", 77), ("reg", 88), ("reg", 1234567), ("sale", 1234567)]
    assert (r["filed"].dt.year >= 2023).all()


def rows(*x):
    return D.index_by(pd.DataFrame([(k, c, pd.Timestamp(t)) for k, c, t in x], columns=["kind", "cik", "filed"]))


def test_veto_needs_both_filings_before_the_day_and_no_large_issuer():
    by = rows(("reg", 1, "2023-01-02"), ("sale", 1, "2024-01-04"), ("reg", 2, "2023-01-02"), ("sale", 2, "2024-01-05"),
              ("reg", 3, "2023-01-02"), ("sale", 3, "2024-01-04"), ("asr", 3, "2022-06-01"), ("sale", 4, "2024-01-04"),
              ("reg", 5, "2020-01-02"), ("sale", 5, "2024-01-04"))
    day = pd.Series(pd.to_datetime(["2024-01-05"] * 6))
    # 2: the sale is filed the same day; 3: large issuer; 4: no registration; 5: registration too old; NaN: unmapped
    assert list(D.veto(np.array([1, 2, 3, 4, 5, np.nan]), day, by)) == [True] + [False] * 5


def test_sale_after_counts_the_day_itself():
    by = rows(("sale", 1, "2024-01-05"), ("sale", 2, "2024-01-25"))
    assert list(D.has(np.array([1.0, 2.0]), pd.to_datetime(["2024-01-05"] * 2), by["sale"], 0, 14)) == [True, False]


def test_gap_matches_clustered_regression():
    r = np.random.default_rng(0)
    d = pd.to_datetime("2024-01-02") + pd.to_timedelta(r.integers(0, 60, 500), "D")
    v = r.random(500) < 0.2
    net = r.normal(0, 0.05, 500) - 0.02 * v
    g = D.gap(net, v, d)
    o = ols_cluster(net, v.astype(float), pd.DatetimeIndex(d).asi8)
    assert np.isclose(g["gap"], o["betas"][0]) and np.isclose(g["kept_net"], o["alpha"])


def picks(edge, n_days=400):
    r = np.random.default_rng(1)
    d = np.repeat(pd.bdate_range("2023-01-02", periods=n_days), 5)
    v = np.tile([True, False, False, False, False], n_days)
    net = 0.003 + r.normal(0, 0.03, len(d)) + np.where(v, edge, 0.0)
    return pd.DataFrame({"symbol": "S", "d": d, "side": 1, "price": 10.0, "year": d.year, "net_m": net}), v


def test_run_passes_when_vetoed_buys_lose_and_fails_when_they_do_not():
    p, v = picks(-0.03)
    m = np.ones(len(p), bool)
    rep = D.run(p, v, m, v)
    assert rep["verdict"] == "passed" and rep["slots_veto"]["trades"] == 1200
    assert rep["sale_within_14_days"] == {"vetoed": 1.0, "kept_mapped": 0.0}
    p, v = picks(0.0)
    assert D.run(p, v, m, v)["verdict"] == "failed"
