import numpy as np
import pandas as pd

from tracks.main import mktmom1_study as M


def test_betas_use_only_past_rows():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=120, freq="B")
    m = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    r = pd.DataFrame({"HI": 2 * m + rng.normal(0, 0.001, len(idx)), "LO": 0.5 * m}, index=idx)
    b = M.betas(r, m)
    assert b.iloc[:M.MIN_OBS].isna().all().all()
    assert abs(b["HI"].iloc[-1] - 2) < 0.1 and abs(b["LO"].iloc[-1] - 0.5) < 1e-9
    r2 = r.copy()
    r2.iloc[-1] = 99.0            # today's return must not change today's beta
    assert np.allclose(M.betas(r2, m).iloc[-1], b.iloc[-1])


def test_pick_basket_top_per_day():
    c = pd.DataFrame({"date": ["d1"] * 3 + ["d2"] * 2, "symbol": list("ABCAB"), "beta": [1, 3, 2, 5, 4]})
    p = M.pick_basket(c, top=2)
    assert list(p[p.date == "d1"].symbol) == ["B", "C"] and len(p) == 4


def test_day_returns_side_costs_and_control():
    days = pd.DataFrame({"date": ["d1", "d1", "d2", "d3"], "symbol": ["A", "B", "A", "A"],
                         "r1": [0.01, 0.01, -0.02, 0.0], "entry": [10, 20, 10, 10], "exit": [11, 20, 9, 12]})
    d = M.day_returns(days)
    assert list(d.date) == ["d1", "d2"]              # r1 == 0 skipped
    assert abs(d.net[0] - (0.05 - M.RT_COST)) < 1e-12
    assert abs(d.net[1] - (0.10 - M.RT_COST - M.BORROW_YR / 360)) < 1e-12
    v = M.verdict(pd.DataFrame({"date": pd.date_range("2019-01-01", periods=400, freq="B").astype(str),
                                "net": 0.001 + np.random.default_rng(1).normal(0, 0.002, 400), "ctrl": 0.0}))
    assert v["rules"]["mean > 0"] and v["own"]["t"] > 3
