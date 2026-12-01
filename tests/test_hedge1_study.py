import numpy as np
import pandas as pd

from tracks.news import hedge1_study as H


def ev(rows):
    return pd.DataFrame([dict(symbol=s, d=pd.Timestamp(d), t=pd.Timestamp(f"{d} 10:{m:02d}"), e_ENS=e, e_XGB=e,
                              ret=r, spy_ret=sp, price=20.0, days=1, kind="real") for s, d, m, e, r, sp in rows])


def test_hedge_removes_the_market_move():
    p = ev([("A", "2020-01-02", 1, 2.0, 0.03, 0.02), ("B", "2020-01-02", 2, -2.0, -0.01, 0.02)]).assign(side=[1, -1])
    raw = H.N.net(p).to_numpy()
    h = H.hedged(p)
    assert np.allclose(h, raw - np.array([0.02, -0.02]) - H.SPY_COST)


def test_bar_and_cap():
    rows = [(f"L{i}", "2020-01-02", i, 1.2 + i, 0.01, 0.0) for i in range(5)] + [("S", "2020-01-02", 9, -1.2, -0.01, 0.0)]
    e = ev(rows)
    assert len(H.picks(e, "e_ENS", 1.0)) == 4            # 3 longs + 1 short
    hi = H.picks(e, "e_ENS", 1.5)
    assert set(hi["symbol"]) == {"L1", "L2", "L3"}       # 1.2 and the 1.2 short miss the 1.5 bar


def test_report_shape_and_holdout():
    rows = [(f"X{i}", f"20{19 + i % 7}-03-0{1 + i % 5}", i % 50, 2.0, 0.02, 0.01) for i in range(70)]
    rows.append(("Z", "2025-10-02", 1, 2.0, 0.5, 0.0))   # holdout: never used
    r = H.report(ev(rows))
    assert r["last_day"] < "2025-10-01"
    b = r["books"]["NXM-ENS"]
    assert b["hedged"]["per_trade"] < b["unhedged"]["per_trade"]
    assert r["verdict"]["result"] in ("passed", "failed")
    rk = r["ranking_descriptive"]["ENS plain"]
    assert rk["trades"] == b["unhedged"]["trades"] and np.isclose(rk["per_trade"], b["unhedged"]["per_trade"])
