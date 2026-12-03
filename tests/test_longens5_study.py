import numpy as np
import pandas as pd

from tracks.news import longens5_study as L


def ev(rows):
    return pd.DataFrame([dict(symbol=s, d=pd.Timestamp(d), t=pd.Timestamp(f"{d} 10:{m:02d}"), e_ENS=e,
                              ret=r, price=20.0, days=1, kind="real") for s, d, m, e, r in rows])


def test_longs_only_in_time_order_and_cap():
    rows = [(f"L{i}", "2020-01-02", i, 1.5, 0.01) for i in range(7)] + [("S", "2020-01-02", 0, -3.0, -0.05),
                                                                       ("W", "2020-01-02", 0, 0.5, 0.2)]
    p, c = L.picks(ev(rows), 5)
    assert list(p["symbol"]) == ["L0", "L1", "L2", "L3", "L4"] and (p["side"] == 1).all()
    assert len(c) == 5 and (c["side"] == 1).all()


def test_smaller_positions_cost_more_per_dollar():
    p = ev([("A", "2020-01-02", 1, 2.0, 0.0)]).assign(side=1)
    assert L.net_at(p, 300)[0] <= L.net_at(p, 500)[0]
    assert L.N.NOTIONAL == 500.0                     # restored


def test_report_shape_holdout_and_verdict():
    rows = [(f"X{i}", f"20{19 + i % 7}-03-0{1 + i % 5}", i % 50, 2.0, 0.02 + 0.001 * (i % 3)) for i in range(140)]
    rows.append(("Z", "2025-10-02", 1, 2.0, 0.5))    # holdout: never used
    q = pd.DataFrame({"symbol": ["X0"], "d": [pd.Timestamp("2019-03-01")], "t": [pd.Timestamp("2019-03-01 10:00")],
                      "hs_in": [0.01], "hs_out": [0.001]})
    r = L.report(ev(rows), q)
    assert r["last_day"] < "2025-10-01"
    assert set(r["books"]) == {"A", "B", "C"}
    assert r["books"]["B"]["measured_costs"]["coverage"] > 0
    assert r["books"]["B"]["measured_costs"]["skipped_share"] > 0
    assert r["verdict"]["result"] in ("passed", "failed")
