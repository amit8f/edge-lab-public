import numpy as np
import pandas as pd

from tracks.news import evcat1_study as E


def _cal(n=40):
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n)})


def _ev(cal):
    d = pd.DatetimeIndex(cal["date"])
    rows = []
    for i in range(5, 30):
        r = {"symbol": f"S{i}", "d": d[i], "next": d[i + 1], "kind": "real", "mret": 0.01 * i}
        for c in E.FLAG_COLS:
            r[c] = 0.0
        r["f_earnings"] = 1.0 if i % 2 else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def test_cat_inputs_use_only_exited_events_in_window():
    cal = _cal()
    ev = _ev(cal)
    out = E.add_cat(ev, cal).set_index("symbol")
    d = pd.DatetimeIndex(cal["date"])
    # S12 on day 12 (earnings): past earnings events with exit before day 12 are S5, S7, S9 (S11 exits day 12)
    s11 = out.loc["S11"]
    assert s11["f_earnings"] == 1
    assert np.isclose(s11["cat_ret"], np.mean([0.05, 0.07, 0.09]))
    assert s11["cat_n"] == 3
    # no-flag event: all real events exited before its day (S5..S8; S9 exits on day 10)
    s10 = out.loc["S10"]
    assert np.isclose(s10["cat_ret"], np.mean([0.05, 0.06, 0.07, 0.08]))
    assert s10["cat_n"] == 4 and s10["cat_n0"] == 4 and np.isclose(s10["cat_ret0"], s10["cat_ret"])
    # the first event has nothing before it
    assert np.isnan(out.loc["S5", "cat_ret"]) and out.loc["S5", "cat_n0"] == 0
    assert d[12] == out.loc["S12", "d"]


def test_window_drops_old_events():
    cal = _cal()
    ev = _ev(cal)
    d = pd.DatetimeIndex(cal["date"])
    sy, sn = E.window_sums(pd.DatetimeIndex([d[20]]), pd.DatetimeIndex(ev["d"]), ev["next"].to_numpy("datetime64[ns]"),
                           ev["mret"].to_numpy(float), np.ones(len(ev)), d, window=5)
    # window: events on days 15..19 that exited before day 20 -> 15, 16, 17, 18
    assert sn[0] == 4 and np.isclose(sy[0], 0.01 * (15 + 16 + 17 + 18))


def test_daily_fills_zero():
    days = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    t = pd.DataFrame({"d": [pd.Timestamp("2020-01-02")] * 2, "net": [0.01, -0.03]})
    s = E.daily(t, days)
    assert np.allclose(s.to_numpy(), [-0.02, 0.0])


def test_run_end_to_end_synthetic():
    from tracks.news import nx3_study as X
    rng = np.random.default_rng(0)
    cal = pd.DataFrame({"date": pd.bdate_range("2017-01-02", "2019-12-31")})
    d = pd.DatetimeIndex(cal["date"])
    n = 3000
    idx = rng.integers(0, len(d) - 2, n)
    ev = pd.DataFrame({k: rng.normal(size=n) for k in X.INPUTS})
    for c in E.FLAG_COLS:
        ev[c] = (rng.random(n) < 0.1).astype(float)
    ev["vol20"] = 0.02
    ev["kind"] = np.where(rng.random(n) < 0.3, "placebo", "real")
    ev["symbol"] = [f"S{i}" for i in range(n)]
    ev["d"], ev["next"] = d[idx], d[idx + 1]
    ev["t"] = ev["d"] + pd.Timedelta(hours=10)
    ev["ret"] = rng.normal(0, 0.02, n)
    ev["spy_ret"] = 0.0
    ev["mret"] = ev["ret"]
    ev["price"], ev["days"] = 20.0, 2
    rep = E.run(ev, cal, years=[2019])
    assert rep["verdict"] in ("passed", "near miss", "failed")
    assert set(rep["arms"]) == set(E.ARMS) and rep["arms"]["NX3"]["trades"] > 0
