"""FEDTLT1, VRP1, STACK1, IBS1 and CRYHIGH1 (synthetic data, no network)."""
import numpy as np
import pandas as pd
import pytest

from tracks.crypto.slow import screen_cryhigh1 as H
from tracks.main import flows as F
from tracks.main import timing as T
from tracks.main.longterm import screen_fedtlt1 as FED
from tracks.main.longterm import screen_stack1 as ST
from tracks.main.longterm import screen_vrp1 as V
from tracks.main.longterm.screen_slowmix import simulate
from tracks.main.rebal1_study import events as rebal_events
from tracks.main.shortterm import screen_ibs1 as I


# ---------- shared helpers ----------

def test_turnover_and_added_value():
    w = pd.DataFrame({"a": [1.0, 0.0, 1.0, 0.0], "b": 0.0})
    x = pd.DataFrame({"a": [0.02, 0.0, 0.02, 0.0], "b": 0.5})
    assert T.turnover(w)["a"].tolist() == [1, 1, 1, 1] and T.turnover(w)["b"].sum() == 0
    assert T.added(w, x).tolist() == pytest.approx([0.01, 0, 0.01, 0])       # b never held: its gains don't count
    assert T.added(w * 0 + 0.5, x).abs().max() < 1e-12                       # always holding adds nothing


def test_shift_p_finds_planted_timing_only():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(0, 0.01, 1500)})
    good = (x > 0.005).astype(float)
    blind = pd.DataFrame({"a": (rng.random(1500) < 0.3).astype(float)})
    assert T.shift_p(good, x, rng, 500) == 0 and T.shift_p(blind, x, rng, 500) > 0.02


def test_curve_known_values():
    d = pd.Series([0.10, -0.50, 0.10])
    assert T.curve(d, a_year=3)["growth_a_year"] == pytest.approx(1.1 * 0.5 * 1.1 - 1) and T.curve(d)["largest_fall"] == pytest.approx(0.5)


def test_flows_hold_length():
    r = pd.DataFrame({"bond": [0.0, 0.01, 0.02, 0.03, 0.04]}, index=pd.bdate_range("2020-01-01", periods=5))
    assert F.windows(r, 0.0, hold=3)["bond"].iloc[0] == pytest.approx(1.01 * 1.02 * 1.03 - 1)
    assert np.isnan(F.windows(r, 0.0)["bond"].iloc[0])                       # the default stays five sessions


# ---------- FEDTLT1 ----------

def test_fed_pages_are_parsed():
    html = """<h5>February 3-4 Meeting - 1994</h5><h5 class="x">January 31-February 1 Meeting&nbsp;- 1995</h5><h5>March 28 Meeting - 1995</h5>
              <h5>April 18 Conference Call - 1994</h5><h5>October 15 (unscheduled) - 2015</h5><h5>Apr/May 30-1 Meeting - 2013</h5><p>Meeting of 2 March</p>"""
    assert [str(d.date()) for d in FED.meetings(html)] == ["1994-02-04", "1995-02-01", "1995-03-28", "2013-05-01"]
    two = "<h5>September 15 Meeting - 2003</h5><h5>September 16 Meeting - 2003</h5>"
    assert [str(d.date()) for d in FED.meetings(two)] == ["2003-09-16"]


def test_fed_window_is_day_before_day_of_day_after():
    days = pd.bdate_range("2000-01-03", periods=30)
    ev = FED.events(pd.DatetimeIndex([days[10]]), days)
    r = pd.DataFrame({"bond": 0.0}, index=days)
    r.iloc[9:12] = 0.01
    df, _ = F.measure(r, ev, 0.0, hold=FED.HOLD)
    assert (ev["buy"][0], ev["sell"][0]) == (days[8], days[11]) and df["net"][0] == pytest.approx(1.01 ** 3 - 1)
    assert not len(FED.events(pd.DatetimeIndex([days[1], days[29], pd.Timestamp("2000-01-08")]), days))      # cut-off windows and a Saturday


def test_fed_check_counts_meetings():
    days = pd.bdate_range("1993-10-01", "2025-09-30")
    d = [pd.bdate_range(f"{y}-{m:02d}-10", periods=1)[0] for y in range(1994, 2026) for m in range(1, 9 if y < 2025 else 7)]
    assert FED.checked(pd.DatetimeIndex(d), days)[0] and not FED.checked(pd.DatetimeIndex(d[1:]), days)[0]
    assert not FED.checked(pd.DatetimeIndex([*d, pd.Timestamp("2025-08-02")]), days)[0]


def test_fed_verdict_needs_the_unseen_years():
    good = {"mean_excess": 0.01, "nw_t": 4.0, "placebo_p": 0.001, "ci95": [0.001, 0.02], "own_mean_net": 0.01, "n": 250}
    assert FED.judge(good, {"nw_t": 2.5, "own_mean_net": 0.01}, 0.01) == "PASS"
    assert FED.judge(good, {"nw_t": 1.0, "own_mean_net": 0.01}, 0.01) == "NEAR-MISS (rule 19)"
    assert FED.judge(good, {"nw_t": 1.0, "own_mean_net": -0.01}, 0.01) == "FAILED"


# ---------- VRP1 ----------

def test_vrp_targets_follow_the_four_cases():
    ix = pd.bdate_range("2019-01-01", periods=14)
    spy = pd.Series([0.01, -0.01] * 7, index=ix)                             # realized volatility about 16.7
    vix, m = pd.Series(30.0, index=ix), pd.Series(35.0, index=ix)
    vix.iloc[11:], m.iloc[12:] = 10.0, 5.0
    vix.iloc[13] = 40.0
    t = V.targets(vix, m, spy)
    assert t.iloc[0] == pytest.approx(0.30) and t.index[0] == ix[9]
    assert t[ix[11]] == pytest.approx(0.05) and t[ix[12]] == pytest.approx(-0.10) and t[ix[13]] == 0      # calm+cheap, stress+cheap, stress+dear


def test_vrp_trades_a_day_after_the_signal_and_knows_svxys_strength():
    days = pd.bdate_range("2018-02-19", periods=12)
    t = pd.Series(0.0, index=days)
    t.iloc[1], t.iloc[8], t.iloc[9] = 0.2, 0.2, -0.15
    w = V.fund_weights(t, days)
    assert w["SVXY"].iloc[3] == pytest.approx(0.2) and w["SVXY"].iloc[:3].sum() == 0      # seen at close 1, bought at close 2, earns day 3
    assert days[10] >= V.HALF_FROM and w["SVXY"].iloc[10] == pytest.approx(0.4) and w["VIXY"].iloc[11] == pytest.approx(0.15)


def test_vrp_simulation_band_cost_and_cash():
    days = pd.bdate_range("2019-01-01", periods=4)
    want = pd.DataFrame({"SVXY": [0.5, 0.51, 0.0, 0.0], "VIXY": 0.0}, index=days)
    d, w = V.simulate(want, want * 0, pd.Series(0.001, index=days), cost=0.01)
    assert d.tolist() == pytest.approx([0.0005 - 0.005, 0.0005, 0.001 - 0.01 * w["SVXY"].iloc[1] / 1.0005, 0.001], abs=1e-5)
    assert w["SVXY"].iloc[1] == pytest.approx(0.5, abs=0.01) and w["SVXY"].iloc[2] == 0


def test_vrp_fund_agreement_is_checked_on_each_side():
    days = pd.bdate_range("2018-01-02", "2018-04-30")
    v = pd.Series(np.random.default_rng(0).normal(0, 0.03, len(days)), days)
    r = pd.DataFrame({"SVXY": -v * np.where(days < V.HALF_FROM, 1, 0.5), "VIXY": v})
    r.loc["2018-02-06", "SVXY"] = -0.83
    a = V.agreement(r)
    assert a["before"] == pytest.approx(1) and a["after"] == pytest.approx(1)
    r.loc["2018-04-02", "SVXY"] = 0.5
    assert V.agreement(r)["after"] < 0.95 and "2018-04-02" in V.agreement(r)["largest_gaps"]


# ---------- STACK1 ----------

def frame(seed=1):
    ix = pd.bdate_range("1993-10-01", "1995-12-29")
    rng = np.random.default_rng(seed)
    s, b = pd.Series(rng.normal(0.0004, 0.009, len(ix)), ix), pd.Series(rng.normal(0.0002, 0.006, len(ix)), ix)
    rf = pd.Series(0.0001, ix)
    return pd.DataFrame({"lev": ST.twice(s, rf), "stock": s, "bond": b}), rf


def test_stack_schedule_matches_rebal1():
    r, rf = frame()
    s, a, b = ST.schedule(r)
    ev = rebal_events(r[["stock", "bond"]])
    ev = ev[ev["buy"] >= ST.START]
    assert r.index[b] == ev["sell"].iloc[-1] and s[a].tolist() == [0.5, 0, 0]
    for e, pick in zip(ev["b"], ev["asset"]):
        assert s[e + 1].tolist() == ([0.5, 0.5, 0] if pick == "stock" else [0.5, 0, 0.5])
        assert e + 6 > b or s[e + 6].tolist() == [0.5, 0, 0]
    assert len(s) == 2 * len(ev)                                             # the opening row, then in and out each month except the last way out


def test_stack_base_is_about_the_stock_market():
    r, rf = frame()
    s, a, b = ST.schedule(r, trade=False)
    base, _ = simulate(r[ST.COLS], rf, s, a, b, 0.0)
    hold = (1 + r["stock"].iloc[a:b + 1]).cumprod()
    assert np.log(base.iloc[-1] / hold.iloc[-1]) == pytest.approx(-0.0119 / 2 * (b - a) / 252, abs=0.01)


def test_stack_verdict():
    d = {"book_minus_hold": {"mean": 0.004, "t": 3.5}, "after_tax_growth": {"book": 0.11, "hold": 0.09}, "book": {"largest_fall": 0.52, "growth_a_year": 0.15},
         "hold": {"largest_fall": 0.50, "growth_a_year": 0.12}}
    assert ST.verdict(d, d)[1] == "PASS" and ST.verdict(d | {"book_minus_hold": {"mean": 0.004, "t": 2.0}}, d)[1] == "NEAR-MISS (rule 19)"
    assert ST.verdict(d | {"book": {"largest_fall": 0.60, "growth_a_year": 0.15}}, d)[1] == "FAILED"


# ---------- IBS1 ----------

def bars15(day, prices, start="09:30"):
    t = pd.date_range(f"{day} {start}", periods=len(prices), freq="15min", tz="America/New_York").tz_convert("UTC")
    p = pd.Series(prices, dtype=float)
    return pd.DataFrame({"t": t.astype(str), "h": p + 1, "l": p - 1, "c": p, "v": 100})


def test_ibs_uses_only_bars_finished_by_1545():
    n = [100.0] * 25                                                          # 09:30 ... 15:30
    a = I.day_points(bars15("2020-03-02", [*n, 5.0]))                         # the 15:45 bar crashes: not seen
    assert a.iloc[0].tolist() == [101, 99, 100] and I.ibs(a).iloc[0] == 0.5
    assert len(I.day_points(bars15("2020-03-02", n[:-1]))) == 0               # no price at 15:45: no signal
    pre = I.day_points(pd.concat([bars15("2020-03-02", [500.0], "09:00"), bars15("2020-03-02", n)]))
    assert pre["high"].iloc[0] == 101                                         # pre-market prices don't count


def test_ibs_weights_costs_and_net():
    days = pd.bdate_range("2020-01-01", periods=5)
    sig = pd.DataFrame({"A": [False, True, True, False, False], "B": False}, index=days)
    w = I.held(sig)
    assert w["A"].tolist() == [0, 0, 0.5, 0.5, 0]
    c = I.net_parts(w, w * 0, pd.Series({"A": 0.0004, "B": 0.01}))
    assert c.tolist() == pytest.approx([0, 0, 0.0001, 0, 0.0001])             # kept on day 3, so only one round trip
    add, net = I.book(w, w * 0 + 0.01, pd.Series({"A": 0.0, "B": 0.0}), pd.Series(0.0, index=days))
    assert net.tolist() == pytest.approx([0, 0, 0.005, 0.005, 0]) and add.sum() == pytest.approx(0)      # the same return every day: no timing


# ---------- CRYHIGH1 ----------

def test_new_high_lasts_five_days():
    c = pd.Series([*range(1, 26), *[10] * 10], dtype=float)
    s = H.near_high(c)
    assert not s[:19].any() and s[19:30].all() and not s[30]                  # day 24 is the last high: held through day 29


def test_crypto_weights_wait_a_day_and_need_the_universe():
    days = pd.date_range("2021-01-30", periods=4)
    sig = pd.DataFrame({"AUSDT": [True] * 4, "BUSDT": [True, False, True, True]}, index=days)
    mem = H.members({"2021-01": ["AUSDT"], "2021-02": ["AUSDT", "BUSDT"]}, days, ["AUSDT", "BUSDT"])
    x = pd.DataFrame({"AUSDT": [0.1, 0.1, np.nan, np.nan], "BUSDT": 0.1}, index=days)
    w = H.weights(sig, mem, x)
    assert w["AUSDT"].tolist() == [0, 0.05, 0, 0] and w["BUSDT"].tolist() == [0, 0, 0, 0.05]
    assert H.net(w, x).tolist() == pytest.approx([0, 0.005 - 0.05 * 0.0025, -0.05 * 0.0025, 0.005 - 0.05 * 0.0025])


def test_crypto_verdict():
    good, bad = {"sharpe": 1.0, "largest_fall": 0.4}, {"sharpe": 0.5, "largest_fall": 0.8}
    a = {"alpha_a_day": 0.001, "t": 3.2}
    assert H.verdict(a, 0.001, good, bad, good, bad, 0.001)[1] == "PASS"
    assert H.verdict(a | {"t": 2.0}, 0.2, good, bad, good, bad, 0.001)[1] == "NEAR-MISS (rule 19)"
    assert H.verdict(a, 0.001, good, bad, bad, good, 0.001)[1] == "FAILED"


def test_stack_tax_known_values():
    from tracks.main.longterm import screen_stack1tax as X
    ix = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04", "2021-12-31"])
    r = pd.DataFrame({"lev": 0.0, "stock": [0.10, 0.0, 0.0, 0.0], "bond": 0.0}, index=ix)
    rf = pd.Series(0.0, ix)
    all_in, out = np.array([0.0, 1.0, 0.0]), np.zeros(3)
    kw = {"cost": 0.0, "dividend": 0.0}
    assert X.taxed(r, rf, {0: all_in}, 0, 3, **kw) == pytest.approx(1.075)                       # one tax at the end
    assert X.taxed(r, rf, {0: all_in, 1: out}, 0, 3, **kw) == pytest.approx(1.075)               # taxed in 2020, then nothing more
    r2 = r.assign(stock=[-0.10, 0.0, 0.20, 0.0])
    got = X.taxed(r2, rf, {0: all_in, 1: out, 2: all_in, 3: out}, 0, 3, **kw)
    assert got == pytest.approx(1.08 - 0.25 * 0.08)                                              # the 2020 loss is carried: only 0.08 of the 0.18 is taxed
    half = X.taxed(r, rf, {0: all_in, 1: all_in / 2}, 0, 3, **kw)
    assert half == pytest.approx(1.10 - 0.25 * 0.10, abs=2e-4)                                   # half sold in 2020, the rest at the end: same total


def fake_french(rng):
    days, months = pd.bdate_range("2015-01-01", "2025-09-30"), pd.period_range("2015-01", "2025-09", freq="M")

    def get(name):
        daily = name.endswith("_daily")
        ix = days.date if daily else months
        cols = ["Mom"] if name == I.stats.UMD else ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
        d = pd.DataFrame(rng.normal(0, 0.01, (len(ix), len(cols))), index=ix, columns=cols)
        return (d if name == I.stats.UMD else d.assign(RF=0.0001)), "x"
    return get


def test_ibs_run_end_to_end(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2018-01-01", "2020-12-31")
    monkeypatch.setattr(I, "LAST", days[-1])
    monkeypatch.setattr(I, "alpaca_headers", dict)
    monkeypatch.setattr(I.alpaca, "trading_calendar", lambda a, b: pd.DataFrame({"date": days, "open": "09:30", "close": "16:00"}))
    monkeypatch.setattr(I, "spreads", lambda full, h: (pd.Series(0.0002, index=I.FUNDS), pd.Series(60, index=I.FUNDS)))
    monkeypatch.setattr(I, "fetch_daily_bars", lambda *a: None)
    px = {s: pd.DataFrame({"o": (p := 50 * np.exp(rng.normal(0, 0.01, len(days)).cumsum())), "h": p * 1.01, "l": p * 0.99, "c": p * rng.uniform(0.99, 1.01, len(days))}, index=days) for s in I.FUNDS}
    monkeypatch.setattr(I, "to_frames", lambda raw: px)
    monkeypatch.setattr(I, "fetch15", lambda s, y, c, h: pd.DataFrame({"t": ["x"]}))
    monkeypatch.setattr(I, "day_points", lambda b, it=iter(I.FUNDS): (lambda d: pd.DataFrame({"high": d["h"], "low": d["l"], "price": d["c"]}))(px[next(it)]))
    monkeypatch.setattr(I.stats, "fetch_french", fake_french(rng))
    I.run(tmp_path, tmp_path)
    res = I.json.loads((tmp_path / "IBS1_result.json").read_text())
    assert res["primary"]["t"] > 3 and res["conditions"]["2_shifts"]            # closes are noise around a slow price, so a low close does bounce: the test must see it
    assert 0.02 < res["share_of_days_held"] < 0.15 and set(res["each_fund"]) == set(I.FUNDS)


def test_crypto_run_end_to_end(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    days = pd.date_range("2020-01-01", "2025-09-30")
    coins = ["BTCUSDT", *[f"C{i}USDT" for i in range(21)]]
    o = pd.DataFrame(np.exp(rng.normal(0, 0.03, (len(days), 22)).cumsum(axis=0)), index=days, columns=coins)
    uni = {str(m): coins[:20] for m in pd.period_range("2020-02", "2025-09", freq="M")}
    monkeypatch.setattr(H, "load", lambda cache: (uni, o, o.shift(-1).ffill(), 22))
    monkeypatch.setattr(H, "BTC_YEARS", {y: float(o["BTCUSDT"].asof(pd.Timestamp(f"{y + 1}-01-01")) / o["BTCUSDT"].asof(pd.Timestamp(f"{y}-01-01")) - 1) for y in H.BTC_YEARS})
    H.run(tmp_path, tmp_path)
    res = H.json.loads((tmp_path / "CRYHIGH1_result.json").read_text())
    assert res["verdict"] == "FAILED" and res["data_check"]["share_of_days_with_20"] == 1 and 0.2 < res["average_invested"] < 0.8
