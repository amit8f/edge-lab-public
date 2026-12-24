import numpy as np
import pandas as pd

from tracks.news import nx1_study as N
from tracks.news import truecost_study as V

T0 = pd.Timestamp("2024-01-02 09:31")
UTC = T0.tz_localize("America/New_York").tz_convert("UTC")


def at(sec):
    return (UTC + pd.Timedelta(seconds=sec)).isoformat()


def test_buying_at_the_ask_lowers_the_return_and_shorting_at_the_bid_too():
    assert np.isclose(V.fill_gross(1, 0.10, 10.0, 10.1), 11 / 10.1 - 1)
    assert np.isclose(V.fill_gross(-1, -0.10, 10.0, 9.9), 1 - 9 / 9.9)
    # an adjusted return with a raw open: only the ratio of raw prices matters
    assert np.isclose(V.fill_gross(1, 0.10, 100.0, 100.0), 0.10)


def test_fees_match_the_flat_cost_without_its_spread():
    from adaptive import costs as AC
    price, short, days = [20.0, 3.0, 50.0], [False, True, True], [2, 2, 4]
    flat = N.cost_frac(price, short, days) - [AC.SPREAD_ROUND_TRIP[k] for k in ("main", "penny", "main")]
    assert np.allclose(V.fees(price, short, days), flat)
    assert (V.fees(price, short, days, commission=False) < flat).all()


def test_retail_share_counts_improved_off_exchange_trades_on_our_side():
    q = [{"t": at(-1), "bp": 10.00, "ap": 10.10}, {"t": at(5), "bp": 10.20, "ap": 10.30}]
    tr = [{"t": at(1), "x": "D", "p": 10.0999},      # buy, paid nearly the whole half-spread
          {"t": at(1), "x": "V", "p": 10.0999},      # on an exchange
          {"t": at(1), "x": "D", "p": 10.10},        # whole cent
          {"t": at(1), "x": "D", "p": 10.0551},      # 0.51 of a cent: midpoint-like
          {"t": at(6), "x": "D", "p": 10.2801},      # later quote is used
          {"t": at(6), "x": "D", "p": 10.2001}]      # a sell
    paid, n = V.retail_share(tr, q, 1)
    assert n == 2 and np.isclose(paid, (0.998 + 0.602) / 2)
    assert V.retail_share(tr, q, -1)[1] == 1
    assert V.retail_share(tr, [], 1)[1] == 0


def test_measure_uses_the_quote_before_the_minute_and_falls_back_to_a_minute():
    calls = []

    def get(kind, symbols, start, end, headers, **extra):
        calls.append((kind, tuple(symbols)))
        if kind == "bars":
            assert extra["adjustment"] == "raw"
            return {"A": [{"t": at(0), "o": 10.05}], "B": [{"t": at(60), "o": 5.0}]}
        if kind == "trades":
            return {}
        if start < UTC - pd.Timedelta(seconds=30):
            return {"B": [{"t": at(-40), "bp": 4.9, "ap": 5.1}]}
        return {"A": [{"t": at(-1), "bp": 10.0, "ap": 10.1}, {"t": at(0), "bp": 11.0, "ap": 11.1},
                      {"t": at(9), "bp": 12.0, "ap": 12.1}]}

    r = pd.DataFrame(V.measure(["A", "B"], [1, -1], T0, {}, get=get)).set_index("symbol")
    assert ("quotes", ("B",)) in calls
    assert r.loc["A", "ask"] == 10.1 and r.loc["A", "ask10"] == 12.1 and r.loc["A", "raw_open"] == 10.05
    assert r.loc["B", "bid"] == 4.9 and r.loc["B", "bid10"] == 4.9 and np.isnan(r.loc["B", "raw_open"])


def test_run_finds_the_double_charge():
    """Bars that open at the ask: the old score charges the spread twice, the new one once and nothing at the close."""
    days = pd.bdate_range("2023-06-01", periods=200)
    d = np.repeat(days, 2)
    side = np.tile([1, -1], len(days))
    bid, ask = 9.95, 10.05
    o = np.where(side > 0, ask, bid)
    p = pd.DataFrame({"symbol": "S", "d": d, "side": side, "year": d.year, "price": 10.0, "days": 2, "ret": side * 0.02,
                      "hs_in": 0.004, "mins_open": 0.0, "bid": bid, "ask": ask, "bid10": bid, "ask10": ask,
                      "raw_open": o, "paid": 0.8, "n_paid": 1})
    p["gross"] = 0.02
    p["net_m"] = 0.02 - V.fees(p["price"], side < 0, p["days"]) - 0.005 - 0.005
    p.loc[0, "ask"] = np.nan
    r = V.run(p)["NX3_HI"]
    n = r["net_per_trade"]["all"]
    assert r["trades"] == 400 and r["measured"] == 399 and r["missing"]["n"] == 1
    assert np.isclose(n["net_quote_ibkr"] - n["net_old_ibkr"], 0.01, atol=1e-4)
    assert np.isclose(r["open_vs_mid_in_half_spreads"]["all"]["median"], 1.0, atol=1e-6)
    assert n["net_quote_free"] > n["net_quote_ibkr"]


def test_a_quote_far_from_the_price_is_dropped():
    assert list(V.clean([9.9, 5.0, np.nan], [10.1, 5.2, 10.1], [10, 10, 10])) == [True, False, False]
