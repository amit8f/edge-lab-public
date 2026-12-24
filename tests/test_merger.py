"""MERGER1's text rules and book on synthetic filings and prices (no network)."""
import numpy as np
import pandas as pd
import pytest

from tracks.main.longterm import screen_merger as M


@pytest.mark.parametrize("text, price", [
    ("each share will be converted into the right to receive $25.50 in cash, without interest", 25.5),
    ("will acquire all outstanding shares for $1,050.00 per share in cash", 1050.0),
    ("Parent will pay $12.25 per share of common stock, net to the seller in cash, without interest", 12.25),
    ("(the Offer) at a price of $8.00 per Share, net to the holder thereof, in cash", 8.0),
    ("an amount in cash equal to $63.00 per share", 63.0),
    ("cash equal to $63.00 per share", 63.0),
    ("holders will receive $41 in cash for each share", 41.0),
    ("a termination fee of $30 million in cash", None)])
def test_offer_price(text, price):
    assert M.offer(text)[0] == price


def test_most_frequent_price_and_flags():
    p, cash, tender = M.offer("$20.00 in cash. $20.00 in cash. $5.00 in cash. The Purchaser will commence a cash tender offer")
    assert (p, cash, tender) == (20.0, True, True)
    assert not M.offer("$20.00 in cash and 0.45 shares of Parent")[1]
    assert not M.offer("$20.00 in cash plus one contingent value right")[1]
    assert not M.offer("$20.00 in cash; the Exchange Ratio means")[1]


D = pd.bdate_range("2020-01-02", periods=60)


@pytest.mark.parametrize("text, yes", [
    ("a tender offer (the “ Offer ”) to acquire all of the Shares at $14.00 per Share (the “ Offer Price ”)", True),
    ("Lilly will commence a tender offer to acquire all outstanding shares", True),
    ("“Acquisition Proposal” means any tender offer or exchange offer that would give a person 20% of the shares", False),
    ("the Company Board shall state its position within ten days after a third party commences a tender offer", False)])
def test_tender_means_the_deal_itself(text, yes):
    assert M.offer("$14.00 per share in cash. " + text)[2] is yes


def series(after=24.5, n=40):
    return pd.Series(np.r_[np.full(n - 1, 18.0), np.full(60 - n + 1, after)], index=D)


def test_target_needs_a_jump_near_the_offer():
    px, dv = series(), pd.Series(1e6, index=D)
    day = D[39]
    assert M.target_ok(px, dv, day, 25.0) == (True, "ok")
    assert M.target_ok(px, dv, day, 60.0)[1] == "price far from the offer"       # the buyer's own 8-K
    assert M.target_ok(series(18.2), dv, day, 18.5)[1] == "no jump"              # a blank-cheque company
    assert M.target_ok(px, dv * 0.1, day, 25.0)[1] == "thin"
    assert M.target_ok(px / 10, dv, day, 2.5)[1] == "under $5"
    late = px.copy()
    late.iloc[40:] = 1.0                                                          # later prices can't matter
    assert M.target_ok(late, dv, day, 25.0) == (True, "ok")


def test_spread():
    assert M.yearly_spread(25.0, 24.5, False) == pytest.approx(0.0204 * 365 / 120, abs=1e-3)
    assert M.yearly_spread(25.0, 24.5, True) > M.yearly_spread(25.0, 24.5, False)


def bars(c):
    c = pd.Series(c, dtype=float)
    return pd.DataFrame({"o": c, "c": c})


def test_paid_broken_and_too_long():
    c = pd.Series(np.linspace(24, 25, 60), index=D)
    r, how = M.path(bars(c), D[9], [])
    assert how == "paid" and r.index[0] == D[10] and (1 + r).prod() == pytest.approx(25 / c.iloc[10])
    c.iloc[31:] = 15.0
    r, how = M.path(bars(c), D[9], [D[30]])                                       # ended on day 30, sold at the next open
    assert how == "broken" and r.index[-1] == D[31] and (1 + r).prod() == pytest.approx(15 / c.iloc[10])
    long = pd.Series(20.0, index=pd.bdate_range("2020-01-02", periods=400))
    r, how = M.path(bars(long), long.index[0], [])
    assert how == "too long" and (r.index[-1] - r.index[0]).days >= 365
    assert M.path(bars(c), D[-1], []) is None


def test_a_reused_ticker_is_not_followed():
    i = D[:30].append(D[:20] + pd.Timedelta(days=200))
    r, how = M.path(bars(pd.Series(np.r_[np.full(30, 25.0), np.full(20, 3.0)], index=i)), D[9], [])
    assert how == "paid" and r.index[-1] == D[29]


def deal(a, n, ret, spread=0.05, how="paid"):
    r = pd.Series(0.0, index=D[a:a + n])
    r.iloc[-1] = ret
    return {"r": r, "how": how, "spread": spread}


def test_book_slots_costs_and_tbills():
    rf = pd.Series(0.0, index=D)
    eq, taken = M.book([deal(5, 10, 0.05)], D, rf, slots=10, cost=0.001)
    assert len(taken) == 1 and eq.iloc[-1] == pytest.approx(0.9 + 0.1 * 0.999 * 1.05)
    eq, _ = M.book([deal(5, 10, -0.3, how="broken")], D, rf, slots=10, cost=0.001)
    assert eq.iloc[-1] == pytest.approx(0.9 + 0.1 * 0.999 * 0.7 * 0.999)
    a, b, c = deal(5, 10, 0.1, 0.09), deal(5, 10, 0.2, 0.03), deal(15, 5, 0.3)
    _, taken = M.book([a, b, c], D, rf, slots=1)
    assert [x["spread"] for x in taken] == [0.03, 0.05]                           # smaller spread first; the freed slot is used later
    eq, _ = M.book([], D, rf + 0.0001)
    assert eq.iloc[-1] == pytest.approx(1.0001 ** 60)


def test_ticker_known_at_the_filing_date():
    t = pd.DataFrame({"cik": [1, 1, 2], "symbol": ["OLD", "NEW", "GONE"], "filed": pd.to_datetime(["2019-05-01", "2020-06-01", "2015-01-01"])})
    f = pd.DataFrame({"cik": [1, 1, 2], "filed": ["2020-01-10", "2020-07-01", "2020-01-10"], "adsh": ["a", "b", "c"]})
    assert M.tickers(f, t).set_index("adsh")["symbol"].fillna("").to_dict() == {"a": "OLD", "b": "NEW", "c": ""}


def test_judge():
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2016-01-04", "2025-09-30")
    rf = pd.Series(1e-4, index=d)
    f = pd.DataFrame(rng.normal(0, 0.03, (120, 6)), index=pd.period_range("2016-01", periods=120, freq="M"), columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"])
    go = lambda mu: M.judge((1 + pd.Series(rng.normal(mu, 0.003, len(d)), index=d)).cumprod(), rf, f.drop(columns="Mom"), f[["Mom"]])
    assert go(5e-4)["verdict"] == "PASS" and go(0.0)["verdict"] == "FAILED"
