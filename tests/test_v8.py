"""Synthetic tests; expected values are worked out by hand in the comments."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from validation import v8_blind as v


def test_month_trade_days_and_pick():
    # Jan 2024 has 23 weekdays, Feb has 21. Feb: decide on day 15 (min(15, 15)) = Feb 21,
    # buy at day 16 = Feb 22, sell at day 21 = Feb 29.
    d = pd.bdate_range("2024-01-01", "2024-02-29")
    stock, bond = np.ones(len(d)), np.ones(len(d))
    stock[d >= "2024-02-21"] = 0.9  # seen on the decision day: stock is worse
    bond[d >= "2024-02-22"] = 0.5  # one day later: must not be seen
    (buy, sell, pick), = v.month_trades(d, stock, bond, "2024-01", "2024-02")  # January has no close before it
    assert (str(d[buy].date()), str(d[sell].date()), pick) == ("2024-02-22", "2024-02-29", "stock")


def test_month_trade_short_months():
    # 13 days: decide on day min(15, 7) = 7, buy on day 8, sell on day 13. 12 days: skipped.
    jan = pd.bdate_range("2024-01-30", "2024-01-31")
    for n, want in ((13, 1), (12, 0)):
        d = jan.append(pd.bdate_range("2024-02-01", periods=n))
        stock, bond = np.ones(len(d)), np.ones(len(d))
        bond[2 + 6:] = 0.9
        got = v.month_trades(d, stock, bond, "2024-02", "2024-02")
        assert len(got) == want
        if got:
            assert got[0] == (2 + 7, 2 + 12, "bond")


def test_fed_trade_days():
    # Wed 2024-01-31: buy Mon 29th's close, sell Thu Feb 1's.
    d = pd.bdate_range("2024-01-01", "2024-02-29")
    (buy, sell), = v.fed_trades(d, pd.DatetimeIndex(["2023-12-13", "2024-01-31"]))
    assert (str(d[buy].date()), str(d[sell].date())) == ("2024-01-29", "2024-02-01")
    with pytest.raises(v.V8Error):
        v.fed_trades(d, pd.DatetimeIndex(["2024-02-03"]))  # a Saturday


def test_bond_unchanged_yield_carry_and_move():
    # Fri 5% -> Mon no yield, carried: price stays par, interest 5% x 3/365.
    # Mon 5% -> Tue 10%: 2.5 x annuity(5%, 40) + 100/1.05^40 = 2.5 x 17.15909 + 14.20457 = 57.10228,
    # so the return is -42.89772% + 5%/365.
    d = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    r = v.bond_returns(d, pd.Series([0.05, 0.10], index=d[[0, 2]]))
    assert np.isnan(r[0])
    assert r[1] == pytest.approx(0.05 * 3 / 365, abs=1e-12)
    assert r[2] == pytest.approx(-0.4289772 + 0.05 / 365, abs=1e-7)


def test_newey_west():
    # x = 1,2,3,4: mean 2.5, e = -1.5,-.5,.5,1.5; sums of products: lag0 5, lag1 1.25, lag2 -1.5.
    # 1 lag: S = 5 + 2(1/2)(1.25) = 6.25 -> se = 2.5/4 -> t = 4.
    # 2 lags: S = 5 + 2(2/3)(1.25) + 2(1/3)(-1.5) = 17/3 -> t = 2.5 x 4 / sqrt(17/3).
    assert v.newey_west_t([1, 2, 3, 4], 0) == pytest.approx(10 / np.sqrt(5))
    assert v.newey_west_t([1, 2, 3, 4], 1) == pytest.approx(4)
    assert v.newey_west_t([1, 2, 3, 4], 2) == pytest.approx(10 / np.sqrt(17 / 3))


def test_excess_uses_buy_year_and_windows_crossing_it():
    # 3-session windows from closes on Dec 28, 29 (2023) and Jan 1, 2 (2024).
    # Gross: 1.1/1, 1.1/1, 1.1/1, 1.21/1.1 -> 10% each except the last window.
    d = pd.bdate_range("2023-12-28", periods=7)
    value = np.array([1, 1, 1, 1.1, 1.2, 1.3, 1.5])
    # windows bought in 2023: 10%, 20% -> mean 15%; the 10% trade is 5 points short. Cost cancels.
    net, exc = v.net_and_excess(d, value, [0], [3], 3)
    assert net[0] == pytest.approx(0.0996)
    assert exc[0] == pytest.approx(-0.05)
    # bought in 2024 (Jan 1, Jan 2): 30% and 1.5/1.1 - 1 = 36.3636% -> mean 33.1818%.
    _, exc = v.net_and_excess(d, value, [2], [5], 3)
    assert exc[0] == pytest.approx(0.30 - 0.33181818, abs=1e-8)


def test_book_drift_and_costs():
    z = np.zeros(5)
    r = {"lev": z.copy(), "stock": z.copy(), "bond": z.copy(), "bill": z.copy()}
    r["lev"][1], r["bill"][1] = 0.20, 0.01
    r["bond"][2], r["lev"][2] = 0.10, -0.10
    r["lev"][3] = 0.50
    p = v.run_book(r, [(1, 2, "bond")], 1, 3)
    # First buy: 0.5 x 0.02% = 0.0001 -> halves 0.49995.
    # Close 1: 2x 0.59994, bills 0.5049495, total 1.1048895. Half is 0.55244475: sell 0.04749525 of the 2x,
    #   buy 0.55244475 of bond: 0.59994 traded, cost 0.000119988 -> 1.104769512, halves 0.552384756.
    assert p[:2] == pytest.approx([1.0, 1.104769512], abs=1e-12)
    # Close 2: bond 0.6076232316, 2x 0.4971462804, total 1.104769512. Half is unchanged 0.552384756:
    #   buy 0.0552384756 of 2x, sell all 0.6076232316 of bond: 0.6628617072, cost 0.00013257234.
    assert p[2] == pytest.approx(1.104769512 - 0.00013257234144, abs=1e-12)
    # Close 3: in bills again, 2x half +50% -> total x 1.25.
    assert p[3] == pytest.approx(p[2] * 1.25, abs=1e-12)
    # Ending on the sale day: no last sale, no cost.
    assert v.run_book(r, [(1, 2, "bond")], 1, 2)[-1] == pytest.approx(1.104769512, abs=1e-12)


def test_tax_with_carried_losses():
    # 1 -> 0.8 (loss 0.2) -> 0.88 (gain 0.08, all covered, 0.12 left)
    # -> 1.32 before tax (gain 0.44, taxed 0.32 x 25% = 0.08) -> 1.24 -> +10%: 1.364 - 0.031 = 1.333.
    assert v.taxed_yearly([0.8, 1.1, 1.5]) == pytest.approx(1.24)
    assert v.taxed_yearly([0.8, 1.1, 1.5, 1.1]) == pytest.approx(1.333)


def test_french_header_and_footer():
    f = v.parse_french(french_zip(["19931101,   0.50,0,0,0,0,0.012", "19931102,-1.00,0,0,0,0,0.012"]))
    assert list(f.index.strftime("%Y%m%d")) == ["19931101", "19931102"]
    assert f.stock.tolist() == pytest.approx([0.00512, -0.00988])


def french_zip(rows):
    text = "This file was made by X\r\n\r\n,Mkt-RF,SMB,HML,RMW,CMA,RF\r\n" + "\r\n".join(rows)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("f.csv", text + "\r\n\r\nCopyright 2025 X\r\n")
    return buf.getvalue()


class Reply:
    def __init__(self, content=b"", js=None):
        self.content, self.text, self.js, self.status_code = content, content.decode("latin-1"), js, 200

    def json(self):
        return self.js


@pytest.fixture
def fake_web(monkeypatch, tmp_path):
    """Random but consistent data for all three sources, running past the cut-off date."""
    rng = np.random.default_rng(0)
    d = pd.bdate_range("1993-01-01", "2025-10-31")
    mkt = np.round(rng.normal(0.04, 1, len(d)), 2)
    y = pd.Series(np.round(5 + 1.5 * np.sin(np.arange(len(d)) / 400) + rng.normal(0, .04, len(d)), 2), index=d)
    fred = y.where(d >= "1993-10-01")
    fred.iloc[0] = 7.0
    s = pd.Series((mkt + 0.01) / 100, index=d)
    funds = {"SPY": s, "SSO": 2 * s, "TLT": pd.Series(v.bond_returns(d, y / 100), index=d)}
    bars = {k: [{"t": t.tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "c": c}
                for t, c in (1 + x[x.index >= "2016-01-04"]).cumprod().items()] for k, x in funds.items()}

    def get(url, params=None, headers=None, timeout=None):
        if "dartmouth" in url:
            return Reply(french_zip([f"{t:%Y%m%d},{m},0,0,0,0,0.01" for t, m in zip(d, mkt)]))
        if "fred" in url:
            return Reply(("observation_date," + fred.rename("DGS20").to_csv(index_label="x")[2:]).encode())
        if "page_token" in params:
            return Reply(js={"bars": {"TLT": bars["TLT"]}, "next_page_token": None})
        return Reply(js={"bars": {k: bars[k] for k in ("SPY", "SSO")}, "next_page_token": "x"})

    monkeypatch.setattr(v.requests, "get", get)
    monkeypatch.setattr(v.time, "sleep", lambda s: None)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "KEYKEY")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "SECRET")
    monkeypatch.setattr(v, "FED_DATES", tmp_path / "fed.csv")
    (tmp_path / "fed.csv").write_text("meeting\n1994-02-04\n2016-01-27\n2016-03-16\n2025-09-17\n")
    return tmp_path


def test_end_to_end(fake_web, capsys):
    assert v.main(["--cache", "x", "--budget-min", "5", "--out", str(fake_web / "o")]) == 0
    got = json.loads((fake_web / "o" / "V8_result.json").read_text())
    text = capsys.readouterr().out
    assert json.loads(text) == got and "SECRET" not in text and "KEYKEY" not in text
    assert got["A_REBAL1"]["long_history"]["trades"] == 383
    assert got["A_REBAL1"]["SPY_TLT"]["trades"] == 116  # Feb 2016 to Sep 2025
    assert got["B_STACK1"]["long_history"]["months"] == 383
    assert got["B_STACK1"]["long_history"]["last_day"] == "2025-09-30"
    assert (got["C_FEDTLT1"]["long_history"]["trades"], got["C_FEDTLT1"]["TLT"]["trades"]) == (4, 3)


def test_failed_download_exits_non_zero(fake_web, monkeypatch, capsys):
    def boom(*a, **k):
        raise v.requests.ConnectionError("SECRET")
    monkeypatch.setattr(v.requests, "get", boom)
    assert v.main(["--out", str(fake_web / "o")]) == 1
    err = capsys.readouterr().err
    assert "Ken French" in err and "SECRET" not in err
