import numpy as np
import pandas as pd

from tracks.main import boom_instant as BI


def test_commit_fills_slots_and_never_swaps():
    book = {"shorts": [], "longs": [], "passes": 1}
    now = pd.Timestamp("2026-12-10 04:10")
    new = BI.commit(book, ["A", "B", "C"], ["X"], 2, 2, now, {"A": {"d6": -0.3}})
    assert [t["symbol"] for t in book["shorts"]] == ["A", "B"]        # 2 slots: C waits
    assert [t["symbol"] for t in book["longs"]] == ["X"] and len(new) == 3
    assert book["shorts"][0]["d6"] == -0.3 and book["shorts"][0]["side"] == -1
    # a later pass that prefers C and a new long: A, B stay, C is refused, long slot 2 is taken
    new2 = BI.commit(book, ["C", "A"], ["Y", "X"], 2, 2, now + pd.Timedelta(minutes=10), {})
    assert [t["symbol"] for t in book["shorts"]] == ["A", "B"]
    assert [t["symbol"] for t in book["longs"]] == ["X", "Y"] and [t["symbol"] for t in new2] == ["Y"]


def test_commit_does_not_hold_a_stock_on_both_sides():
    book = {"shorts": [], "longs": []}
    BI.commit(book, ["A"], ["A"], 3, 3, pd.Timestamp("2026-12-10 05:00"), {})
    assert len(book["shorts"]) == 1 and book["longs"] == []


def _bars(rows, t0="2026-12-10 09:00"):
    t = pd.date_range(t0, periods=len(rows), freq="min")
    return pd.DataFrame({"t": t, "o": [r[0] for r in rows], "h": [r[1] for r in rows], "l": [r[2] for r in rows],
                         "c": [r[3] for r in rows]})


def test_trade_net_barriers_start_after_the_fill_minute():
    close = pd.Timestamp("2026-12-10 16:00")
    b = _bars([(10, 11, 9, 10), (10, 10.2, 9.9, 10.1), (10.1, 10.7, 10.0, 10.6)], "2026-12-10 09:00")
    # fill at 09:00:30: the 09:00 bar (which spans +-10%) is ignored, the next two never touch +-8% of 10 -> close
    r = BI.trade_net(b, -1, 10.0, pd.Timestamp("2026-12-10 09:00:30"), close)
    assert r["status"] == "settled" and r["lab"] == 0 and r["exit"] == 10.6 and r["net"] < 0
    # the third bar reaches +8%: a short stops out at 10.8
    b2 = _bars([(10, 10.1, 9.9, 10), (10, 10.9, 9.95, 10.5)], "2026-12-10 09:00")
    r2 = BI.trade_net(b2, -1, 10.0, pd.Timestamp("2026-12-10 09:00:30"), close)
    assert r2["lab"] == 1 and abs(r2["exit"] - 10.8) < 1e-9 and r2["net"] < -0.07
    r3 = BI.trade_net(b2, 1, 10.0, pd.Timestamp("2026-12-10 09:00:30"), close)
    assert r3["net"] > 0.07


def test_trade_net_drops_ambiguous_and_missing():
    close = pd.Timestamp("2026-12-10 16:00")
    b = _bars([(10, 10, 10, 10), (10, 11, 9, 10)])
    assert BI.trade_net(b, 1, 10.0, pd.Timestamp("2026-12-10 09:00:30"), close)["status"] == "ambiguous"
    assert BI.trade_net(None, 1, 10.0, pd.Timestamp("2026-12-10 09:00:30"), close)["status"] == "no bars"
    assert not np.isnan(0.0)


def test_dashboard_boomi_feed_and_card(tmp_path):
    import json

    import dashboard.build as D
    base = tmp_path / "state-instant" / "boomi"
    (base / "live").mkdir(parents=True)
    (base / "ledger" / "days").mkdir(parents=True)
    (base / "ledger" / "settle").mkdir(parents=True)
    live = {"day": "2026-12-10", "as_of": "x", "shorts": [{"symbol": "AA", "side": -1, "committed_at": "2026-12-10 05:00:00",
                                                           "d6": -0.4, "px_commit": 10.0}],
            "longs": [{"symbol": "BB", "side": 1, "committed_at": "2026-12-10 06:00:00", "d6": 0.3, "px_commit": 20.0}]}
    (base / "live" / "2026-12-10.json").write_text(json.dumps(live))
    (base / "live" / "2026-12-09.json").write_text(json.dumps(live | {"day": "2026-12-09"}))
    (base / "ledger" / "days" / "2026-12-09.json").write_text(json.dumps({"trades": [
        {"symbol": "AA", "fill": 10.1}, {"symbol": "BB", "fill": None}]}))
    (base / "ledger" / "settle" / "2026-12-09.json").write_text(json.dumps({"usd": 12.5, "trades": [
        {"symbol": "AA", "side": -1, "fill": 10.1, "status": "settled", "net": 0.025}]}))
    px = lambda syms: {"AA": 9.0, "BB": 22.0}
    feed = D.boomi_feed(tmp_path, px)
    assert [f["day"] for f in feed] == ["2026-12-10", "2026-12-09"]
    today, yday = feed
    assert today["preview"] and today["shorts"][0]["last_price"] == 9.0 and today["longs"][0]["entry"] == 20.0
    assert not yday["preview"] and yday["longs"] == [] and yday["shorts"][0]["net"] == 0.025   # BB had no tight quote
    (b,) = D.boomi_books(tmp_path, px)
    assert b["name"] == "BOOM-ALL-I" and b["closed"] == 1 and b["open"] == 2 and b["realized"] == 12.5
    assert abs(b["unrealized"] - (500 * 0.1 + 500 * 0.1)) < 1e-9
