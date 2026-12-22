"""tastytrade sandbox orders with a fake HTTP session (no network): NX3-HI longs only, first 3, dry run first, each
sent once, refused dry runs not sent, fills logged after the close; the module refuses a non-sandbox base URL."""
import json

import pandas as pd
import pytest

from core.ledger import Ledger
from tracks.news import tasty_sandbox as T


class Resp:
    def __init__(self, code, js):
        self.status_code, self._js = code, js

    def json(self):
        return self._js


class Session:
    def __init__(self, held=None):
        self.calls, self.held = [], held or []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(("POST", url, json))
        assert headers["User-Agent"] and url.endswith("/oauth/token")
        return Resp(200, {"access_token": "tok"})

    def request(self, method, url, json=None, params=None, headers=None, timeout=None):
        self.calls.append((method, url, json))
        assert headers["Authorization"] == "Bearer tok" and headers["User-Agent"]
        if url.endswith("/customers/me/accounts"):
            return Resp(200, {"data": {"items": [{"account": {"account-number": "5WX01"}}]}})
        if url.endswith("/positions"):
            return Resp(200, {"data": {"items": self.held}})
        if url.endswith("/orders/dry-run"):
            sym = json["legs"][0]["symbol"]
            if sym == "NOPE":
                return Resp(422, {"error": {"code": "x", "message": "not tradable"}})
            return Resp(200, {"data": {"warnings": [], "fee-calculation": {"total-fees": "0.01"}}})
        if url.endswith("/orders") and method == "POST":
            return Resp(201, {"data": {"order": {"id": 7, "status": "Routed"}}})
        if url.endswith("/orders") and method == "GET":
            return Resp(200, {"data": {"items": [{"external-identifier": "nx3hi-20261218-AAA-in", "status": "Filled",
                                                  "legs": [{"fills": [{"quantity": "49", "fill-price": "10.05"}]}]}]}})
        raise AssertionError(url)


class Day:
    def __init__(self, decisions):
        self.decisions, self.ctx = decisions, {"cut": 0.01}


D = pd.Timestamp("2026-12-18")


def dec(key, sym, e, px=10.2, fired=True):
    return {"key": key, "symbol": sym, "status": "decided", "e": e, "fired": fired, "entry_iex": px}


def test_sandbox_only():
    with pytest.raises(ValueError):
        T.Broker("s", "r", base="https://api.tastyworks.com")


def test_picks_are_nx3hi_longs_first_three():
    dd = [dec("a", "AAA", 0.02), dec("b", "BBB", 0.012), dec("c", "CCC", -0.05), dec("d", "DDD", 0.03, fired=False),
          dec("e", "EEE", 0.016), dec("f", "FFF", 0.02), dec("g", "GGG", 0.02)]
    assert [x["symbol"] for x in T.picks(dd, 0.01)] == ["AAA", "EEE", "FFF"]


def test_entries_dry_run_then_send_once(tmp_path):
    s = Session()
    br = T.Broker("s", "r", session=s)
    day = Day([dec("a", "AAA", 0.02), dec("n", "NOPE", 0.02), dec("x", "PRCY", 0.02, px=900.0)])
    T.send_entries(day, D, br)
    T.send_entries(day, D, br)
    sent = [c for c in s.calls if c[0] == "POST" and c[1].endswith("/orders")]
    assert len(sent) == 1 and sent[0][2]["external-identifier"] == "nx3hi-20261218-AAA-in"
    assert sent[0][2]["legs"][0] == {"instrument-type": "Equity", "symbol": "AAA", "quantity": 49, "action": "Buy to Open"}
    assert day.ctx["tasty"]["n"]["dry"]["http"] == 422 and "http" not in day.ctx["tasty"]["n"]
    assert day.ctx["tasty"]["x"]["skip"] == "price above $500"
    assert sum(1 for c in s.calls if c[0] == "POST" and c[1].endswith("/oauth/token")) == 1
    T.log_day(tmp_path, day, D, br)
    e = [x for x in Ledger(tmp_path).entries() if x["kind"] == "tasty_sandbox_orders"]
    rec = json.loads((tmp_path / e[0]["file"]).read_text())
    a = [r for r in rec["orders"] if r["symbol"] == "AAA"][0]
    assert a["tasty"]["filled_qty"] == 49 and a["tasty"]["fill_price"] == 10.05
    assert T.log_day(tmp_path, day, D, br) is None


def test_exits_sell_only_what_was_held_before_today():
    s = Session(held=[{"instrument-type": "Equity", "symbol": "AAA", "quantity": "80", "quantity-direction": "Long"},
                      {"instrument-type": "Equity", "symbol": "OLD", "quantity": "12", "quantity-direction": "Long"}])
    br = T.Broker("s", "r", session=s)
    day = Day([dec("a", "AAA", 0.02)])
    T.send_entries(day, D, br)
    T.send_exits(day, D, br)
    T.send_exits(day, D, br)
    out = [c[2] for c in s.calls if c[0] == "POST" and c[1].endswith("/orders") and c[2]["external-identifier"].endswith("-out")]
    assert [(o["legs"][0]["symbol"], o["legs"][0]["quantity"], o["legs"][0]["action"]) for o in out] == [
        ("AAA", 31, "Sell to Close"), ("OLD", 12, "Sell to Close")]


def test_dry_run_server_error_is_retried_but_an_order_never_is():
    class Flaky(Session):
        dry = orders = 0

        def request(self, method, url, **k):
            if url.endswith("/orders/dry-run"):
                self.dry += 1
                if self.dry == 1:
                    return Resp(500, {"error": {"message": "Internal server error"}})
            elif url.endswith("/orders") and method == "POST":
                self.orders += 1
                return Resp(500, {"error": {"message": "Internal server error"}})
            return super().request(method, url, **k)

    s = Flaky()
    br, day = T.Broker("s", "r", session=s), Day([dec("a", "AAA", 0.02)])
    for _ in range(4):
        T.send_entries(day, D, br)
    assert (s.dry, s.orders) == (2, 1) and day.ctx["tasty"]["a"]["http"] == 500
