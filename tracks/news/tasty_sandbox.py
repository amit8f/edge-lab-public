"""NX3-HI buys sent to the tastytrade SANDBOX (Amit, 2026-12-18: "connect the tastytrade sandbox"). Fake money only.

Why: tastytrade is the real-money broker candidate, and Amit's account level there is "Limited" (buy stocks, no
short selling), so this tests the whole order path on NX3-HI's longs before any real money: OAuth refresh, account
lookup, dry-run (buying power, fees, warnings), the order itself, and its fill. It changes no book and no test: the
NX3-HI ledger book (research/prereg/NX3HI.md) is still made after the close from the same decisions.

Picks: NX3's decided events in decision order whose e >= 1.5 x the fire cut (NX3-HI's bar) and fired, longs
only, first 3 a day (NX3-HI's long slots). $500 a trade in whole shares at the IEX price the scorer read, market
day order. Each pick is dry-run first and sent only if the dry run is accepted. tastytrade has no idempotency
key, so each order carries external-identifier nx3hi-YYYYMMDD-SYMBOL-in and is never sent twice: an attempt is
recorded before it is sent, and one with no answer is looked up after the close, not resent.
Exit: a market day sell 5 minutes before the close for anything held before today's buys (the sandbox clears
positions about every 24 hours, so usually nothing is left to sell).

Secrets (GitHub, set by Amit): TASTYTRADES_CLIENT_SECRET and TASTYTRADES_REFRESH_TOKEN. Nothing is sent without
them. The base URL is the sandbox's and is checked: this module cannot reach a real account.
"""
import json
import os
import time

import pandas as pd
import requests

from core.ledger import Ledger
from tracks.news import nx1_study as N

BASE = "https://api.cert.tastyworks.com"         # sandbox only; production is api.tastyworks.com
UA = "edge-lab-sandbox/1.0"
HI = 1.5                                          # NX3-HI's bar (research/prereg/NX3HI.md)
DRY_TRIES = 3                                     # dry runs per pick when tastytrade answers 5xx
LONGS = 3                                         # NX3-HI's long slots
ACCOUNT = "tasty-sandbox"


class Broker:
    """The tastytrade sandbox REST API with OAuth2 refresh. Access tokens last 15 minutes; refreshed at 13."""

    def __init__(self, secret, refresh, base=BASE, session=None):
        if "cert" not in base:
            raise ValueError("tasty_sandbox only talks to the sandbox")
        self.base, self.secret, self.refresh = base, secret, refresh
        self.s = session or requests.Session()
        self.tok, self.exp, self.acct = None, 0.0, None

    def _token(self):
        if self.tok and time.monotonic() < self.exp:
            return self.tok
        r = self.s.post(f"{self.base}/oauth/token", timeout=30, headers={"User-Agent": UA},
                        json={"grant_type": "refresh_token", "refresh_token": self.refresh,
                              "client_secret": self.secret})
        if r.status_code >= 300:
            raise RuntimeError(f"token refresh failed: HTTP {r.status_code} {self._why(r)}")
        self.tok, self.exp = r.json()["access_token"], time.monotonic() + 13 * 60
        return self.tok

    def _why(self, r):
        """The error code tastytrade gave, with both secrets blanked out of it."""
        try:
            js = r.json()
        except ValueError:
            return ""
        e = js.get("error")
        msg = str(e.get("code") or e.get("message")) if isinstance(e, dict) else f"{e} {js.get('error_description') or ''}"
        for x in (self.secret, self.refresh):
            msg = msg.replace(x, "***")
        return msg[:160]

    def _call(self, method, path, body=None, params=None):
        r = self.s.request(method, f"{self.base}{path}", json=body, params=params, timeout=30,
                           headers={"User-Agent": UA, "Authorization": f"Bearer {self._token()}"})
        try:
            js = r.json()
        except ValueError:
            js = {}
        return r.status_code, js

    def account(self):
        if self.acct is None:
            code, js = self._call("GET", "/customers/me/accounts")
            items = (js.get("data") or {}).get("items") or []
            if code >= 300 or not items:
                raise RuntimeError(f"no sandbox account (HTTP {code})")
            self.acct = items[0]["account"]["account-number"]
        return self.acct

    def dry_run(self, body):
        return self._call("POST", f"/accounts/{self.account()}/orders/dry-run", body)

    def order(self, body):
        return self._call("POST", f"/accounts/{self.account()}/orders", body)

    def positions(self):
        code, js = self._call("GET", f"/accounts/{self.account()}/positions")
        items = (js.get("data") or {}).get("items") or [] if code < 300 else []
        out = {}
        for p in items:
            if p.get("instrument-type") == "Equity":
                q = float(p.get("quantity") or 0) * (-1 if p.get("quantity-direction") == "Short" else 1)
                out[p["symbol"]] = q
        return out

    def orders_on(self, day_s):
        code, js = self._call("GET", f"/accounts/{self.account()}/orders",
                              params={"start-date": day_s, "per-page": 200})
        return (js.get("data") or {}).get("items") or [] if code < 300 else []


def broker():
    sec, ref = os.environ.get("TASTYTRADES_CLIENT_SECRET"), os.environ.get("TASTYTRADES_REFRESH_TOKEN")
    clean = lambda v: (v or "").strip().strip("`'\"").strip()   # the docs page shows values in backticks
    sec, ref = clean(sec), clean(ref)
    return Broker(sec, ref) if sec and ref else None


def picks(decisions, cut):
    """NX3-HI's longs so far today: decided, fired, e >= HI x cut, in decision order, first LONGS."""
    out = []
    for x in decisions:
        e = x.get("e")
        if x.get("status") != "decided" or not x.get("fired") or e is None or e < HI * cut:
            continue
        out.append(x)
        if len(out) == LONGS:
            break
    return out


def ext_id(d, sym, leg):
    return f"nx3hi-{pd.Timestamp(d):%Y%m%d}-{sym}-{leg}"


def body(d, sym, qty, action, leg):
    return {"time-in-force": "Day", "order-type": "Market", "source": UA, "external-identifier": ext_id(d, sym, leg),
            "legs": [{"instrument-type": "Equity", "symbol": sym, "quantity": qty, "action": action}]}


def _msg(js):
    err = js.get("error") or {}
    return (err.get("message") or err.get("code") or "")[:200] or None


def send_entries(day, d, br):
    """Dry-runs then sends each NX3-HI long not tried yet; every attempt is kept in day.ctx['tasty'] (by event key)."""
    sent = day.ctx.setdefault("tasty", {})
    for x in picks(day.decisions, day.ctx["cut"]):
        if x["key"] in sent:
            continue
        qty = int(N.NOTIONAL // float(x["entry_iex"]))
        if qty < 1:
            sent[x["key"]] = {"symbol": x["symbol"], "skip": "price above $500"}
            continue
        b = body(d, x["symbol"], qty, "Buy to Open", "in")
        rec = sent[x["key"]] = {"symbol": x["symbol"], "body": b, "entry_iex": x["entry_iex"], "e": x["e"]}
        code, js = br.dry_run(b)
        tries = day.ctx.setdefault("tasty_dry_tries", {})
        tries[x["key"]] = tries.get(x["key"], 0) + 1
        if code >= 500 and tries[x["key"]] < DRY_TRIES:
            del sent[x["key"]]            # a dry run places nothing, so tastytrade's own errors are safe to retry
            print(f"[tasty] dry run error {x['symbol']}: {code}, trying again at the next poll")
            continue
        data = js.get("data") or {}
        rec["dry"] = {"http": code, "message": _msg(js), "warnings": [w.get("message") for w in data.get("warnings") or []],
                      "fees": (data.get("fee-calculation") or {}).get("total-fees"),
                      "bp_effect": (data.get("buying-power-effect") or {}).get("change-in-buying-power")}
        if code >= 300:
            print(f"[tasty] dry run refused {x['symbol']}: {code} {rec['dry']['message']}")
            continue
        rec["sending"] = True             # recorded first: an attempt with no answer is looked up, never resent
        code, js = br.order(b)
        o = (js.get("data") or {}).get("order") or {}
        rec |= {"http": code, "status": o.get("status"), "id": o.get("id"), "message": None if code < 300 else _msg(js)}
        print(f"[tasty] buy {qty} {x['symbol']}: {code} {o.get('status') or rec['message']}")


def send_exits(day, d, br):
    """Once per session, 5 minutes before the close: sells what was held before today's buys."""
    if "tasty_exits" in day.ctx:
        return
    today = {}
    for r in day.ctx.get("tasty", {}).values():
        if r.get("http", 999) < 300:
            leg = r["body"]["legs"][0]
            today[leg["symbol"]] = today.get(leg["symbol"], 0) + leg["quantity"]
    out = []
    for sym, q in sorted(br.positions().items()):
        q = int(round(q)) - today.get(sym, 0)
        if q <= 0:
            continue
        b = body(d, sym, q, "Sell to Close", "out")
        code, js = br.order(b)
        o = (js.get("data") or {}).get("order") or {}
        out.append({"symbol": sym, "body": b, "http": code, "status": o.get("status"), "id": o.get("id"),
                    "message": None if code < 300 else _msg(js)})
        print(f"[tasty] exit sell {q} {sym}: {code} {o.get('status') or _msg(js)}")
    day.ctx["tasty_exits"] = out


def fills(o):
    """Filled quantity and average fill price of one tastytrade order."""
    q = px = 0.0
    for leg in o.get("legs") or []:
        for f in leg.get("fills") or []:
            fq = float(f.get("quantity") or f.get("fill-quantity") or 0)
            q, px = q + fq, px + fq * float(f.get("fill-price") or 0)
    return (q, px / q) if q else (0.0, None)


def log_day(root, day, d, br):
    """After the close: the day's sandbox orders with their fills (ledger kind tasty_sandbox_orders)."""
    led = Ledger(root)
    day_s = f"{pd.Timestamp(d):%Y-%m-%d}"
    if led.has("tasty_sandbox_orders", day_s) or not ("tasty" in day.ctx or "tasty_exits" in day.ctx):
        return None
    by_ext = {o.get("external-identifier"): o for o in br.orders_on(day_s)}
    rows = []
    for kind, recs in (("entry", list(day.ctx.get("tasty", {}).values())), ("exit", day.ctx.get("tasty_exits", []))):
        for r in recs:
            o = by_ext.get(r["body"]["external-identifier"], {}) if "body" in r else {}
            q, px = fills(o)
            rows.append(r | {"kind": kind, "tasty": {"status": o.get("status"), "filled_qty": q, "fill_price": px,
                                                     "received_at": o.get("received-at")} if o else None})
    rec = {"day": day_s, "account": ACCOUNT, "base": BASE, "orders": rows}
    return led.write_json("tasty_sandbox_orders", day_s, f"nx3/tasty/{day_s}.json",
                          json.loads(json.dumps(rec, default=str)))


def guarded(f, *a):
    """The sandbox never stops NX3: an error is printed (without secrets) and NX3 carries on."""
    try:
        return f(*a)
    except Exception as ex:  # noqa: BLE001
        print(f"[tasty] {f.__name__} failed: {type(ex).__name__}: {str(ex)[:200]}")
        return None


def check(br=None):
    """Token, account and one dry-run buy of 1 SPY share; prints HTTP codes and counts only (no secrets, no order)."""
    br = br or broker()
    if br is None:
        print("[tasty] TASTYTRADES_CLIENT_SECRET / TASTYTRADES_REFRESH_TOKEN not set")
        return 1
    br._token()
    print("[tasty] token ok")
    acct = br.account()
    print(f"[tasty] sandbox account ...{acct[-3:]}")
    print(f"[tasty] positions: {len(br.positions())}")
    code, js = br.dry_run(body(pd.Timestamp.now(), "SPY", 1, "Buy to Open", "check"))
    data = js.get("data") or {}
    print(f"[tasty] dry run 1 SPY: HTTP {code} {_msg(js) or ''} fees {(data.get('fee-calculation') or {}).get('total-fees')} "
          f"warnings {[w.get('message') for w in data.get('warnings') or []]}")
    return 0 if code < 300 else 2


if __name__ == "__main__":
    raise SystemExit(check())
