import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from dashboard import build as B
from tracks.news import instant_live as IL
from tracks.news import nx1_study as N
from tracks.news import nx3_study as S


def _cal():
    return pd.DataFrame({"date": pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-09"]),
                         "open": ["09:30"] * 3, "close": ["16:00"] * 3})


def _rows(items):
    base = {"lm_neg": 0, "lm_pos": 1, "fb_pos": 0.5, "fb_neg": 0.1, "fb_neu": 0.4, "head_len": 10.0}
    return pd.DataFrame([dict(base, id=i, symbol=s, t=pd.Timestamp(t), **{f"f_{k}": 0 for k in N.FLAGS})
                         for i, (s, t) in enumerate(items)])


def _dec(sym, etb=True):
    inp = {k: 0.0 for k in ["novelty", *N.STOCK_INPUTS, *N.MARKET_INPUTS]}
    return {"symbol": sym, "status": "decided", "t": "2026-12-08 09:30:00", "prev_c": 10.0, "etb": etb, "inputs": inp}


def _bars(t, c):
    return pd.DataFrame({"t": pd.to_datetime(t), "c": c, "o": c, "v": [100] * len(c)})


def _setup():
    ses = S.sessions(_cal()).set_index("date").loc[pd.Timestamp("2026-12-08")].copy()
    ses["date"] = pd.Timestamp("2026-12-08")
    day = SimpleNamespace(rows=_rows([("UP", "2026-12-08 07:00"), ("DN", "2026-12-08 08:00"), ("LATE", "2026-12-08 10:00"),
                                      ("NOB", "2026-12-08 06:00")]),
                          decisions=[_dec("UP"), _dec("DN"), _dec("LATE"), _dec("NOB", etb=False)])
    bars = {"UP": _bars(["2026-12-08 06:58"], [11.0]), "DN": _bars(["2026-12-08 07:50"], [9.0]),
            "NOB": _bars(["2026-12-08 05:00"], [9.5]), "SPY": _bars(["2026-12-08 04:30"], [600.0])}
    # NX3 follows r_open's sign (UP long, DN and NOB short; NOB isn't easy to borrow so it is dropped); the arm never fires
    eff = lambda X: 100 * X[:, S.INPUTS.index("r_open")]
    arms = {"LGBM": SimpleNamespace(effect=lambda X: np.zeros(len(X)), cut=1.0)}
    kw = dict(arms=arms, bars_fn=lambda: bars, spy_fn=lambda: 590.0)
    return ses, day, eff, kw


def test_live_picks_tau_entry_and_borrow(tmp_path):
    ses, day, eff, kw = _setup()
    rec = IL.live_picks(tmp_path, day, pd.Timestamp("2026-12-08"), ses, {}, eff, 1.0, **kw)
    got = {(p["symbol"], p["side"]) for p in rec["models"]["NX3"]}
    assert got == {("UP", 1), ("DN", -1)} and rec["models"]["LGBM"] == []
    up = [p for p in rec["models"]["NX3"] if p["symbol"] == "UP"][0]
    assert up["tau"] == "2026-12-08 07:01:00" and up["px_tau"] == 11.0
    assert (tmp_path / "instant" / "live" / "2026-12-08.json").exists()
    assert IL.live_picks(tmp_path, day, pd.Timestamp("2026-12-08"), ses, {}, eff, 1.0, **kw) is None   # once a day
    assert IL.live_picks(tmp_path, day, pd.Timestamp("2026-12-04"), ses, {}, eff, 1.0, **kw) is None   # before day one


def test_close_settle_and_dashboard(tmp_path):
    ses, day, eff, kw = _setup()
    d = pd.Timestamp("2026-12-08")
    quote = lambda sym, start, side: None if sym == "DN" else (start, 11.1, 0.001)
    IL.close(tmp_path, day, d, ses, {}, eff, 1.0, quote=quote, **kw)
    rec = json.loads((tmp_path / "instant" / "days" / "2026-12-08.json").read_text())
    up = [t for t in rec["models"]["NX3"] if t["symbol"] == "UP"][0]
    assert up["fill"] == 11.1 and up["entry_t"] == "2026-12-08 07:02:00"
    b = {x["name"]: x for x in B.instant_books(tmp_path, prices=lambda s: {"UP": 12.21, "DN": 8.0})}
    assert b["INSTANT-NX3"]["open"] == 1 and abs(b["INSTANT-NX3"]["unrealized"] - 50.0) < 1e-6   # DN had no quote
    closes = {(s, pd.Timestamp(x)): (c, c) for s, c in (("UP", 12.21), ("DN", 8.0))
              for x in ("2026-12-07", "2026-12-08", "2026-12-09")}
    out = IL.settle(tmp_path, _cal(), pd.Timestamp("2026-12-09"), {}, closes=lambda: closes)
    assert len(out) == 1
    st = json.loads((tmp_path / "instant" / "settled" / "2026-12-08.json").read_text())
    t = st["models"]["NX3"]["trades"]
    assert [x["symbol"] for x in t] == ["UP"] and abs(t[0]["net"] - (0.1 - IL.E.commission(11.1))) < 1e-9
    b = {x["name"]: x for x in B.instant_books(tmp_path, prices=lambda s: {})}
    assert b["INSTANT-NX3"]["closed"] == 1 and b["INSTANT-NX3"]["open"] == 0 and len(b) == 10


def test_early_events_universe_and_dashboard_preview(tmp_path):
    from tracks.news import instant_early as IE
    ses, day, eff, kw = _setup()
    ctx = {s: {"uni": s != "NOB", "prev_c": 10.0, **{k: 0.0 for k in N.STOCK_INPUTS}} for s in ("UP", "DN", "NOB")}
    nd = pd.DataFrame({"symbol": ["UP"], "date": pd.to_datetime(["2026-12-01"])})
    ev = IE.events(day.rows, ses, ctx, {"spy_r1": 0.0, "spy_r5": 0.0}, nd, {"DN"})
    assert set(ev["symbol"]) == {"UP", "DN"} and ev.set_index("symbol").loc["UP", "novelty"] == 1.0
    x = IL.with_intraday(ev, kw["bars_fn"](), 590.0)
    IE.write(tmp_path / "early", pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-08 08:30"), x,
             IL.models(eff, 1.0, kw["arms"]))
    b = {z["name"]: z for z in B.instant_books(tmp_path / "nx3", prices=lambda s: {"UP": 12.1, "DN": 9.0},
                                               early=tmp_path / "early")}
    assert b["INSTANT-NX3"]["open"] == 2 and abs(b["INSTANT-NX3"]["unrealized"] - 50.0) < 1e-6


def test_instant_feed_for_the_day_list(tmp_path):
    st = tmp_path
    live = st / "state-instant" / "instant" / "live"
    live.mkdir(parents=True)
    live.joinpath("2026-12-07.json").write_text(json.dumps({"day": "2026-12-07", "preview": True, "models": {
        "NX3": [{"symbol": "UP", "side": 1, "e": 2.0, "tau": "2026-12-07 07:01:00", "px_tau": 10.0}]}}))
    f = B.instant_feed(st, prices=lambda s: {"UP": 11.0})
    p = f[0]["models"]["NX3"][0]
    assert f[0]["day"] == "2026-12-07" and p["t"] == "2026-12-07T07:01:00" and p["entry"] == 10.0 and p["last_price"] == 11.0
