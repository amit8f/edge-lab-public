import json

import numpy as np
import pandas as pd

from lab import health as H
from lab import movers as MV
from lab import opps as OP
from lab import run as R


def day_rec():
    ev = [
        {"symbol": "AAA", "t": "2026-12-15T09:30:00", "status": "decided", "e": 0.5, "fired": True, "skip": None,
         "side": 1, "prev_c": 10.0, "dv20": 5e7, "seen_at": "2026-12-15T08:00:00",
         "decided_at": "2026-12-15T09:31:00", "arm_e": {"RFR": [0.2, 0.1]}},
        {"symbol": "BBB", "t": "2026-12-15T09:30:00", "status": "decided", "e": 0.4, "fired": True,
         "skip": "side full", "prev_c": 20.0, "dv20": 5e7, "decided_at": "2026-12-15T09:31:00"},
        {"symbol": "CCC", "t": "2026-12-15T10:05:00", "status": "decided", "e": -0.01, "fired": False,
         "skip": "not fired", "prev_c": 30.0, "dv20": 5e7, "seen_at": "2026-12-15T10:05:10",
         "decided_at": "2026-12-15T10:06:00"},
        {"symbol": "DDD", "t": "2026-12-15T09:30:00", "status": "not in universe", "decided_at": "2026-12-15T09:31:00"},
        {"symbol": "EEE", "t": "2026-12-15T09:30:00", "status": "decided", "e": -0.6, "fired": True,
         "skip": "not easy to borrow", "prev_c": 8.0, "dv20": 5e7, "decided_at": "2026-12-15T09:31:00"},
    ]
    return {"day": "2026-12-15", "events": ev, "fire_cut": 0.18, "written_utc": "2026-12-15T21:20:00Z",
            "picks": [{"symbol": "AAA", "t": "2026-12-15T09:30:00", "side": 1}],
            "counts": {"events": 5, "decided": 4, "fired": 3, "missed": 0}}


def test_news_rows_reasons_and_times():
    df = OP.news_rows(day_rec())
    r = dict(zip(df["symbol"], df["reason"]))
    assert r == {"AAA": "picked", "BBB": "selection: side full", "CCC": "prediction: below bar",
                 "DDD": "observation: not in universe", "EEE": "execution: not borrowable"}
    a = df.set_index("symbol")
    assert a.loc["AAA", "seen_src"] == "seen_at" and a.loc["BBB", "seen_src"] == "decided_at"
    assert a.loc["AAA", "arm_RFR"] == 0.2 and pd.isna(a.loc["AAA", "arm_KRR"])
    assert (df["origin"] == "live_log").all()
    assert a.loc["EEE", "side"] == -1


def test_outcomes_join_only_decided_and_net():
    df = OP.news_rows(day_rec())
    ev = OP.outcome_events(df, "2026-12-15", "2026-12-16")
    assert set(ev["symbol"]) == {"AAA", "BBB", "CCC", "EEE"}
    t = pd.DataFrame({"symbol": ["CCC"], "t": ["2026-12-15T10:05:00"], "side": [-1], "entry_t": ["2026-12-15T10:06:00"],
                      "entry": [30.0], "exit_ac": [27.0], "ret": [-0.1], "mret": [-0.1], "price": [30.0], "days": [2]})
    out = OP.add_outcomes(df, t)
    c = out.set_index("symbol").loc["CCC"]
    assert c["net"] > 0.09 and c["net"] < 0.1          # short of a 10% fall, minus costs
    assert out["net"].notna().sum() == 1
    s = OP.day_summary(out)
    assert s["picked"] == 1 and s["by_reason"]["prediction: below bar"]["n_outcome"] == 1


def bars_frames():
    dates = pd.bdate_range("2026-11-10", "2026-12-15")
    rows = []
    for sym, px, last in (("UPP", 10.0, 11.0), ("DWN", 10.0, 9.0), ("FLT", 10.0, 10.1), ("PNY", 2.0, 2.0)):
        for i, d in enumerate(dates):
            c = last if d == dates[-1] else px
            h = c * (1.12 if sym == "PNY" and d == dates[-1] else 1.0)
            rows.append((sym, d, px, max(h, c, px), min(c, px), c, 1_000_000))
    raw = pd.DataFrame(rows, columns=["symbol", "date", "o", "h", "l", "c", "v"])
    return raw, raw.copy()


def test_census_up_down_touch_and_tiers():
    raw, adj = bars_frames()
    m = MV.census(raw, adj, "2026-12-15").set_index("symbol")
    assert set(m.index) == {"UPP", "DWN", "PNY"}
    assert m.loc["UPP", "up"] and not m.loc["UPP", "down"]
    assert m.loc["DWN", "down"]
    assert m.loc["PNY", "up"] and abs(m.loc["PNY", "ret"]) < 1e-9      # touch only, closed flat
    assert m.loc["UPP", "tier"] == "main" and m.loc["PNY", "tier"] == "penny"


def test_census_skips_long_gap():
    raw, adj = bars_frames()
    keep = ~((raw["symbol"] == "UPP") & (raw["date"] > "2026-11-20") & (raw["date"] < "2026-12-15"))
    m = MV.census(raw[keep], adj[keep], "2026-12-15")
    assert "UPP" not in set(m["symbol"])


def test_touch_first_cross_and_delays():
    t = pd.date_range("2026-12-15 09:30", periods=30, freq="min")
    c = np.r_[np.full(10, 10.0), np.full(20, 11.0)]
    b = pd.DataFrame({"t": t, "o": c, "h": c + 0.01, "l": c - 0.01, "c": c})
    b.loc[10:, "o"] = 10.9
    r = MV.touch(b, 10.0)
    assert r["dir"] == "up" and r["touch_t"] == t[10]
    assert r["px_1m"] == 10.9 and r["close_px"] == 11.0
    none = MV.touch(b.assign(h=10.0, l=10.0), 10.0)
    assert none["dir"] is None


def test_labels():
    news = OP.news_rows(day_rec())
    mv = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "DDD", "ZZZ", "EEE"],
                       "dir": ["up", "up", "up", "up", "down", "down"],
                       "ret": [0.1, 0.1, 0.1, 0.1, -0.1, -0.1],
                       "touch_t": pd.to_datetime(["2026-12-15 10:00"] * 2 + ["2026-12-15 10:00"] + ["2026-12-15 10:00"] * 3)})
    out = MV.attribute(mv, news, [{"symbol": "ZZZ", "boom1": 0.9}]).set_index("symbol")
    assert out.loc["AAA", "label"] == "picked"
    assert out.loc["BBB", "label"] == "selection: side full"
    assert out.loc["CCC", "label"] == "observation: late"          # first seen 10:05, touched 10:00
    assert out.loc["DDD", "label"] == "observation: filtered"
    assert out.loc["ZZZ", "label"] == "observation: no news" and out.loc["ZZZ", "boom_rank"] == 1
    assert out.loc["EEE", "label"] == "execution: not borrowable"
    miss = MV.attribute(mv, None, None)
    assert (miss["label"] == "unknown: news log missing").all()


def test_wrong_side_label():
    news = OP.news_rows(day_rec())
    mv = pd.DataFrame({"symbol": ["BBB"], "dir": ["down"], "ret": [-0.1],
                       "touch_t": pd.to_datetime(["2026-12-15 11:00"])})
    assert MV.attribute(mv, news, []).iloc[0]["label"] == "prediction: wrong side"


def test_reactive_costs():
    m = pd.DataFrame({"dir": ["up", "down"], "px_1m": [10.0, 10.0], "px_5m": [10.0, 10.0], "close_px": [11.0, 9.0]})
    r = MV.reactive(m)
    assert np.allclose(r["rest_1m"], [0.1, 0.1])
    assert (r["rest_1m_net"] < r["rest_1m"]).all()


def test_health_missing_and_jobs():
    inp = H.check_inputs("2026-12-15", None, None, 100, 50, 3, 1)
    st = {x["item"]: x["status"] for x in inp}
    assert st["NX3 day log"] == "missing" and st["BOOM1 picks"] == "missing" and st["Daily bars"] == "warn"

    class Resp:
        def __init__(self, j):
            self.j = j

        def json(self):
            return self.j

    now = pd.Timestamp("2026-12-16T04:00:00Z")
    runs = {"workflow_runs": [
        {"name": "nx3-live", "conclusion": "failure", "status": "completed", "created_at": "2026-12-15T15:00:00Z"},
        {"name": "listen", "conclusion": "success", "status": "completed", "created_at": "2026-12-15T15:00:00Z"},
        {"name": "nx3-live", "conclusion": "failure", "status": "completed", "created_at": "2026-12-13T15:00:00Z"},
        {"name": "other", "conclusion": "failure", "status": "completed", "created_at": "2026-12-15T15:00:00Z"}]}
    j = H.job_failures("o/r", "tok", now, get=lambda *a, **k: Resp(runs))
    assert [f["name"] for f in j["failed_24h"]] == ["nx3-live"] and j["status"] == "fail"
    assert H.overall(inp, j) == "fail"
    assert H.job_failures(None, None)["status"] == "unknown"


def test_ledger_writes_and_summary(tmp_path):
    from core.ledger import Ledger
    root = tmp_path / "lab"
    led = Ledger(root)
    news = OP.add_outcomes(OP.news_rows(day_rec()), None)
    led.write_bytes("lab_news", "2026-12-15", "news/2026-12-15.parquet", R._parquet_bytes(R._typed(news)))
    led.write_json("lab_health", "2026-12-15", "health/2026-12-15.json",
                   {"day": "2026-12-15", "inputs": [], "jobs": {}, "overall": "ok", "backfill": False})
    assert led.verify() == []
    s = R.write_summary(root, [])
    assert s["days"][0]["day"] == "2026-12-15" and s["days"][0]["news"]["events"] == 5
    json.dumps(s)


def _att_frame():
    rows = []
    for i, (sym, e, fired, picked, net, etb) in enumerate([
            ("A1", 0.3, True, True, -0.02, True), ("A2", 0.2, True, True, -0.01, True), ("A3", 0.25, True, True, 0.0, True),
            ("Z1", 0.9, True, False, 0.05, True), ("Z2", 0.8, True, False, 0.04, True),
            ("S1", -0.3, True, True, 0.01, True), ("S2", -0.9, True, False, 0.03, True), ("S3", -0.95, True, False, 0.0, False),
            ("B1", 0.01, False, False, -0.005, True)] + [(f"N{k}", 0.001 * k, False, False, 0.0001 * k, True) for k in range(12)]):
        rows.append({"symbol": sym, "status": "decided", "e": e, "fired": fired, "picked": picked, "net": net,
                     "mret": net, "etb": etb, "entry": 10.0, "exit_ac": 10.5,
                     "reason": "picked" if picked else ("selection: side full" if fired else "prediction: below bar")})
    return pd.DataFrame(rows)


def test_attribution_selection_and_execution():
    from lab import attrib as AT
    df = _att_frame()
    r = AT.ranked_picks(df)
    assert set(r["symbol"]) == {"Z1", "Z2", "A1", "S2", "S1"}            # S3 not borrowable
    entry = [{"kind": "entry", "symbol": "A1", "http": 200, "body": {"side": "buy"}, "alpaca": {"filled_avg_price": "10.1"}},
             {"kind": "entry", "symbol": "S1", "http": 422, "body": {"side": "sell"}, "alpaca": {}, "message": "halt"}]
    exit_ = [{"kind": "exit", "symbol": "A1", "alpaca": {"filled_avg_price": "10.5"}}]
    a = AT.day(df, entry, exit_)
    assert a["selection"]["picked_were_top_ranked"] == 2 and a["selection"]["order_effect"] < 0
    assert abs(a["execution"]["entry_slip"] - (-0.01)) < 1e-9 and a["execution"]["exit_slip"] == 0
    assert a["execution"]["rejected"][0]["symbol"] == "S1"
    assert a["prediction"]["ic"] is not None
    assert AT.verdict(a).startswith("Biggest drag")


def test_report_markdown_weekly_and_ai_guard():
    from lab import attrib as AT
    from lab import report as RP
    a = AT.day(_att_frame())
    mv = {"by_tier": {"main": {"up": 3, "down": 2}}, "by_label": {"observation: no news": 4, "picked": 1},
          "reactive": {"5m": {"n": 5, "mean_net": -0.004, "share_positive": 0.4}}}
    rep = RP.daily("2026-12-16", mv, None, a, {"overall": "fail", "inputs": [
        {"item": "BOOM1 picks", "status": "missing", "note": "none"}], "jobs": {"failed_24h": []}}, AT.verdict(a))
    md = rep["markdown"]
    assert "BOOM1 picks" in md and "observation: no news: 4 (80%)" in md and "| selection |" in md
    assert RP.numbers_ok("Most movers (80%) had no news.", md)
    assert not RP.numbers_ok("NX3 made 12.7% today.", md)
    w = RP.weekly([rep, rep], "| X1 | news | 2026-12-15 | idea | src | pre | FAILED 2026-12-16 |\n", ("2026-12-14", "2026-12-18"))
    assert "observation: no news: 8" in w and "X1" in w

    class R:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "It made 99.9% today."}]}}]}
    import os
    os.environ["GEMINI_API_KEY"] = "k"
    try:
        assert RP.ai_summary(md, post=lambda *x, **k: R()) is None      # a number not in the table drops it
    finally:
        del os.environ["GEMINI_API_KEY"]


def test_alert_skips_duplicate_titles():
    from lab import report as RP

    class G:
        def json(self):
            return [{"title": "Lab alert 2026-12-16: x"}]
    assert RP.alert("o/r", "t", "Lab alert 2026-12-16: x", "b", post=None, get=lambda *a, **k: G()) == "exists"
    assert RP.alert(None, None, "t", "b") is None
