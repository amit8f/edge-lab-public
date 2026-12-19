"""Dashboard data step and tree export (synthetic data only, no network)."""
import json
from pathlib import Path

import numpy as np
import pytest

from dashboard import build as B
from dashboard import export_trees as E


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("ALPACA_"):
            monkeypatch.delenv(k, raising=False)


def test_walk_matches_xgboost(tmp_path):
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = np.nan_to_num(X[:, 0]) - 0.5 * np.nan_to_num(X[:, 2]) + rng.normal(scale=0.1, size=400)
    m = xgb.train({"max_depth": 3, "eta": 0.3, "objective": "reg:squarederror", "base_score": 0.1},
                  xgb.DMatrix(X, label=y), num_boost_round=20)
    m.save_model(tmp_path / "m.json")
    meta = {"sha256": {"news": "x"}, "inputs": ["a", "b", "c", "d"], "fire_cut": 0.2}
    c = E.compact(json.loads((tmp_path / "m.json").read_text()), meta)
    margin = m.predict(xgb.DMatrix(X), output_margin=True)
    for i in range(len(X)):
        row = [None if np.isnan(v) else float(v) for v in X[i]]
        assert E.score(c, row) == pytest.approx(float(margin[i]), abs=1e-5)


def test_effect_blanks_only_news_inputs():
    tree = {"l": [1, -1, -1], "r": [2, -1, -1], "f": [0, 0, 0], "c": [0.5, -1.0, 1.0], "d": [True, False, False]}
    model = {"base_score": 0.0, "inputs": ["lm_neg", "px"], "no_news": {"lm_neg": 0.0}, "trees": [tree]}
    assert E.walk(tree, [None, 0])[1] == [0, 1]          # missing follows default_left
    assert E.effect(model, [0.9, 3.0]) == 2.0             # news 0.9 -> right (+1), blanked 0 -> left (-1)


def _w(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)


def _state(tmp_path):
    st = tmp_path / "st"
    nx = st / "state-nx3" / "nx3"
    rows = [{"status": "decided", "symbol": "AAA", "e": 0.3, "fired": True, "side": "long", "entry_iex": 10.0,
             "inputs": {"lm_neg": 0.1}, "headline": "never copied"},
            {"status": "decided", "symbol": "BBB", "e": 0.01, "fired": False, "side": None, "entry_iex": 20.0},
            {"status": "missed", "symbol": "CCC"}]
    _w(nx / "days" / "2026-10-29" / "decisions.jsonl", "\n".join(json.dumps(r) for r in rows).replace("0.01", "NaN"))
    _w(nx / "nx3" / "days" / "2026-10-29.json", {"picks": [{"symbol": "AAA"}], "control": [{"symbol": "BBB", "side": "long"}]})
    _w(nx / "nx3" / "settled" / "2026-10-29.json", {"day": "2026-10-29", "trades": [
        {"symbol": "AAA", "role": "picks", "net": 0.02, "entry": 10.0, "exit_ac": 10.2, "t": "2026-10-29T14:00", "days": 2},
        {"symbol": "BBB", "role": "control", "net": -0.01}]})
    _w(nx / "nx3" / "settled" / "2026-10-27.json", {"day": "2026-10-27", "excluded": True,
                                            "trades": [{"symbol": "Z", "role": "picks", "net": 0.5}]})
    _w(st / "state-watch" / "watch" / "books.json", {"books": {
        "PICK-MAIN": {"start": 5000, "trips": [{"net": 50}], "pos": {"X": {"qty": 2, "entry": 10, "last": 11, "side": -1}}},
        "PICK-MAIN-coin": {"start": 5000, "trips": [], "pos": {}}}})
    _w(st / "state-ai" / "ai" / "books.json", {"books": {"B": {"trips": None, "pos": None}}})
    return st


def test_books_from_synthetic_state(tmp_path):
    st = _state(tmp_path)
    nx3 = B.nx3_books(st)[0]
    assert (nx3["closed"], nx3["excluded_days"]) == (1, ["2026-10-27"])     # the excluded bug day doesn't count
    assert nx3["realized"] == pytest.approx(10.0) and nx3["pnl_pct"] == pytest.approx(0.2)
    w = {b["name"]: b for b in B.watch_books(st)}
    assert w["PICK-MAIN"]["unrealized"] == -2 and w["PICK-MAIN-coin"]["control"]
    assert B.ai_books(st)[0]["closed"] == 0                                 # None trips don't crash
    assert B.paper_books(st)[0]["closed"] == 0 and B.nx1_book(st)[0]["closed"] == 0


def test_nx3_days_keeps_inputs_and_drops_text(tmp_path, monkeypatch):
    st = _state(tmp_path)
    monkeypatch.setattr(B, "skipped_moves", lambda day, nxt, rows: {"AAA": 0.03, "BBB": -0.02})
    d = B.nx3_days(st, tmp_path / "cache")[0]
    assert d["counts"] == {"seen": 3, "decided": 2, "missed": 1, "fired": 1, "picks": 1}
    a, b = d["events"]
    assert a["inputs"] == {"lm_neg": 0.1} and "headline" not in a and a["result"]["net"] == 0.02
    assert b["e"] is None and b["next_move"] == -0.02
    assert d["control"][0]["result"]["net"] == -0.01
    assert json.loads((tmp_path / "cache" / "nx3_moves_2026-10-29.json").read_text())["AAA"] == 0.03


def test_ideas_status(tmp_path):
    _w(tmp_path / "research" / "IDEAS.md", "\n".join([
        "| ID | Track | Registered | Idea | Prereg | Results | Outcome |", "|---|---|---|---|---|---|---|",
        "| X1 | main | 2026-10-01 | a | prereg/X1.md | | FAILED: t 0.4 |",
        "| X2 | main | 2026-10-01 | b | prereg/X2.md | | Registered |",
        "| NX3 | news | 2026-10-01 | c | prereg/NX3.md | | FAILED v1; PASS v2 |"]))
    got = {i["id"]: i["status"] for i in B.ideas(tmp_path, [])}
    assert got == {"X1": "failed", "X2": "open", "NX3": "live"}


def test_accounts_without_keys_and_build(tmp_path, monkeypatch):
    assert all(r["status"] == "secrets not set" for r in B.account_rows(get=None))
    st = _state(tmp_path)
    monkeypatch.setattr(B, "skipped_moves", lambda *a: {})
    _w(tmp_path / "research" / "IDEAS.md", "| ID | Track | Registered | Idea | Prereg | Results | Outcome |\n")
    res = B.build(st, tmp_path / "out", repo_root=tmp_path)
    j = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert j["books"][0]["name"] == "NX3" and j["jobs"] == [] and res["nx3"][0]["day"] == "2026-10-29"


def test_nx3_all_book_and_its_day_button(tmp_path):
    st = _state(tmp_path)
    root = st / "state-nx3" / "nx3"
    _w(root / "nx3all" / "days" / "2026-10-29.json", {"picks": [{"symbol": "AAA", "side": 1, "w": 0.08, "w_llm": 0.06}]})
    _w(root / "nx3all" / "settled" / "2026-10-29.json", {"day": "2026-10-29", "trades": [
        {"symbol": "AAA", "role": "picks", "w": 0.08, "net": 0.05}, {"symbol": "BBB", "role": "control", "w": 0.08, "net": 0.0}]})
    b = {x["name"]: x for x in B.nx3_books(st)}["NX3-ALL"]
    assert (b["closed"], b["open"]) == (1, 0) and b["realized"] == pytest.approx(20.0)
    assert B.arm_picks(root, "2026-10-29")["ALL"]["AAA"] == {"side": 1, "net": 0.05, "w": 0.08, "w_llm": 0.06}


def test_sp1_row(tmp_path):
    from core.ledger import Ledger
    led = Ledger(tmp_path / "state" / "sp1")
    led.write_json("SP1_candidate", "111", "candidates/111.json", {"candidate": True})
    led.write_json("SP1_candidate", "333", "candidates/333.json", {"candidate": False})
    led.write_json("SP1_entry", "111", "entries/111.json", {"symbol": "SPNA"})
    sp = next(b for b in B.log_books(tmp_path) if b["name"] == "SP1")
    assert (sp["closed"], sp["open"], sp["candidates"]) == (0, 1, 1)


def test_nx3all_picks_before_the_close(monkeypatch):
    cut = json.loads(Path("research/results/NX3/nx3_v1_meta.json").read_text())["fire_cut"]
    rows = [{"symbol": "A", "t": "2026-11-02T09:31", "e": 2 * cut, "fired": True, "etb": True},
            {"symbol": "B", "t": "2026-11-02T09:32", "e": -1.2 * cut, "fired": True, "etb": False},    # hard to borrow
            {"symbol": "C", "t": "2026-11-02T09:33", "e": -1.5 * cut, "fired": True, "etb": True},
            {"symbol": "D", "t": "2026-11-02T09:34", "e": 0.5 * cut, "fired": False, "etb": True}]
    got = B._nx3all_so_far(rows)
    assert set(got) == {"A", "C"} and got["A"]["side"] == 1 and got["C"]["side"] == -1
    assert got["A"]["w"] == pytest.approx(0.10) and got["C"]["w"] == pytest.approx(0.075)


def test_open_nx3_trades_count_in_the_book_percent():
    books = [B._book("NX3", "NX3", 100, 3, 0, realized=-21.76, size=5000.0),
             B._book("NX3-ALL", "NX3-ALL", 30, 0, 0, realized=0, size=5000.0), B._book("OTHER", "X", 1, 0, 0, realized=1, size=100.0)]
    days = [{"day": "2026-11-02", "settled": False, "excluded": None, "events": [
                {"symbol": "A", "side": 1, "entry_iex": 10.0, "last_price": 11.0, "arms": {"ALL": {"side": 1, "w": 0.1}}},
                {"symbol": "B", "side": -1, "entry_iex": 20.0, "last_price": 19.0, "arms": {}},
                {"symbol": "C", "side": None, "entry_iex": 5.0, "last_price": 6.0, "arms": {"ALL": {"side": -1, "w": 0.05}}}]},
            {"day": "2026-10-29", "settled": True, "excluded": None, "events": [
                {"symbol": "Z", "side": 1, "entry_iex": 1.0, "last_price": 9.0, "arms": {}}]}]
    B.mark_open_nx3(books, days)
    nx3, allb, other = books
    assert nx3["open"] == 2 and nx3["unrealized"] == pytest.approx(500 * 0.1 + 500 * 0.05)        # settled day ignored
    assert nx3["pnl_pct"] == pytest.approx(100 * (-21.76 + 75.0) / 5000)
    assert allb["open"] == 2 and allb["unrealized"] == pytest.approx(5000 * 0.1 * 0.1 + 5000 * 0.05 * -1 * 0.2)
    assert other["unrealized"] is None


def test_nx3all_has_no_provisional_picks_before_its_first_day(tmp_path):
    rows = [{"symbol": "A", "t": "2026-10-30T09:31", "e": 9.9, "fired": True, "etb": True}]
    assert "ALL" not in B.arm_picks(tmp_path, "2026-10-30", rows)
    assert "ALL" in B.arm_picks(tmp_path, "2026-11-02", rows)


def test_hi_books_live_picks_and_open_marks():
    cut = float(json.loads(Path("research/results/NX3/nx3_v1_meta.json").read_text())["fire_cut"])
    rows = [{"symbol": "AAA", "t": "2026-11-05T09:30:00", "fired": True, "e": 2.0 * cut, "etb": True},
            {"symbol": "BBB", "t": "2026-11-05T09:31:00", "fired": True, "e": 1.2 * cut, "etb": True},   # fires but below 1.5
            {"symbol": "CCC", "t": "2026-11-05T09:32:00", "fired": True, "e": -1.8 * cut, "etb": False}]  # hard to borrow
    hi = B._hi_so_far(rows, "HI")
    assert list(hi) == ["AAA"] and hi["AAA"]["side"] == 1
    assert list(B._hi_so_far(rows, "ALLHI")) == ["AAA"]
    day = {"settled": False, "events": [{"entry_iex": 10.0, "last_price": 11.0, "arms": {"HI": {"side": 1}, "ALLHI": {"side": 1, "w": 0.1}}}]}
    books = [{"name": "NX3-HI", "size": 5000.0, "realized": 0.0}, {"name": "NX3-ALL-HI", "size": 5000.0, "realized": 0.0}]
    B.mark_open_nx3(books, [day])
    assert books[0]["open"] == 1 and abs(books[0]["pnl_pct"] - 1.0) < 1e-9      # 500 * 10% = 50 on 5,000
    assert books[1]["open"] == 1 and abs(books[1]["pnl_pct"] - 1.0) < 1e-9      # 5000 * 0.1 * 10% = 50


def test_vote_and_cost1_open_trades_are_marked_like_nx3():
    day = {"settled": False, "events": [{"entry_iex": 10.0, "last_price": 11.0,
           "arms": {"VOTE": {"side": 1, "w": 0.1}, "COST1": {"side": -1, "w": 0.05, "pending": "spread not read yet"}}}]}
    books = [{"name": "NXM-VOTE", "size": 5000.0, "realized": 0.0}, {"name": "COST1", "size": 5000.0, "realized": 0.0}]
    B.mark_open_nx3(books, [day])
    assert books[0]["open"] == 1 and abs(books[0]["pnl_pct"] - 1.0) < 1e-9
    assert books[1]["open"] == 1 and abs(books[1]["pnl_pct"] + 0.5) < 1e-9


def test_agent_arm_picks_take_skip_flip(tmp_path):
    (tmp_path / "nx3agent" / "days").mkdir(parents=True)
    (tmp_path / "nx3agent" / "settled").mkdir(parents=True)
    ev = [{"symbol": "AAA", "side": 1, "w": 0.01, "action": "TAKE"}, {"symbol": "BBB", "side": 1, "w": 0.01, "action": "SKIP"},
          {"symbol": "CCC", "side": -1, "w": 0.01, "action": "FLIP"}]
    (tmp_path / "nx3agent" / "days" / "2026-11-05.json").write_text(json.dumps({"events": ev}))
    (tmp_path / "nx3agent" / "settled" / "2026-11-05.json").write_text(json.dumps({"trades": [
        {"symbol": "AAA", "role": "tree", "net": 0.02}, {"symbol": "CCC", "role": "flip", "net": -0.01}]}))
    out = B.arm_picks(tmp_path, "2026-11-05")["AGENT"]
    assert list(out) == ["AAA", "CCC"]
    assert out["AAA"]["side"] == 1 and out["AAA"]["net"] == 0.02
    assert out["CCC"]["side"] == 1 and out["CCC"]["net"] == -0.01          # flipped short becomes a long


def test_workflow_timeouts(tmp_path):
    from dashboard import build as B
    w = tmp_path / ".github" / "workflows"
    w.mkdir(parents=True)
    (w / "a.yml").write_text("jobs:\n  x:\n    timeout-minutes: 15\n  y:\n    timeout-minutes: 350\n")
    (w / "b.yml").write_text("jobs:\n  x:\n    runs-on: ubuntu\n")
    assert B.workflow_timeouts(tmp_path) == {".github/workflows/a.yml": 350}


def test_boomshort_book(tmp_path):
    import json as _j

    from dashboard import build as DB
    led = tmp_path / "state-boomshort" / "boomshort" / "ledger"
    (led / "settle").mkdir(parents=True)
    (led / "days").mkdir()
    (led / "days" / "2026-11-09.json").write_text("{}")
    (led / "settle" / "2026-11-09.json").write_text(_j.dumps({"trades": {"A": {"status": "settled", "net": 0.01},
                                                                         "B": {"status": "no bars"}}, "pnl_usd": 5.0}))
    b = DB.boomshort_book(tmp_path)[0]
    assert b["name"] == "BOOM-SHORT" and b["closed"] == 1 and b["realized"] == 5.0 and abs(b["pnl_pct"] - 0.1) < 1e-9


def test_history_sim_sizes_by_confidence_and_fits_the_book(tmp_path):
    d = tmp_path / "research" / "results" / "NX3"
    d.mkdir(parents=True)
    (d / "NX3_fired_trades_KRR.csv").write_text(
        "d,symbol,side,conf,net,year\n2019-01-02,A,long,1.0,0.02,2019\n2019-01-02,B,short,2.0,-0.01,2019\n2019-01-03,C,long,1.5,0.01,2019\n")
    s = B.history_sim(tmp_path, "NXK-KRR", step=1)
    assert s["trades"] == 3 and s["days"] == 2 and len(s["curve"]) == 2
    assert abs(s["end"] - (5000 + 5000 * (0.05 * 0.02 - 0.10 * 0.01 + 0.075 * 0.01))) < 1e-6
    assert B.history_sim(tmp_path, "NXK2-CAT") is None


def test_krr_export_matches_the_pipeline():
    from sklearn.impute import SimpleImputer
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from dashboard import export_krr as K
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = np.nan_to_num(X[:, 0]) + rng.normal(scale=0.1, size=300)
    p = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      make_pipeline(Nystroem(gamma=0.2, n_components=40, random_state=0), Ridge(alpha=1.0))).fit(X, y)
    m = K.compact(p, ["a", "b", "c", "d", "e"], 0.1)
    got = np.array([K.score(m, list(x))[0] for x in X[:50]])
    assert np.allclose(got, p.predict(X[:50]), atol=1e-5)
    assert len(m["w"]) == 40 and len(m["L"]) == 40


def test_boomshort_days_for_the_live_tab(tmp_path, monkeypatch):
    import json as _j

    from dashboard import build as DB
    led = tmp_path / "state-boomshort" / "boomshort" / "ledger"
    (led / "settle").mkdir(parents=True)
    (led / "days").mkdir()
    picks = [{"symbol": "A", "boom1": 0.5, "d6": -0.3, "pm_gap": 0.05, "prev_c": 10.0},
             {"symbol": "B", "boom1": 0.4, "d6": 0.2, "pm_gap": -0.01, "prev_c": 20.0},
             {"symbol": "C", "boom1": 0.3, "d6": 0.1, "pm_gap": 0.0, "prev_c": 5.0}]
    (led / "days" / "2026-11-09.json").write_text(_j.dumps({"status": "missed", "reason": "late"}))
    (led / "days" / "2026-11-11.json").write_text(_j.dumps({"status": "decided", "universe": 2500, "picks": picks,
                                                           "shorts": ["A"], "control": ["C"]}))
    (led / "settle" / "2026-11-09.json").write_text(_j.dumps({"trades": {}, "pnl_usd": 0.0}))
    monkeypatch.setattr(DB, "latest_prices", lambda syms: {s: 9.0 for s in syms})
    monkeypatch.setattr(DB, "day_ranges", lambda syms, day: {"A": (10.0, 10.2, 9.0), "B": (20.0, 21.0, 19.5)})
    d = DB.boomshort_days(tmp_path)
    assert [x["day"] for x in d] == ["2026-11-11", "2026-11-09"] and d[1]["status"] == "missed"
    p = {x["symbol"]: x for x in d[0]["picks"]}
    assert [x["symbol"] for x in d[0]["picks"]] == ["A", "C", "B"]        # most bearish direction score first
    assert p["A"]["role"] == "short" and p["C"]["role"] == "control" and p["B"]["role"] is None
    assert p["A"]["last_price"] == 9.0 and "last_price" not in p["B"]     # only open trades get a live price
    assert p["A"]["move"]["hit"] and not p["B"]["move"]["hit"] and p["C"]["move"] is None   # A fell 10% from the open
    assert d[0]["boom1_hits"] == 1 and d[0]["boom1_priced"] == 2
    assert DB.boom_move((10.0, 10.8, 10.0))["hit"] and not DB.boom_move((10.0, 10.79, 9.21))["hit"]


def test_boom1_book_counts_finished_days_only(tmp_path, monkeypatch):
    import json as _j

    from dashboard import build as DB
    days = tmp_path / "state-boomshort" / "boomshort" / "ledger" / "days"
    days.mkdir(parents=True)
    pk = lambda *s: _j.dumps({"picks": [{"symbol": x} for x in s]})
    (days / "2026-11-10.json").write_text(pk("A", "B", "C"))
    (days / "2026-11-11.json").write_text(_j.dumps({"status": "error"}))      # crashed: no picks
    (days / "2026-11-13.json").write_text(pk("A"))                           # today: not finished
    rng = {"A": (10.0, 11.0, 9.9), "B": (10.0, 10.2, 9.0), "C": (10.0, 10.1, 9.95)}
    monkeypatch.setattr(DB, "day_ranges", lambda syms, day: {s: rng[s] for s in syms if s != "C" or day == "2026-11-10"})
    b = DB.boom1_book(tmp_path, today="2026-11-13")[0]
    assert b["name"] == "BOOM1" and b["closed"] == 1 and b["picks"] == 3 and b["hits"] == 2
    assert abs(b["hit_rate"] - 2 / 3) < 1e-9 and b["note"].startswith("2 of 3 picks")


def test_boom_tab_totals(tmp_path, monkeypatch):
    import json as _j

    from dashboard import build as DB
    gap = DB._gap_days
    monkeypatch.setattr(DB, "_gap_days", lambda stems, today=None: gap(stems, "2026-11-13"))
    led = tmp_path / "state-boomshort" / "boomshort" / "ledger"
    (led / "settle").mkdir(parents=True)
    (led / "days").mkdir()
    (led / "days" / "2026-11-11.json").write_text(_j.dumps({"status": "missed", "reason": "late"}))
    (led / "days" / "2026-11-12.json").write_text(_j.dumps({"status": "decided"}))
    (led / "settle" / "2026-11-12.json").write_text(_j.dumps({
        "trades": {"A": {"status": "settled", "net": 0.04}, "B": {"status": "settled", "net": -0.02}},
        "control": {"C": {"status": "settled", "net": 0.01}}, "pnl_usd": 10.0}))
    t = DB.boom_tab(tmp_path, [{"day": "2026-11-12", "picks": 20, "hits": 11}])
    assert t["boom1"]["hit_rate"] == 0.55 and t["boom1"]["picks"] == 20
    s = t["short"]
    assert s["trades"] == 2 and s["wins"] == 1 and abs(s["mean"] - 0.01) < 1e-12 and s["control_mean"] == 0.01
    assert s["pnl_pct"] == 0.2 and s["missed"] == 1 and s["days"][0]["day"] == "2026-11-12"


def test_boom_day_text_says_what_it_did():
    from dashboard import build as DB
    assert DB.boom_day_text({"status": "missed", "reason": "run started after 9:35 ET"}).endswith("started too late.")
    assert "after the open" in DB.boom_day_text({"status": "missed", "reason": "decision finished after 9:35 ET"})
    assert DB.boom_day_text({"status": "decided", "shorts": ["A", "B"]}) == "Shorted A, B at the open."
    t = DB.boom_day_text({"status": "decided", "shorts": [], "cut": -0.119,
                          "picks": [{"symbol": "VIR", "d6": -0.037}, {"symbol": "X", "d6": 0.2}]})
    assert "VIR at -0.037" in t and "-0.119 or lower" in t


def test_boom_picks_lists_all_twenty_most_bearish_first():
    from dashboard import build as DB
    rec = {"shorts": ["B"], "picks": [{"symbol": "A", "d6": 0.1, "boom1": 0.7, "pm_gap": 0.02, "pre_news": 1.0},
                                      {"symbol": "B", "d6": -0.2, "boom1": 0.6, "pm_gap": -0.03, "pre_news": 0.0,
                                       "why_down": [["pre-market move", 0.3]]}]}
    p = DB.boom_picks(rec)
    assert [x["symbol"] for x in p] == ["B", "A"] and p[0]["shorted"] and not p[1]["shorted"]
    assert p[0]["why_down"] == [["pre-market move", 0.3]] and p[1]["pre_news"] is True


def test_crytrend_book(tmp_path):
    import json as _j

    from dashboard import build as DB
    assert DB.crytrend_book(tmp_path) == []
    d = tmp_path / "state-crytrend" / "crytrend"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(_j.dumps({"first_day": "2026-11-14", "rule_usd": 1020.0, "twin_usd": 990.0, "held": ["BTC"],
                                              "round_trips": 1, "min_round_trips": 8, "judged": "2027-12-31"}))
    b = DB.crytrend_book(tmp_path)[0]
    assert b["closed"] == 1 and b["target"] == 8 and b["open"] == 1 and abs(b["pnl_pct"] - 2.0) < 1e-9
    assert "Holding BTC" in b["note"] and "-1.00%" in b["note"]


def test_crydayfwd_book(tmp_path):
    import json as _j

    from dashboard import build as DB
    assert DB.crydayfwd_book(tmp_path)[0]["closed"] == 0 and DB.crydayfwd_book(tmp_path)[0]["pnl_pct"] is None
    d = tmp_path / "state-cryday" / "cryday"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(_j.dumps({"first": "2026-11-15 00:00:00", "through": "2026-11-30 19:30:00", "min_trades": 50,
                                              "read_at": 100, "summary": {"trades": 3, "book_total": 0.012}}))
    b = DB.crydayfwd_book(tmp_path)[0]
    assert b["closed"] == 3 and b["target"] == 50 and abs(b["pnl_pct"] - 1.2) < 1e-9 and "2026-11-30" in b["note"]
    (d / "summary.json").write_text('{"first": "2026-11-15", "through": "2026-11-30", "min_trades": 50, "read_at": 100, '
                                    '"summary": {"trades": 0, "mean_net": NaN}}')
    assert DB.crydayfwd_book(tmp_path)[0]["pnl_pct"] == 0


def test_cryslow_books(tmp_path):
    import json as _j

    from dashboard import build as DB
    assert [b["closed"] for b in DB.cryslow_books(tmp_path)] == [0, 0]
    d = tmp_path / "state-cryslow" / "cryslow"
    d.mkdir(parents=True)
    bk = lambda usd: {"days": 16, "usd": usd, "last_day": "2026-11-30"}
    (d / "summary.json").write_text(_j.dumps({"first_day": "2026-11-15", "judged": "2027-12-31",
                                              "books": {"CRY-WIDE": bk(1010.0), "CRY-MOM": bk(980.0), "TWIN": bk(1005.0)}}))
    w, m = DB.cryslow_books(tmp_path)
    assert abs(w["pnl_pct"] - 1.0) < 1e-9 and abs(m["pnl_pct"] + 2.0) < 1e-9 and "+0.50%" in w["note"] and w["closed"] == 16


def test_pick2bad_book(tmp_path):
    import json as _j

    from dashboard import build as DB
    b = DB.pick2bad_book(tmp_path)[0]
    assert b["closed"] == 0 and b["target"] == 30 and "Nov 16" in b["note"]
    d = tmp_path / "state-pick2bad" / "pick2bad"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(_j.dumps({"first_day": "2026-11-16", "days": 5, "days_with_trades": 1, "trades": 2,
                                              "book_usd": 5050.0, "mean_net": 0.02, "mean_ctrl": -0.01, "min_days": 60,
                                              "min_trades": 30, "judged": "2027-12-31"}))
    b = DB.pick2bad_book(tmp_path)[0]
    assert b["closed"] == 2 and abs(b["pnl_pct"] - 1.0) < 1e-9 and "1 of 5 days" in b["note"] and "-1.00%" in b["note"]


def test_loops_read_each_branch_trials(tmp_path):
    import json as _j

    from dashboard import build as B
    f = tmp_path / "auto2" / "research" / "results" / "AUTO2"
    f.mkdir(parents=True)
    rows = [{"n": 0, "idea": "start", "score": 0.2, "kept": True}, {"n": 1, "idea": "a", "score": 0.1, "kept": False},
            {"n": 2, "idea": "b", "score": 0.4, "kept": True}]
    (f / "trials.jsonl").write_text("".join(_j.dumps(r) + "\n" for r in rows))
    L = {x["name"]: x for x in B.loops(tmp_path)}
    assert L["AUTO2"]["trials"] == 3 and L["AUTO2"]["start_score"] == 0.2 and L["AUTO2"]["best_score"] == 0.4
    assert L["AUTO2"]["kept"] == 1 and L["AUTO2"]["last"][0]["n"] == 2 and L["AUTO1"]["trials"] == 0


def test_stale_iex_print_is_replaced_by_the_sip_price_at_decision():
    from dashboard import build as B
    rows = [{"symbol": "AIOK", "side": 1, "entry_iex": 8.98, "entry_iex_t": "2026-11-25T20:59:23.7Z",
             "decided_at": "2026-11-27T09:39:55.58"},
            {"symbol": "OK", "side": 1, "entry_iex": 10.0, "entry_iex_t": "2026-11-27T14:39:00Z",
             "decided_at": "2026-11-27T09:39:55"}]
    asked = []

    def get(path, p):
        asked.append(p)
        return {"bars": {p["symbols"]: [{"o": 5.39}]}}
    assert B.stale_entries("2026-11-27", rows, get=get) == {"AIOK": 5.39}
    assert asked[0]["start"] == "2026-11-27T14:39:00Z" and asked[0]["feed"] == "sip"


def test_latest_prices_use_the_sip_close_when_the_iex_print_is_old(monkeypatch):
    from dashboard import build as B

    def get(path, p):
        if path == "/stocks/trades/latest":
            return {"trades": {"AIOK": {"p": 5.12, "t": "2020-01-02T15:00:00Z"}}}
        return {"bars": {"AIOK": [{"t": "2026-11-26T05:00:00Z", "c": 5.0}, {"t": "2026-11-27T05:00:00Z", "c": 4.52}]}}
    monkeypatch.setattr(B, "alpaca_get", get)
    assert B.latest_prices({"AIOK"}) == {"AIOK": 4.52}


def test_boom_tab_lists_days_with_no_log(tmp_path):
    import json as _j

    from dashboard import build as DB
    assert DB._gap_days(["2026-12-07", "2026-12-09"], "2026-12-11") == ["2026-12-08", "2026-12-10"]
    assert "2026-11-26" not in DB._gap_days(["2026-11-25"], "2026-11-28")      # Thanksgiving
    led = tmp_path / "state-boomshort" / "boomshort" / "ledger"
    (led / "days").mkdir(parents=True)
    for d in ("2026-12-09", "2026-12-11"):
        (led / "days" / f"{d}.json").write_text(_j.dumps({"status": "missed" if d == "2026-12-11" else "decided",
                                                          "picks": [] if d == "2026-12-11" else [{"symbol": "A"}]}))
    days = DB.boom1_days(tmp_path, "2026-12-14")
    missed = {d["day"]: d["missed"] for d in days if d.get("missed")}
    assert missed["2026-12-10"].startswith("no pick list") and missed["2026-12-11"].endswith("too late")


def test_tasty_row(tmp_path):
    assert B.tasty_row(tmp_path)["status"] == "no orders logged yet"
    f = tmp_path / "state-nx3" / "nx3" / "nx3" / "tasty"
    f.mkdir(parents=True)
    b = {"legs": [{"symbol": "AAA", "quantity": 49}]}
    (f / "2026-12-18.json").write_text(json.dumps({"orders": [
        {"kind": "entry", "symbol": "AAA", "body": b, "http": 201, "entry_iex": 10.0,
         "tasty": {"filled_qty": 49, "fill_price": 10.1}},
        {"kind": "entry", "symbol": "NOPE", "body": b, "dry": {"http": 422}}]}))
    r = B.tasty_row(tmp_path)
    assert r["status"].startswith("1 days, 1 buys sent, 1 filled, 1 refused") and "+1.00%" in r["status"]
    assert round(r["positions"][0]["pl_pct"], 2) == 1.0
