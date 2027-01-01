import json

from dashboard import build as B


def _w(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def test_live_tab_arms_for_vote_cost1_surv1(tmp_path):
    d = "2026-11-25"
    _w(tmp_path / "nxvote/days" / f"{d}.json", {"picks": [{"symbol": "AAA", "side": 1, "w": 0.06}]})
    _w(tmp_path / "nxvote/settled" / f"{d}.json", {"trades": [{"symbol": "AAA", "role": "picks", "net": 0.01}]})
    _w(tmp_path / "cost1/settled" / f"{d}.json", {"trades": [{"symbol": "BBB", "side": -1, "w": 0.05, "net_m": -0.002, "kept": True},
                                                            {"symbol": "CCC", "side": 1, "w": 0.05, "net_m": -0.03, "kept": False}]})
    _w(tmp_path / "surv1long/settled" / f"{d}.json", {"trades": [{"symbol": "DDD", "side": 1, "w": 0.07, "net": 0.04}]})
    out = B.arm_picks(tmp_path, d)
    assert out["VOTE"] == {"AAA": {"side": 1, "net": 0.01, "w": 0.06}}
    assert set(out["COST1"]) == {"BBB"} and out["SURV1"]["DDD"]["net"] == 0.04


def test_vote_and_allhi_copies_before_settlement(tmp_path):
    d = "2026-11-25"
    rows = [{"symbol": "AAA", "t": "2026-11-25 09:31", "vote_e": 1.6, "etb": True},
            {"symbol": "BBB", "t": "2026-11-25 09:32", "vote_e": -1.2, "etb": False},
            {"symbol": "CCC", "t": "2026-11-25 09:33", "vote_e": None}]
    live = B._vote_so_far(rows)
    assert set(live) == {"AAA"} and live["AAA"]["side"] == 1 and live["AAA"]["live"]
    _w(tmp_path / "nx3allhi/days" / f"{d}.json", {"picks": [{"symbol": "EEE", "side": 1, "w": 0.08}]})
    out = B.arm_picks(tmp_path, d)
    assert out["COST1"]["EEE"]["net"] is None and out["SURV1"]["EEE"]["side"] == 1


def test_x5_book_card_counts_settled_picks(tmp_path):
    import json
    from dashboard import build as B
    root = tmp_path / "state-nx3" / "nx3"
    (root / "nx3x5" / "settled").mkdir(parents=True)
    (root / "nx3" / "settled").mkdir(parents=True)
    t = [{"symbol": "A", "role": "picks", "side": 1, "net": 0.02}, {"symbol": "B", "role": "control", "side": 1, "net": 0.0}]
    (root / "nx3x5" / "settled" / "2026-11-30.json").write_text(json.dumps({"day": "2026-11-30", "trades": t}))
    (root / "nx3" / "settled" / "2026-11-30.json").write_text(json.dumps({"day": "2026-11-30", "trades": t[:1]}))
    b = B.x5_books(tmp_path)[0]
    assert b["name"] == "NX3-5X5" and b["idea"] == "CAP1"


def test_wire1_cards_show_both_arms(tmp_path):
    import json
    from dashboard import build as B
    sd = tmp_path / "state-wire1" / "wire1" / "settled"
    sd.mkdir(parents=True)
    rec = {"day": "2026-12-01", "arms": {"HI": {"trades": [{"role": "picks", "net": 0.01}]}, "NX3": {"trades": []}}}
    (sd / "2026-12-01.json").write_text(json.dumps(rec))
    b = B.wire1_books(tmp_path)
    assert [x["name"] for x in b] == ["WIRE1-HI", "WIRE1-NX3"] and b[0]["idea"] == "WIRE1"


def test_p2own_card(tmp_path):
    book = {"closed": [{"idea": "P2", "pnl": 5.0, "notional": 100.0}], "open": [], "pending_entries": []}
    ctrl = {"closed": [{"idea": "P2c", "pnl": -1.0, "notional": 100.0}], "open": []}
    _w(tmp_path / "state/paper/days/2026-12-02.json", {"book": {"closed": [], "open": []}, "p2own_book": book,
                                                       "p2own_control_book": ctrl})
    out = {b["name"]: b for b in B.paper_books(tmp_path)}
    assert out["P2-OWN"]["closed"] == 1 and out["P2-OWN"]["realized"] == 5.0 and out["P2-OWN"]["target"] == 30
    assert "+5.00%" in out["P2-OWN"]["note"] and "-1.00%" in out["P2-OWN"]["note"]
    _w(tmp_path / "state/paper/days/2026-12-02.json", {"book": {"closed": [], "open": []}})
    assert {b["name"]: b for b in B.paper_books(tmp_path)}["P2-OWN"]["closed"] == 0


def test_nxe_exl_card_and_arm_status(tmp_path):
    root = tmp_path / "state-nx3/nx3/nxe_exl/days"
    _w(root / "2026-11-30.json", {"day": "2026-11-30", "trades": [{"stop_atr": 2.0, "target_atr": 3.0},
                                                                {"stop_atr": None, "target_atr": None}]})
    b = B.nxe_exl_book(tmp_path)[0]
    assert b["closed"] == 1 and "1 of 2" in b["note"] and b["last_log"] == "2026-11-30"
    (tmp_path / "research").mkdir()
    (tmp_path / "research/IDEAS.md").write_text(
        "| ID | Track | Registered | Idea | Source | Pre-registration | Outcome |\\n|---|---|---|---|---|---|---|\n"
        "| NX3 | news | 2026-10-23 | x | y | z | PASSED |\n"
        "| NX3-EXIT | news | 2026-11-13 | x | y | z | FAILED 2026-11-28 |\n"
        "| NXM-LGBM, NXM-LIN | news | 2026-10-28 | x | y | z | PASSED |\n")
    st = {x["id"]: x["status"] for x in B.ideas(tmp_path, [{"idea": "NX3"}, {"idea": "NXM"}])}
    assert st == {"NX3": "live", "NX3-EXIT": "failed", "NXM-LGBM, NXM-LIN": "live"}


def test_enshi_live_picks_from_logged_scores():
    from dashboard import build as B
    rows = [{"symbol": "AAA", "t": "2026-12-02 09:31", "ens_e": 1.6, "etb": True},
            {"symbol": "BBB", "t": "2026-12-02 09:32", "ens_e": -2.0, "etb": False},
            {"symbol": "CCC", "t": "2026-12-02 09:33", "ens_e": 1.4, "etb": True},
            {"symbol": "DDD", "t": "2026-12-02 09:34", "ens_e": -1.5, "etb": True},
            {"symbol": "EEE", "t": "2026-12-02 09:35", "ens_e": None}]
    got = B._enshi_so_far(rows)
    assert {k: v["side"] for k, v in got.items()} == {"AAA": 1, "DDD": -1}


def test_sides_split_and_verdict_t():
    from dashboard.build import _sides
    days = [(f"2026-11-{d:02d}", [{"side": 1, "net": 0.01 * (d % 3)}, {"side": -1, "net": -0.005}]) for d in range(1, 29)]
    s = _sides(days, verdict_at=20)
    assert s["longs"]["n"] == 28 and s["shorts"]["n"] == 28
    assert abs(s["shorts"]["usd"] - 500 * -0.005 * 28) < 1e-9
    assert s["shorts"]["t"] is None            # constant series: no variance, no t
    assert s["longs"]["t"] is not None and s["longs"]["t"] > 0
    assert _sides(days, verdict_at=100)["longs"]["t"] is None


def test_longens5_cards(tmp_path):
    import json
    from dashboard.build import nx3_books
    d = tmp_path / "state-nx3" / "nx3" / "longens5" / "settled"
    d.mkdir(parents=True)
    tr = [{"symbol": s, "role": "picks", "net": 0.01} for s in "ABCDE"] + [{"symbol": "Z", "role": "control", "net": 0.0}]
    (d / "2026-12-04.json").write_text(json.dumps({"day": "2026-12-04", "trades": tr,
                                                    "pnl": {"A": 15.0, "B": 15.0, "C": 25.0, "control_B": 1.0,
                                                            "chosen_A": list("ABC"), "chosen_B": list("ABCDE")}}))
    books = {b["name"]: b for b in nx3_books(tmp_path)}
    assert books["LONG-ENS5 A"]["closed"] == 3 and books["LONG-ENS5 B"]["closed"] == 5
    assert books["LONG-ENS5 C"]["realized"] == 25.0 and books["LONG-ENS5 B"]["control_usd"] == 1.0


def test_p1all_card(tmp_path):
    book = {"closed": [{"idea": "P1", "pnl": 4.0, "notional": 100.0}],
            "open": [{"symbol": "AAA", "side": "short", "notional": 100.0, "entry_price": 2.0, "last_price": 1.8}]}
    _w(tmp_path / "state/paper/days/2027-01-05.json", {"book": {"closed": [], "open": []}, "p1all_book": book, "p1all_control_book": {}})
    b = {x["name"]: x for x in B.paper_books(tmp_path)}["P1-ALL"]
    assert (b["closed"], b["open"], b["target"], b["realized"]) == (1, 1, 100, 4.0) and round(b["unrealized"], 2) == 10.0
    assert "+4.00%" in b["note"]


def test_cost1_leaves_the_live_tab_after_its_last_day(tmp_path):
    _w(tmp_path / "nx3allhi/days/2027-01-04.json", {"picks": [{"symbol": "EEE", "side": 1, "w": 0.08}]})
    out = B.arm_picks(tmp_path, "2027-01-04")
    assert "COST1" not in out and "EEE" in out["SURV1"]
