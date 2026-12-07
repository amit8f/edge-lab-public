import json

import dashboard.build as B


def test_boomall_open_marks_skip_settled_days(tmp_path):
    led = tmp_path / "ledger"
    (led / "days").mkdir(parents=True)
    (led / "settle").mkdir()
    (led / "days" / "2026-12-07.json").write_text(json.dumps({"status": "decided", "shorts": ["A", "B"], "longs": ["C"]}))
    (led / "days" / "2026-12-04.json").write_text(json.dumps({"status": "decided", "shorts": ["Z"], "longs": []}))
    (led / "settle" / "2026-12-04.json").write_text("{}")
    opens = lambda syms, day: {"A": 10.0, "B": 20.0, "C": 50.0}
    prices = lambda syms: {"A": 9.0, "B": 22.0, "C": 55.0, "Z": 1.0}
    un, n = B.boomall_open_marks(led, "shorts", -1, opens, prices)
    assert n == 2 and abs(un - (500 * 0.1 - 500 * 0.1)) < 1e-9
    un, n = B.boomall_open_marks(led, "longs", 1, opens, prices)
    assert n == 1 and abs(un - 50.0) < 1e-9


def test_longens5_cards_mark_first_ens_longs():
    ev = [{"symbol": s, "t": f"2026-12-07T1{i}:00", "entry_iex": 10.0, "last_price": 11.0,
           "arms": {"ENS-ALL": {"side": side, "w": 0.05}}} for i, (s, side) in enumerate(
           [("A", 1), ("B", -1), ("C", 1), ("A", 1), ("D", 1), ("E", 1), ("F", 1), ("G", 1)])]
    books = [{"name": f"LONG-ENS5 {k}", "size": 5000.0, "realized": 0.0} for k in "ABC"]
    B.mark_open_nx3(books, [{"day": "2026-12-07", "settled": False, "events": ev}])
    a, b, c = books
    assert a["open"] == 3 and abs(a["unrealized"] - 150.0) < 1e-9          # A, C, D at $500, +10%
    assert b["open"] == 5 and abs(b["unrealized"] - 150.0) < 1e-9          # A, C, D, E, F at $300
    assert c["open"] == 5 and abs(c["unrealized"] - 250.0) < 1e-9
