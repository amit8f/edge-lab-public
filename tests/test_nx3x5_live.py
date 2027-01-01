"""NX3-5X5 shadow book on synthetic decisions (no network)."""
import json
import tempfile
from pathlib import Path

import pandas as pd

from core.ledger import Ledger
from tracks.news import nx3x5_live as X


def dec(symbol, minute, e, fired=True, etb=True):
    return {"status": "decided", "symbol": symbol, "t": f"2026-11-30T{9 + minute // 60:02d}:{minute % 60:02d}:00",
            "e": e, "fired": fired, "etb": etb, "prev_c": 20.0, "dv20": 1e7}


def test_five_a_side_in_time_order():
    d = [dec(f"L{i}", 30 + i, 0.02) for i in range(7)] + [dec("NB", 40, -0.02, etb=False)] \
        + [dec(f"S{i}", 41 + i, -0.02) for i in range(6)] + [dec("NF", 50, 0.05, fired=False)]
    picks, ctrl = X.book(d, 3)
    assert [p["symbol"] for p in picks] == [f"L{i}" for i in range(5)] + [f"S{i}" for i in range(5)]
    assert [c["side"] for c in ctrl] == [p["side"] for p in picks] and ctrl == X.book(d, 3)[1]


def test_logs_from_first_day_once():
    root = Path(tempfile.mkdtemp())
    d = [dec("A", 32, 0.02)]
    assert X.close_day(root, d, pd.Timestamp("2026-11-27"), 1, 0.01) is None
    assert X.close_day(root, d, pd.Timestamp("2026-11-30"), 1, 0.01) is not None
    assert X.close_day(root, d, pd.Timestamp("2026-11-30"), 1, 0.01) is None
    rec = json.loads((root / Ledger(root).entry("nx3x5_day", "2026-11-30")["file"]).read_text())
    assert rec["longs"] == 5 and [p["symbol"] for p in rec["picks"]] == ["A"]


def test_stopped_after_last_day():
    assert X.close_day(Path(tempfile.mkdtemp()), [dec("A", 32, 0.02)], pd.Timestamp("2027-01-04"), 1, 0.01) is None
