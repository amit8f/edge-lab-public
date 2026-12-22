"""MERGE1 on synthetic decisions (no network): the vote, slot order, control, start day and settlement; and the books
stopped with it: no new days or entries after 2026-12-23, held positions still closed."""
import json

import numpy as np
import pandas as pd

from core.ledger import Ledger
from dashboard import build as B
from tests.test_nx3all_orders import Broker, Day
from tests.test_nx3all_orders import dec as odec
from tests.test_nxm_live import Lin, dec
from tracks.news import merge1_live as G
from tracks.news import nx3all_live as A
from tracks.news import nx3all_orders as OA
from tracks.news import nxm_live as M

D = pd.Timestamp("2026-12-24")
MODELS = {a: Lin(1) for a in M.ARMS}


def ev(sym, minute, x, etb=True, e=None):
    return dec(sym, minute, x, etb) | {"e": x if e is None else e}


def test_score_averages_clipped_votes_and_a_missing_vote_gives_nan():
    assert np.allclose(G.merged([[8, 0, 0, 0, 0, 0, 0, 0], [1] * 8]), [3 / 8, 1])
    assert np.isnan(G.merged([[np.nan] + [2] * 7])[0])


def test_strongest_first_at_the_same_time_then_time_order_with_quotas_and_borrow():
    d = [ev("AAA", 31, 1.1), ev("BBB", 31, 1.2), ev("CCC", 31, 1.5), ev("DDD", 31, 2.0), ev("EEE", 40, 2.9),
         ev("FFF", 31, -2, etb=False), ev("GGG", 50, -1), ev("HHH", 35, 0.9)]
    p, c = G.book(d, MODELS, 1.0, 7)
    assert [(x["symbol"], x["side"]) for x in p] == [("DDD", 1), ("CCC", 1), ("BBB", 1), ("GGG", -1)]
    assert [x["side"] for x in c] == [1, 1, 1, -1] and c == G.book(d, MODELS, 1.0, 7)[1]
    assert G.book([ev("AAA", 31, 2) | {"e": None}], MODELS, 1.0, 7) == ([], []) == G.book([], MODELS, 1.0, 7)


def test_nx3s_vote_is_its_effect_over_its_cut():
    d = [ev("AAA", 31, 1.0, e=0.1)]
    assert len(G.book(d, MODELS, 0.1, 7)[0]) == 1 and not G.book(d, MODELS, 0.2, 7)[0]


class Api:
    def settle_trades(self, x, cal):
        return x.assign(entry=10.0, exit_ac=11.0, ret=0.1, spy_ret=0.0, price=10.0, days=1)


def test_a_day_logs_once_from_the_first_day_and_settles(tmp_path, monkeypatch):
    monkeypatch.setattr("tracks.news.nx1_study.net", lambda t: t["side"] * t["ret"])
    d = [ev("AAA", 31, 2), ev("BBB", 40, -2), ev("CCC", 45, 0.1)]
    assert G.close_day(tmp_path, d, pd.Timestamp("2026-12-23"), 1, 1.0, MODELS) is None
    assert G.close_day(tmp_path, d, D, 1, 1.0, MODELS) is not None
    assert G.close_day(tmp_path, d, D, 1, 1.0, MODELS) is None
    cal = pd.DataFrame({"date": pd.to_datetime(["2026-12-24", "2026-12-28"])})
    assert G.settle(tmp_path, Api(), cal, D) == []
    assert len(G.settle(tmp_path, Api(), cal, pd.Timestamp("2026-12-28"))) == 1
    res = json.loads((tmp_path / Ledger(tmp_path).entry("merge1_settle", "2026-12-24")["file"]).read_text())
    assert [t["symbol"] for t in res["trades"] if t["role"] == "picks"] == ["AAA", "BBB"]
    assert abs(res["book_pnl"]) < 1e-9


def test_dashboard_shows_the_same_picks_before_the_close(monkeypatch):
    cut = json.loads((B.Path("research/results/NX3/nx3_v1_meta.json")).read_text())["fire_cut"]
    rows = [ev(s, m, x, e=x * cut) | {"arm_e": {a: [x, 1.0] for a in M.ARMS}}
            for s, m, x in (("AAA", 31, 1.1), ("BBB", 31, 1.2), ("CCC", 31, 1.5), ("DDD", 31, 2.0), ("GGG", 50, -1))]
    want = {p["symbol"]: p["side"] for p in G.book(rows, MODELS, cut, 7)[0]}
    assert {k: v["side"] for k, v in B._merge1_so_far(rows).items()} == want and len(want) == 4
    late, before = B._arms_so_far(rows, "2026-12-24"), B._arms_so_far(rows, "2026-12-23")
    assert not {"KRR", "CAT", "LGBM-ALL"} & set(late) and "LIN" in late
    assert {"KRR", "CAT", "LGBM-ALL"} <= set(before)


def test_stopped_books_log_nothing_new(tmp_path):
    d = [ev("AAA", 31, 2) | {"fired": True}, ev("BBB", 40, -2) | {"fired": True}]
    M.close_day(tmp_path, d, D, 1, MODELS)
    rec = json.loads((tmp_path / Ledger(tmp_path).entry("nxm_day", "2026-12-24")["file"]).read_text())
    assert set(rec["arms"]) == set(M.ARMS) - {"KRR", "CAT"}
    assert M.close_day_all(tmp_path, d, D, 1, MODELS) is None
    assert A.close_day(tmp_path, d, D, 1, 1.0, call=lambda *a: "") is None
    last = pd.Timestamp("2026-12-23")
    M.close_day(tmp_path, d, last, 1, MODELS)
    rec = json.loads((tmp_path / Ledger(tmp_path).entry("nxm_day", "2026-12-23")["file"]).read_text())
    assert set(rec["arms"]) == set(M.ARMS) and M.close_day_all(tmp_path, d, last, 1, MODELS) is not None


def test_stopped_account_gets_no_entries_but_its_positions_are_closed():
    day, br = Day([odec("a", "AAA", 0.4, 50.0)]), Broker({"OLD": {"qty": "-3"}})
    OA.send_entries(day, D, br)
    assert br.sent == []
    OA.send_exits(day, D, br)
    assert [(b["symbol"], b["side"], b["qty"]) for b in br.sent] == [("OLD", "buy", "3")]
    OA.send_entries(day, pd.Timestamp("2026-12-23"), br)
    assert len(br.sent) == 2
