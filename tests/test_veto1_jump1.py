import numpy as np
import pandas as pd

from tracks.news import jump1_study as J
from tracks.news import veto1_study as V

IDX = """Form Type   Company Name                 CIK         Date Filed  File Name
---------------------------------------------------------------------------------------------------
NT 10-K          ACME CORP                     1234567     2023-03-31  edgar/data/1234567/0001.txt
NT 10-Q          BETA INC                      7654321     2023-05-16  edgar/data/7654321/0002.txt
NT 11-K          GAMMA PLAN                    1111111     2023-06-29  edgar/data/1111111/0003.txt
10-K             ACME CORP                     1234567     2023-04-14  edgar/data/1234567/0004.txt
"""


def test_nt_rows_keep_only_late_10k_10q_notices():
    df = V.nt_rows(IDX)
    assert list(df["form"]) == ["NT 10-K", "NT 10-Q"] and df["cik"].tolist() == [1234567, 7654321]
    assert df["filed"].iloc[0] == pd.Timestamp("2023-03-31")


def test_veto_window_is_60_days_and_excludes_the_trade_day():
    nt = pd.DataFrame({"symbol": ["ACME"], "filed": pd.to_datetime(["2023-03-31"])})
    tr = pd.DataFrame({"symbol": ["ACME", "ACME", "ACME", "ACME", "BETA"],
                       "d": pd.to_datetime(["2023-03-31", "2023-04-01", "2023-05-30", "2023-05-31", "2023-04-03"])})
    assert V.vetoed(tr, nt).tolist() == [False, True, True, False, False]


def test_jump_and_verdict():
    assert np.isclose(J.jump_of({"r_open": 0.10, "r_react": 0.05}), 0.155)
    assert np.isnan(J.jump_of({"r_open": None, "r_react": 0.0}))
    b = pd.DataFrame({"day": [f"2026-06-{i % 28 + 1:02d}" for i in range(80)], "net": [0.02] * 40 + [-0.01] * 40,
                      "mins_open": [0.0] * 40 + [30.0] * 40, "jump": [0.2] * 40 + [0.0] * 40})
    v = J.verdict(b, 0.1)
    assert v["jump1"] == 40 and v["net_per_trade"] == 0.02 and v["gap"] > 0
    assert J.verdict(b.head(10), 0.1)["passes"] is None


def test_wire_leads_match_by_title_and_skip_first_reads():
    from core import listener as LI
    from tracks.news import wire_speed as W
    w = pd.DataFrame({"source": ["PR Newswire", "PR Newswire", "Business Wire"],
                      "sha": [LI.title_sha("Acme Wins Contract"), LI.title_sha("Old item"), LI.title_sha("Beta Q3")],
                      "first_seen": pd.to_datetime(["2026-11-25T13:00:00Z", "2026-11-25T09:00:00Z",
                                                    "2026-11-25T14:00:00Z"], utc=True),
                      "window_s": [20.0, None, 20.0], "tickers": ["ACME", "", "BETA"]})
    bz = pd.DataFrame({"headline": ["ACME wins contract!", "Old item", "Beta Q3"],
                       "created_at": ["2026-11-25T13:01:30Z", "2026-11-25T09:05:00Z", "2026-11-25T13:59:50Z"],
                       "symbols": ["ACME", "", "BETA"]})
    m = W.leads(w, bz).set_index("source")
    assert len(m) == 2 and m.loc["PR Newswire", "lead_s"] == 90 and m.loc["Business Wire", "lead_s"] == -10
    s = W.summary(W.leads(w, bz))
    assert s["all"]["matched"] == 2 and s["all"]["share_earlier_60s"] == 0.5


def test_jump_book_keeps_only_preopen_big_jump_buys(tmp_path):
    import json as js

    from dashboard import build as B
    root = tmp_path / "state-nx3" / "nx3"
    day = root / "days" / "2026-12-01"
    day.mkdir(parents=True)
    dec = [{"status": "decided", "symbol": "AAA", "inputs": {"mins_open": 0.0, "r_open": 0.10, "r_react": 0.0}},
           {"status": "decided", "symbol": "BBB", "inputs": {"mins_open": 0.0, "r_open": 0.02, "r_react": 0.0}},
           {"status": "decided", "symbol": "CCC", "inputs": {"mins_open": 45.0, "r_open": 0.20, "r_react": 0.0}}]
    (day / "decisions.jsonl").write_text("\n".join(js.dumps(x) for x in dec))
    sd = root / "nx3hi" / "settled"
    sd.mkdir(parents=True)
    tr = [{"symbol": s, "role": "picks", "side": 1, "net": 0.02} for s in ("AAA", "BBB", "CCC")]
    (sd / "2026-12-01.json").write_text(js.dumps({"day": "2026-12-01", "trades": tr}))
    (sd / "2026-11-27.json").write_text(js.dumps({"day": "2026-11-27", "trades": tr}))   # before the start: ignored
    (card,) = B.jump_books(tmp_path)
    assert card["closed"] == 1 and card["skipped"] == 2 and abs(card["realized"] - 10.0) < 1e-9


def test_wire_check_finds_same_symbol_copy_with_a_different_title():
    from tracks.news import wire_speed as W
    t0 = pd.Timestamp("2026-11-20 14:00", tz="UTC")
    w = pd.DataFrame({"source": ["PR Newswire"], "sha": ["x"], "first_seen": [t0], "window_s": [20.0], "tickers": ["ABCD"]})
    bz = pd.DataFrame({"id": [1, 2], "created_at": [(t0 + pd.Timedelta(seconds=40)).isoformat(),
                                                    (t0 + pd.Timedelta(hours=2)).isoformat()],
                       "headline": ["other words", "a later write-up"], "symbols": ["ABCD", "ABCD"],
                       "author": ["PRNewswire", "Benzinga Newsdesk"], "source": ["benzinga", "benzinga"]})
    c = W.check(w, bz, W.leads(w, bz))
    s = c["same_symbol_any_title"]
    assert s["with_a_benzinga_article"] == 1 and s["median_lead_s"] == 40.0 and s["share_within_2min_after"] == 1.0
