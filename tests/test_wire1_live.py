"""WIRE1 helpers on synthetic feeds (no network)."""
import pandas as pd

from tracks.news import wire1_live as W


def item(link, title, pub="2026-11-30T12:00:00+00:00", summary=""):
    return {"title": title, "link": link, "published": pub, "summary": summary}


def test_wire_news_keeps_new_single_ticker_releases_timed_at_first_sight():
    now = pd.Timestamp("2026-11-30 07:05")
    prev_close = pd.Timestamp("2026-11-27 16:00")
    items = [("PR Newswire", item("a", "Acme (NASDAQ: ACME) raises guidance")),
             ("PR Newswire", item("b", "Two (NYSE: AAA) and (NYSE: BBB) merge")),
             ("PR Newswire", item("c", "No ticker here")),
             ("Newsfile", item("d", "Old (NASDAQ: OLD) news", pub="2026-11-27T15:00:00+00:00")),
             ("PR Newswire", item("e", "Seen (NASDAQ: SEEN) before"))]
    news, keys = W.wire_news(items, {"PR Newswire|e"}, now, prev_close)
    assert list(news["symbols"]) == ["ACME"] and set(keys) == {"PR Newswire|a", "PR Newswire|b", "PR Newswire|c",
                                                                "Newsfile|d"}
    assert pd.Timestamp(news["created_at"].iloc[0]) == pd.Timestamp("2026-11-30 12:05", tz="UTC")


def test_books_give_both_arms_with_matching_controls():
    def dec(s, m, e, side):
        return {"status": "decided", "symbol": s, "t": f"2026-11-30T09:{m:02d}:00", "e": e, "fired": True,
                "etb": True, "side": side, "prev_c": 10.0, "dv20": 1e7}
    d = [dec("A", 31, 0.012, 1), dec("B", 32, 0.03, 1), dec("C", 33, -0.03, -1)]
    b = W.books(d, 0.01, 7)
    assert [p["symbol"] for p in b["NX3"]["picks"]] == ["A", "B", "C"]
    assert [p["symbol"] for p in b["HI"]["picks"]] == ["B", "C"]
    assert [c["side"] for c in b["HI"]["control"]] == [1, -1]
