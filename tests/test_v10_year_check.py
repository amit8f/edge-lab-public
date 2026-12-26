"""V10's year check on synthetic data (no network)."""
import json

import numpy as np
import pandas as pd

from tracks.news import llm, n1_screen as n1, v10_year_check as v


def test_parse_years():
    assert v.parse_years("1: 2024\n2. **2023**\n3: unsure\n9: 2020", 4) == [2024, 2023, None, None]


def test_year_in_text():
    hit = ["Acme FY26 outlook", "Acme sees 2025 sales up", "Best of '24"]
    miss = ["Acme cuts Q2 outlook", "Acme's 20 stores close", "Acme target raised to $2,025"]
    assert all(v.YEAR_IN_TEXT.search(h) for h in hit) and not any(v.YEAR_IN_TEXT.search(h) for h in miss)


def test_control_rows_same_months_and_no_written_year():
    def news(y):
        t = pd.date_range(f"{y}-01-05", f"{y}-11-30", freq="12h", tz="UTC")
        return pd.DataFrame({"id": range(len(t)), "created_at": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "symbols": "X",
                             "headline": [f"h{i} up" if i % 2 else f"h{i} in {y}" for i in range(len(t))]})
    r = v.control_rows({2024: news(2024), 2025: news(2025)})
    assert set(r["year"]) == {2024, 2025} and not r["headline"].str.contains("in 20").any()
    assert r["t"].dt.month.between(2, 9).all() and (r["t"].dt.year == r["year"]).all()


def items(n):
    return pd.DataFrame({"group": "control", "key": [f"k{i}" for i in range(n)], "symbol": "X",
                         "headline": "h", "year": 2024})


def test_ask_years_caps_resumes_and_stops_on_quota(tmp_path):
    p, reply = tmp_path / "y.jsonl", "\n".join(f"{i}: 2024" for i in range(1, 51))
    assert v.ask_years(items(120), "groq", "m", p, call=lambda m, t: reply, max_requests=1) is False
    assert len(v.load_guesses(p)) == 50

    def quota(m, t):
        raise llm.QuotaExhausted("day")
    assert v.ask_years(items(120), "groq", "m", p, call=quota) is False
    assert v.ask_years(items(50), "groq", "m", p, call=quota) is True          # nothing left to ask


def test_year_prompt_reaches_the_model_and_labels_keep_theirs(monkeypatch):
    seen = []
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(llm, "_post", lambda u, h, body, p: seen.append(json.dumps(body)) or
                        {"choices": [{"message": {"content": ""}}], "candidates": []})
    for f in (llm.groq, llm.gemini):
        f("m", "t", system=v.SYSTEM)
        f("m", "t")
    assert ["give the year" in s for s in seen] == [True, False, True, False]
    assert ["You label financial" in s for s in seen] == [False, True, False, True]


def test_recognition_finds_a_model_that_knows_and_one_that_guesses():
    year = np.repeat([2021, 2022, 2023, 2024, 2025], 300)
    knows = v.recognition(pd.DataFrame({"year": year, "guess": year}))
    assert knows["gap"] == 1 and knows["right_year_2021_2024"] == 1
    rng = np.random.default_rng(1)
    blind = v.recognition(pd.DataFrame({"year": year, "guess": rng.choice([2023, 2024, 2025], len(year))}))
    assert blind["ci95"][0] < 0 < blind["ci95"][1]


def test_split_trades():
    rng = np.random.default_rng(2)
    n = 600
    d = pd.DataFrame({"entry": rng.choice(pd.bdate_range("2025-02-03", periods=100), n), "knew": rng.random(n) < 0.5})
    noise = rng.normal(0, 0.03, n)
    assert v.split_trades(d.assign(short3=noise + 0.02 * d["knew"]))["verdict"] == "memory warning"
    assert v.split_trades(d.assign(short3=noise))["verdict"] == "no sign of memory"
    assert v.split_trades(d.assign(short3=noise, knew=[True] * 10 + [False] * (n - 10)))["verdict"] == "too few trades to say"


def test_frozen_sample_survives_a_universe_rebuild(tmp_path, monkeypatch):
    t = pd.date_range("2025-03-03 13:00", periods=40, freq="6h", tz="UTC")
    news = pd.DataFrame({"id": range(40), "created_at": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "symbols": "X",
                         "headline": [f"h{i}" for i in range(40)]})
    monkeypatch.setattr(n1.news_history, "load_range", lambda *a: news)
    cal = pd.bdate_range("2025-02-03", "2025-04-30")
    pd.DataFrame({"o": 1.0, "c": 1.0}, index=cal).to_parquet(tmp_path / "spy.parquet")
    cfg = {**n1.IDEAS["n1b"], "sample": 10, "keys": tmp_path / "keys.json"}
    m = {"a": {"cutoff": "2025-01-31"}}

    def universe(days):
        pd.DataFrame({"date": days, "symbol": "X"}).to_parquet(tmp_path / "universe.parquet")
    universe(cal)
    first = set(n1.items_in_universe(tmp_path, m, cfg)[0]["key"])
    universe(cal.delete(21))                                      # a rebuild loses one stock-day
    assert set(n1.items_in_universe(tmp_path, m, cfg)[0]["key"]) != first
    cfg["keys"].write_text(json.dumps(sorted(first)))
    got, funnel = n1.items_in_universe(tmp_path, m, cfg)
    assert set(got["key"]) == first and funnel["sampled"] == 10 and got["entry"].notna().all()
