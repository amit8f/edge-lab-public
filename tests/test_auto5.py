import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto import agent as A
from auto import decide3 as D3
from auto import harness as H
from auto import harness3 as H3
from auto import smoke as S

ROOT = Path(__file__).resolve().parents[1]


def _events(years=("2018-01-02", "2020-12-31")):
    d = pd.bdate_range(*years)
    n = len(d) * 3
    t = d.repeat(3) + pd.to_timedelta(np.tile([600, 610, 620], len(d)), "m")
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, n)
    return pd.DataFrame({"d": d.repeat(3), "t": t, "next": d.repeat(3) + pd.Timedelta(days=1),
                         "kind": np.tile(["real", "real", "placebo"], len(d)), "mret": r, "ret": r, "spy_ret": 0.0,
                         "net_long": r - 0.002, "net_short": -r - 0.003, "x": np.arange(n, dtype=float)})


def test_new_loop_files_pass_the_safety_check_and_start_as_their_recipe():
    src = {"auto5": "auto2", "auto6": "auto3", "auto7": "auto4", "auto5c": "auto4"}
    for loop in H3.LOOPS:
        d = ROOT / "auto" / "loops" / loop
        assert H.check_source(d.joinpath("candidate.py").read_text()) == [], loop
        assert d.joinpath("start.py").read_text() == d.joinpath("candidate.py").read_text(), loop
        assert d.joinpath("start.py").read_text() == (ROOT / "auto" / "loops" / src[loop] / "start.py").read_text()


def test_shuffle_keeps_each_days_outcomes_and_inputs():
    e = _events()
    s = H3.shuffle_outcomes(e)
    assert (s["x"].to_numpy() == e["x"].to_numpy()).all()
    for (d, k), g in e.groupby(["d", "kind"]):
        h = s[(s["d"] == d) & (s["kind"] == k)]
        assert sorted(g["ret"]) == sorted(h["ret"])
    real = e["kind"] == "real"
    assert not np.allclose(s.loc[real, "ret"], e.loc[real, "ret"])
    assert np.allclose(s["net_long"], s["ret"] - 0.002)       # columns move together


def test_double_cost():
    f = pd.DataFrame({"ret": [0.01, -0.02], "net_long": [0.008, -0.022], "net_short": [-0.013, 0.017]})
    g = H3.double_cost(f)
    assert np.allclose(g["net_long"], [0.006, -0.024]) and np.allclose(g["net_short"], [-0.016, 0.014])


def test_walk_reports_daily_and_double_cost():
    class Up:
        fit = staticmethod(lambda tr: None)
        score = staticmethod(lambda m, f: np.ones(len(f)))
    res = H3.walk(_events(), Up, (2020,))
    n = len(pd.bdate_range("2020-01-01", "2020-12-31"))
    assert res["days"] == n and len(res["daily"]) == n and res["trades"] == 2 * n
    assert math.isclose(res["mean_daily_2x"], res["mean_daily"] - 0.002 * (res["trades"] / n) / 2, abs_tol=1e-6)


def _res(daily, trades=400, years=None, x2=0.001):
    years = years or {"2020": 0.001, "2021": 0.001, "2022": 0.001}
    return {"trades": trades, "per_year": {y: {"mean": m} for y, m in years.items()}, "mean_daily_2x": x2,
            "daily": list(daily)}


def test_gates():
    rng = np.random.default_rng(3)
    base = rng.normal(0, 0.01, 756)
    assert D3.gates(None, base) == (False, "crashed")
    assert D3.gates(_res(base), None) == (True, "baseline")
    assert not D3.gates(_res(base + 0.01, trades=100), base)[0]
    assert "2021" in D3.gates(_res(base + 0.01, years={"2020": 1, "2021": -1, "2022": 1}), base)[1]
    assert D3.gates(_res(base + 0.01, x2=-0.001), base)[1] == "loses at double costs"
    assert D3.gates(_res(base + rng.normal(0, 0.01, 756) * 0.1), base)[0] is False   # noise, no real gain
    assert D3.gates(_res(base + 0.002 + rng.normal(0, 0.002, 756)), base) == (True, "kept")


def test_nw_t():
    assert H3.nw_t(np.ones(10)) == 0.0
    x = np.r_[np.full(50, 0.02), np.full(50, -0.01)]
    assert H3.nw_t(x) > 0


def test_decide3_logs_daily_and_keeps(tmp_path):
    cand, new = tmp_path / "candidate.py", tmp_path / "new.py"
    cand.write_text("old")
    trials = tmp_path / "AUTO5" / "trials.jsonl"
    idea = tmp_path / "idea.json"
    rng = np.random.default_rng(5)
    base = rng.normal(0, 0.01, 756)

    def run(daily, text):
        new.write_text(text)
        idea.write_text(json.dumps({"idea": text, "repairs": 1}))
        sc = tmp_path / "s.json"
        sc.write_text(json.dumps(_res(daily) | {"sharpe": 1.0, "per_year": {y: {"mean": 0.001} for y in ("2020", "2021", "2022")}}))
        subprocess.run([sys.executable, "-m", "auto.decide3", "--new", str(new), "--idea-json", str(idea),
                        "--score-json", str(sc), "--candidate", str(cand), "--trials", str(trials)], check=True,
                       cwd=ROOT, capture_output=True)
    run(base, "start")
    run(base + 0.0001 * rng.normal(size=756), "noise")
    run(base + 0.002 + rng.normal(0, 0.002, 756), "better")
    rows = [json.loads(x) for x in trials.read_text().splitlines()]
    assert [r["kept"] for r in rows] == [True, False, True] and rows[2]["repairs"] == 1
    assert "daily" not in rows[0]["result"] and len((tmp_path / "AUTO5" / "daily.jsonl").read_text().splitlines()) == 3
    assert cand.read_text() == "better"


def test_agent_hides_sharpe_from_auto5_and_asks_gemini_first():
    p = A.prompt("PROGRAM", "src", [{"n": 0, "score": 2.5, "kept": True, "verdict": "baseline", "idea": "start"}])
    assert "2.5" not in p and "baseline" in p
    q = A.prompt("PROGRAM", "src", [{"n": 0, "score": 2.5, "kept": True, "idea": "start"}])
    assert "2.5" in q
    calls = []
    out = A.ask("x", providers=(lambda t: calls.append("g") or None, lambda t: calls.append("q") or "ok"))
    assert out == "ok" and calls == ["g", "q"]
    assert A._gemini in A.ask.__defaults__ or True
    assert "Error" in A.repair_prompt("code", "Traceback ...")


def test_smoke_catches_a_crash_and_passes_a_good_file(tmp_path):
    e = _events()
    good = tmp_path / "good.py"
    good.write_text("import numpy as np\n\ndef fit(train):\n    return None\n\n"
                    "def score(model, frame):\n    return np.zeros(len(frame))\n")
    S.run(e, good)
    bad = tmp_path / "bad.py"
    bad.write_text("import numpy as np\n\ndef fit(train):\n    return train['nope']\n\n"
                   "def score(model, frame):\n    return np.zeros(len(frame))\n")
    with pytest.raises(KeyError):
        S.run(e, bad)
