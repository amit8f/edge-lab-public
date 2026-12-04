import numpy as np
import pandas as pd

from tracks.news import longens3q_study as Q


def ev(rows):
    return pd.DataFrame([dict(symbol=s, d=pd.Timestamp(d), t=pd.Timestamp(f"{d} 09:{30 + m:02d}"),
                              entry_t=pd.Timestamp(f"{d} 09:31"), e_ENS=e, ret=r, price=20.0, days=1, kind="real")
                         for s, d, m, e, r in rows])


def test_candidates_and_filter():
    rows = [(f"L{i}", "2020-01-02", i, 1.5, 0.01) for i in range(6)] + [("S", "2020-01-02", 0, -2.0, -0.01),
                                                                       ("H", "2025-10-02", 0, 2.0, 0.5)]
    c = Q.candidates(ev(rows))
    assert c["d"].max() < Q.HOLDOUT
    picks = c[c["role"] == "pick"]
    assert list(picks["symbol"]) == [f"L{i}" for i in range(6)]
    c["hs_in"] = [0.01 if s == "L0" else (np.nan if s == "L1" else 0.001) for s in c["symbol"]]
    ch = Q.choose(c)
    assert list(ch[ch["role"] == "pick"]["symbol"]) == ["L1", "L2", "L3"]     # L0 too wide, L1 no quote = keep
    assert (ch["side"] == 1).all() and (ch["role"] == "ctrl").sum() == 3


def test_measured_cost_uses_entry_half_spread_only():
    p = ev([("A", "2020-01-02", 1, 2.0, 0.02)]).assign(hs_in=[0.003], side=1)
    m = Q.measured(p)[0]
    assert 0.02 - 0.003 - 0.002 < m < 0.02 - 0.003          # commission is small at $500 of a $20 stock


def test_report_and_quotes_stage(tmp_path, monkeypatch):
    rows = [(f"X{i}", f"20{19 + i % 7}-03-0{1 + i % 5}", i % 20, 2.0, 0.02 + 0.001 * (i % 3)) for i in range(140)]
    e = ev(rows)
    monkeypatch.setattr(Q, "load", lambda cache, state: e)
    assert Q.stage_quotes("c", tmp_path, 1e12, fetch=lambda syms, t: {s: 0.002 for s in syms})
    Q.stage_run("c", tmp_path, tmp_path / "out")
    import json
    r = json.loads((tmp_path / "out" / "LONGENS3Q_result.json").read_text())
    assert r["quotes"]["with_quote"] == 1.0 and r["book"]["trades"] > 0
    assert r["verdict"]["result"] in ("passed", "failed")
