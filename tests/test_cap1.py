import numpy as np
import pandas as pd

from tracks.news import cap1_study as C


def test_choose_prefers_smaller_cap_when_close():
    assert C.choose({2: 0.010, 3: 0.0098, 4: 0.0099, 5: 0.0101}) == 2
    assert C.choose({2: 0.001, 3: 0.002, 4: 0.004, 5: 0.0039}) == 4


def test_cap3_is_keep():
    v = C.verdict(np.full(50, 0.01) + np.linspace(-0.001, 0.001, 50), np.zeros(50), 3)
    assert v["result"] == "keep 3" and not v["passes"]


def test_other_cap_must_beat_cap3():
    rng = np.random.default_rng(0)
    s = rng.normal(0.01, 0.01, 400)
    assert C.verdict(s, rng.normal(0.003, 0.01, 400), 5)["passes"]
    assert not C.verdict(s, rng.normal(-0.003, 0.01, 400), 5)["passes"]


def test_day_row_sums_pick_minus_control():
    p = pd.DataFrame({"side": [1, -1], "ret": [0.02, -0.01], "price": [20.0, 20.0], "days": [1, 1]})
    c = pd.DataFrame({"side": [1, -1], "ret": [0.0, 0.0], "price": [20.0, 20.0], "days": [1, 1]})
    r = C.day_row(p, c)
    assert abs(r["score"] - 0.03) < 1e-9 and abs(r["long_score"] - 0.02) < 1e-9 and r["n"] == 2
