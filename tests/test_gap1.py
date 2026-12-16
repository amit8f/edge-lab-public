import numpy as np
import pandas as pd

from tracks.news import gap1_study as G


def _data(effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-02", "2025-09-30")
    fired, ev = [], []
    for d in days[::3]:
        for k in range(8):
            side = "long" if k % 2 == 0 else "short"
            gap = rng.normal(0, 0.03)
            sym = f"S{k}"
            prev = 10.0
            entry = prev * (1 + gap) if side == "long" else prev * (1 - gap)
            fired.append({"d": d.strftime("%Y-%m-%d"), "symbol": sym, "side": side, "conf": 1.2,
                          "net": effect * gap + rng.normal(0, 0.01), "year": d.year})
            ev.append({"symbol": sym, "d": d, "t": d + pd.Timedelta(minutes=570 + k), "kind": "real",
                       "entry": entry, "prev_ac": prev})
    return pd.DataFrame(fired), pd.DataFrame(ev)


def test_cap_and_gap_sign():
    f, e = _data()
    t = G.trades(f, e)
    assert t.groupby(["d", "side"]).size().max() == 3
    r = t.iloc[0]
    sign = 1 if r["side"] == "long" else -1
    assert np.isclose(r["gap_with"], sign * (r["entry"] / r["prev_ac"] - 1))


def test_finds_continuation_and_nothing_on_noise():
    f, e = _data(effect=1.0)
    res = G.run(f, e, draws=200)
    assert res["primary"]["t"] > 2 and res["primary"]["pass"]
    f, e = _data(effect=0.0, seed=1)
    assert abs(G.run(f, e, draws=200)["primary"]["t"]) < 3
