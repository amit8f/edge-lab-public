"""REBAL2 and AUCTION1 on synthetic prices (no network)."""
import numpy as np
import pandas as pd

from tracks.main import flows as F
from tracks.main import rebal1_study as R1
from tracks.main.longterm import screen_auction1 as A
from tracks.main.longterm import screen_rebal2 as M

COLS = ["us", "bond", "europe", "japan", "pacific"]


def frame(seed=0, start="1993-10-04", end="2015-12-31"):
    days = pd.bdate_range(start, end)
    return pd.DataFrame(np.random.default_rng(seed).normal(0.0002, 0.008, (len(days), 5)), index=days, columns=COLS)


def test_same_numbers_as_rebal1_for_one_asset():
    r = frame().rename(columns={"us": "stock"})[["stock", "bond"]]
    ev = R1.events(r)
    old, _ = R1.measure(r, ev)
    new, _ = F.measure(r, ev.assign(assets=[(a,) for a in ev["asset"]]), R1.COST)
    assert np.allclose(old["net"], new["net"]) and np.allclose(old["excess"], new["excess"])


def test_regions_are_chosen_before_the_buy_and_held_to_the_last_session():
    r = frame()
    ev, months = M.events(r)
    assert 0 < len(ev) < months
    r2 = r.copy()
    for e in ev.itertuples():                                    # nothing after the signal may change the choice
        r2.loc[(r2.index > e.signal) & (r2.index <= e.sell), "japan"] = 0.03
    ev2, _ = M.events(r2)
    assert list(ev["assets"]) == list(ev2["assets"][ev2["month"].isin(ev["month"])])
    e = ev.iloc[5]
    m = r[(r.index.to_period("M") == pd.Period(e["month"])) & (r.index <= e["signal"])]
    s = np.log1p(m).sum()
    assert set(e["assets"]) == {c for c in M.REGIONS if s[c] < s["bond"]} and e["us_in"] == (s["us"] < s["bond"])
    assert e["signal"] < e["buy"] and r.index[e["b"] + 5] == e["sell"] == r.index[r.index.to_period("M") == pd.Period(e["month"])][-1]


def test_an_event_earns_the_average_of_its_regions():
    r = frame()
    ev, _ = M.events(r)
    df, _ = F.measure(r, ev, 0.001)
    e = df.iloc[7]
    want = np.mean([(1 + r[a].iloc[e["b"] + 1:e["b"] + 6]).prod() - 1 for a in e["assets"]]) - 0.001
    assert abs(e["net"] - want) < 1e-12


def test_planted_effect_is_found_and_noise_is_not():
    for bump, found in ((0.004, True), (0.0, False)):
        r = frame(3)
        for e in M.events(r)[0].itertuples():
            for a in e.assets:
                r.iloc[e.b + 1:e.b + 6, r.columns.get_loc(a)] += bump
        df, p = F.measure(r, M.events(r)[0], 0.001, np.random.default_rng(1))
        s = {**F.summarize(df), "placebo_p": p, "ci95": F.year_ci(df, np.random.default_rng(1))}
        assert (F.verdict(s, 0.001, 150) == "PASS") == found
        if found:
            assert F.verdict(s, -0.001, 150) != "PASS" and F.verdict(s, 0.001, 10_000) != "PASS"


def test_auction_rows_kept_and_grouped():
    row = lambda d, m, t="Note", tips="No", frn="No": {"auction_date": d, "maturity_date": m, "security_type": t, "inflation_index_security": tips, "floating_rate": frn}
    a = A.keep_long([row("2024-01-10", "2033-11-15"), row("2024-01-11", "2053-11-15", "Bond"), row("2024-01-11", "2034-01-15", tips="Yes"),
                     row("2024-01-09", "2027-01-15"), row("2024-01-17", "2044-02-15", "Bond"), row("2024-02-07", "2034-02-15"), row("2024-01-16", "2024-02-15", "Bill")])
    assert list(a["term"]) == ["10y", "30y", "10y"]
    days = pd.bdate_range("2024-01-02", "2024-02-13")
    ev = A.events(a, days)
    assert len(ev) == 1                                          # February's window runs past the data
    assert ev["buy"].iloc[0] == pd.Timestamp("2024-01-11") and ev["terms"].iloc[0] == "10y+30y" and ev["sell"].iloc[0] == pd.Timestamp("2024-01-18")
