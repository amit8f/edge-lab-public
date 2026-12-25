"""V9 (synthetic data, no network)."""
import numpy as np
import pandas as pd

from validation import v9_judge as J


def test_worthless_rules_fail_and_planted_ones_pass():
    ix = pd.bdate_range("1993-11-01", "2025-09-30")
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0.0003, 0.006, (len(ix), 2)), index=ix, columns=["stock", "bond"])
    ev, hold = J.fake_rule(r, rng)
    assert len(ev) >= 200 and ev.groupby("year").size().max() == 8 and ev["b"].max() + hold < len(r)
    assert np.isclose((J.plant(r, ev, 0.01) - r).sum().sum(), 0.01 * len(ev))
    luck = [J.exam(r, *J.fake_rule(r, rng), rng)[1] for _ in range(40)]
    assert "PASS" not in luck
    good = [J.exam(J.plant(r, ev, 0.01), ev, hold, rng)[1] for _ in range(2)]
    assert good == ["PASS", "PASS"] and J.shares(good) == {"pass": 1.0, "near_miss": 0.0}
