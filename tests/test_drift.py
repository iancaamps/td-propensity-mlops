import numpy as np
import pandas as pd

from tdmodel.drift import build_profile, compare, psi

CFG = {"monitoring": {"bins": 10}}


def _frame(rng, shift=0.0, cat_p=0.5):
    n = 5000
    return pd.DataFrame(
        {
            "x": rng.normal(shift, 1, n),
            "c": np.where(rng.random(n) < cat_p, "a", "b"),
        }
    )


def test_psi_zero_for_identical_distributions():
    p = [0.2, 0.3, 0.5]
    assert psi(p, p) == 0.0


def test_stable_batch_is_ok_and_shifted_batch_alerts():
    rng = np.random.default_rng(1)
    ref = _frame(rng)
    profile = build_profile(ref, rng.random(len(ref)), CFG)

    same = _frame(rng)
    ok = compare(profile, same, rng.random(len(same)), 0.1, 0.25)
    assert ok["overall"] == "ok"

    moved = _frame(rng, shift=2.0, cat_p=0.9)
    bad = compare(profile, moved, rng.random(len(moved)) ** 3, 0.1, 0.25)
    assert bad["overall"] == "alert"
    assert bad["features"]["x"]["status"] == "alert"
    assert bad["score"]["status"] == "alert"


def test_unseen_category_and_missing_values_are_counted():
    rng = np.random.default_rng(2)
    ref = _frame(rng)
    profile = build_profile(ref, rng.random(len(ref)), CFG)
    new = ref.copy()
    new["c"] = "never_seen"
    new.loc[:1000, "x"] = np.nan
    rep = compare(profile, new, rng.random(len(new)), 0.1, 0.25)
    assert rep["features"]["c"]["status"] == "alert"
    assert rep["features"]["x"]["psi"] > 0.25
