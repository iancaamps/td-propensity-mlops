import pytest
from conftest import make_raw

from tdmodel.data import build_xy, split_indices


def test_leakage_and_derived_features(cfg):
    X, y = build_xy(make_raw(), cfg)
    assert "duration" not in X.columns and "pdays" not in X.columns
    assert "y" not in X.columns
    assert "was_contacted_before" in X.columns
    assert set(y.unique()) <= {0, 1}


def test_macro_features_excluded_by_default(cfg):
    X, _ = build_xy(make_raw(), cfg)
    assert not set(cfg["features"]["macro"]) & set(X.columns)


def test_scoring_input_without_target_and_missing_feature_error(cfg):
    df = make_raw().drop(columns=["y"])
    X, y = build_xy(df, cfg)
    assert y is None
    with pytest.raises(ValueError, match="missing model features"):
        build_xy(df.drop(columns=["age"]), cfg, feature_names=list(X.columns))


def test_time_split_is_ordered_and_disjoint(cfg):
    _, y = build_xy(make_raw(), cfg)
    tr, va, te = split_indices(y, cfg)
    assert tr.max() < va.min() and va.max() < te.min()
    assert len(tr) + len(va) + len(te) == len(y)


def test_random_split_is_stratified(cfg):
    cfg["split"]["strategy"] = "random"
    _, y = build_xy(make_raw(), cfg)
    tr, va, te = split_indices(y, cfg)
    assert abs(y.iloc[tr].mean() - y.iloc[te].mean()) < 0.03
    assert not set(tr) & set(te) and not set(va) & set(te)
