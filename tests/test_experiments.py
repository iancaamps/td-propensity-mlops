import numpy as np
import pandas as pd
import pytest

from tdmodel.experiments import experiment_specs, prepare_features, training_rows
from tdmodel.modeling import build_pipeline, fit_model


def test_rolling_rows():
    assert training_rows(np.arange(20), {'rolling_rows': 5}).tolist() == list(range(15, 20))
    with pytest.raises(ValueError):
        training_rows(np.arange(20), {'rolling_rows': 0})


def test_legacy_specs():
    assert experiment_specs({'models': [{'algorithm': 'xgboost'}]})[0]['macro_options'] == [
        False, True
    ]


def test_features():
    X = pd.DataFrame({'age': [35], 'previous': [1], 'campaign': [2]})
    out = prepare_features(X, {'engineer': True})
    assert out['age_band'].iloc[0] == '3'
    assert out['repeat_campaign_contact'].iloc[0] == 1
    assert len(X.columns) == 3


@pytest.mark.parametrize('weighting', ['balanced', 'unweighted', 'recency'])
def test_weighting(weighting):
    X = pd.DataFrame({'age': range(20)})
    y = pd.Series([0, 1] * 10)
    pipe = build_pipeline(X, {}, 'logistic_regression')
    assert fit_model(pipe, X, y, weighting).predict_proba(X).shape == (20, 2)
