import pandas as pd
import pytest

from tdmodel.modeling import build_pipeline, fit_model


@pytest.mark.parametrize('algorithm,params', [
    ('logistic_regression', {}), ('random_forest', {'n_estimators': 3}),
    ('gradient_boosting', {'n_estimators': 3}), ('xgboost', {'n_estimators': 3, 'n_jobs': 1}),
])
def test_algorithms(algorithm, params):
    X = pd.DataFrame({'age': range(20), 'job': ['a', 'b'] * 10})
    y = pd.Series([0, 1] * 10)
    pipe = fit_model(build_pipeline(X, params, algorithm), X, y)
    assert pipe.predict_proba(X).shape == (20, 2)
