"""Model pipeline. Preprocessing lives inside the pipeline so the registered artifact is
self-contained: what you register is exactly what you score with."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


def build_pipeline(
    X: pd.DataFrame, params: dict[str, Any], algorithm: str = "gradient_boosting"
) -> Pipeline:
    factories = {
        "gradient_boosting": GradientBoostingClassifier,
        "random_forest": RandomForestClassifier,
        "logistic_regression": LogisticRegression,
    }
    if algorithm == "xgboost":
        from xgboost import XGBClassifier

        clf = XGBClassifier(**params)
    elif algorithm in factories:
        clf = factories[algorithm](**params)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    numeric = StandardScaler() if algorithm == "logistic_regression" else "passthrough"
    prep = ColumnTransformer(
        [
            ("num", numeric, num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def fit_model(
    pipe: Pipeline, X: pd.DataFrame, y: pd.Series, weighting: str = "balanced"
) -> Pipeline:
    if weighting == "unweighted":
        pipe.fit(X, y)
        return pipe
    weights = compute_sample_weight("balanced", y)
    if weighting == "recency":
        # Half-life of half the training window; preserve average weight of one.
        weights *= np.exp2(np.linspace(-2, 0, len(y)))
        weights /= weights.mean()
    elif weighting != "balanced":
        raise ValueError(f"Unknown weighting: {weighting}")
    pipe.fit(X, y, clf__sample_weight=weights)
    return pipe
