"""Model pipeline. Preprocessing lives inside the pipeline so the registered artifact is
self-contained: what you register is exactly what you score with."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight


def build_pipeline(X: pd.DataFrame, params: dict[str, Any]) -> Pipeline:
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    prep = ColumnTransformer(
        [
            ("num", "passthrough", num),  # trees do not need scaling
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )
    return Pipeline([("prep", prep), ("clf", GradientBoostingClassifier(**params))])


def fit_model(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    # GradientBoosting has no class_weight argument, so balance via sample weights.
    weights = compute_sample_weight("balanced", y)
    pipe.fit(X, y, clf__sample_weight=weights)
    return pipe
