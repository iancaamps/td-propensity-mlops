"""Resolve the model that is currently live, by alias. Rolling back is just moving the alias."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


@dataclass
class Champion:
    model: Any
    name: str
    alias: str
    version: str
    run_id: str
    threshold: float
    profile: dict[str, Any]


def load_champion(model_name: str, alias: str = "champion") -> Champion:
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
    except MlflowException as e:
        raise SystemExit(
            f"No version of '{model_name}' has alias '{alias}'. "
            "Train a model that passes the gates first (or move the alias manually)."
        ) from e
    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    profile = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/reference_profile.json")
    return Champion(
        model=model,
        name=model_name,
        alias=alias,
        version=str(mv.version),
        run_id=mv.run_id,
        threshold=float(mv.tags["threshold"]),
        profile=profile,
    )
