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


def load_champion(model_name: str, alias: str = "champion", version: str | None = None) -> Champion:
    client = MlflowClient()
    try:
        mv = (client.get_model_version(model_name, version) if version else
              client.get_model_version_by_alias(model_name, alias))
    except MlflowException as e:
        raise SystemExit(
            f"No version of '{model_name}' has alias '{alias}'. "
            "Train a model that passes the gates first (or move the alias manually)."
        ) from e
    model = mlflow.sklearn.load_model(f"models:/{model_name}/{mv.version}")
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


def resolve(cfg, alias="champion", version=None):
    if cfg.get("registry", {}).get("backend") == "vertex":
        from tdmodel.vertex import load

        return load(cfg, alias, version)
    from tdmodel.tracking import init_tracking

    init_tracking(cfg, create_experiment=False)
    return load_champion(cfg["model_name"], alias, version)


def rollback(cfg):
    if cfg.get("registry", {}).get("backend") == "vertex":
        from tdmodel.vertex import rollback as vertex_rollback

        return vertex_rollback(cfg)
    previous = resolve(cfg, "previous")
    client = MlflowClient()
    client.set_registered_model_alias(previous.name, "champion", previous.version)
    return previous.version
