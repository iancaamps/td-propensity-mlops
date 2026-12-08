"""MLflow tracking / registry setup. The tracking URI comes from MLFLOW_TRACKING_URI when set
(Kubernetes, Composer, Vertex) and otherwise from the config (local sqlite)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow


def init_tracking(cfg: dict[str, Any], create_experiment: bool = True) -> str:
    t = cfg["tracking"]
    uri = os.getenv("MLFLOW_TRACKING_URI") or t["uri"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if create_experiment:
        name = cfg["experiment"]
        if mlflow.get_experiment_by_name(name) is None:
            root = t.get("artifact_root")
            if root and "://" not in root:
                root = Path(root).resolve().as_uri()
            mlflow.create_experiment(name, artifact_location=root)
        mlflow.set_experiment(name)
    return uri
