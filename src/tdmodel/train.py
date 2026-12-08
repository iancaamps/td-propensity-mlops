"""Train -> evaluate -> gate -> register -> (maybe) promote.

Every run registers a new model version and tags it with its gate result. Only versions that
pass the gates get the `champion` alias; a failing run leaves the current champion untouched.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from tdmodel.data import build_xy, file_sha256, split_indices
from tdmodel.drift import build_profile
from tdmodel.io import read_raw
from tdmodel.metrics import best_f1_threshold, check_gates, evaluate
from tdmodel.modeling import build_pipeline, fit_model
from tdmodel.tracking import init_tracking

TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def _git_sha() -> str:
    sha = os.getenv("CI_COMMIT_SHA") or os.getenv("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_training(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("registry", {}).get("backend") != "vertex":
        init_tracking(cfg)
    model_name = cfg["model_name"]

    df = read_raw(cfg["data"]["path"], cfg["data"].get("sep", ";"))
    X, y = build_xy(df, cfg)
    tr, va, te = split_indices(y, cfg)

    pipe = build_pipeline(X, cfg["model"]["params"])
    fit_model(pipe, X.iloc[tr], y.iloc[tr])

    p_va = pipe.predict_proba(X.iloc[va])[:, 1]
    threshold = best_f1_threshold(y.iloc[va], p_va)  # tuned on validation, not test
    p_te = pipe.predict_proba(X.iloc[te])[:, 1]
    m_val = evaluate(y.iloc[va], p_va, threshold)
    m_test = evaluate(y.iloc[te], p_te, threshold)
    passed, checks = check_gates(m_val, cfg)
    # Test is reported only; promotion decisions use the validation window.
    if cfg.get("registry", {}).get("backend") == "vertex":
        from tdmodel.vertex import register

        return register(cfg, pipe, X, y, va, threshold, m_val, m_test, checks, _git_sha())
    client = MlflowClient()
    from mlflow.exceptions import MlflowException

    try:
        previous = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        previous = None
    if previous:
        old = mlflow.sklearn.load_model(f"models:/{model_name}/{previous.version}")
        old_p = old.predict_proba(X.iloc[va])[:, 1]
        old_metrics = evaluate(y.iloc[va], old_p, float(previous.tags["threshold"]))
        checks["champion_comparison"] = m_val["roc_auc"] >= (
            old_metrics["roc_auc"] + cfg["gates"].get("min_auc_gain", 0.0)
        )
        passed = all(checks.values())

    # Reference for drift = the held-out validation window, for features AND scores. Training rows
    # would give in-sample (over-confident) scores, so a clean batch would falsely alert.
    profile = build_profile(X.iloc[va], p_va, cfg)

    with mlflow.start_run(run_name=f"{model_name}-{cfg['split']['strategy']}") as run:
        mlflow.log_params({f"model.{k}": v for k, v in cfg["model"]["params"].items()})
        mlflow.log_params(
            {
                "split.strategy": cfg["split"]["strategy"],
                "features.exclude_macro": cfg["features"].get("exclude_macro", False),
                "features.n": X.shape[1],
                "threshold": round(threshold, 6),
            }
        )
        mlflow.set_tags(
            {
                "git_sha": _git_sha(),
                "data_sha256": file_sha256(cfg["data"]["path"]) or "remote",
                "gate_status": "passed" if passed else "failed",
            }
        )
        mlflow.log_metrics({f"val_{k}": v for k, v in m_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        mlflow.log_dict(profile, "reference_profile.json")
        mlflow.log_dict(cfg, "config.json")
        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=infer_signature(X.iloc[te].head(50), p_te[:50]),
            input_example=X.iloc[te].head(3),
            registered_model_name=model_name,
            # MLflow >= 3 saves sklearn models with skops, which refuses unknown types on load.
            # Tree is the node storage of our own GradientBoosting model: trusted because this
            # pipeline just trained it. Never widen this list for artifacts you did not create.
            skops_trusted_types=TRUSTED_TYPES,
        )
        run_id = run.info.run_id

    client = MlflowClient()
    version = getattr(info, "registered_model_version", None)
    if version is None:
        mvs = client.search_model_versions(f"name='{model_name}'")
        version = max(int(m.version) for m in mvs if m.run_id == run_id)
    version = str(version)

    client.set_model_version_tag(model_name, version, "threshold", f"{threshold:.6f}")
    client.set_model_version_tag(model_name, version, "gate_status", "passed" if passed else "failed")
    client.set_registered_model_alias(model_name, "candidate", version)
    if passed:
        if previous:
            client.set_registered_model_alias(model_name, "previous", str(previous.version))
        client.set_registered_model_alias(model_name, "champion", version)

    summary = {
        "model_name": model_name,
        "version": version,
        "run_id": run_id,
        "split": cfg["split"]["strategy"],
        "threshold": round(threshold, 4),
        "gates_passed": passed,
        "gate_checks": checks,
        "promoted_to_champion": passed,
        "test": {k: round(v, 4) for k, v in m_test.items()},
        "val": {k: round(v, 4) for k, v in m_val.items()},
    }
    print(json.dumps(summary, indent=2))
    return summary
