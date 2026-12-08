import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from tdmodel.monitor import run_monitor
from tdmodel.score import run_scoring
from tdmodel.tracking import init_tracking
from tdmodel.train import run_training


def test_train_promote_score_monitor(cfg, raw_csv, tmp_path):
    summary = run_training(cfg)
    assert summary["gates_passed"] and summary["promoted_to_champion"]

    init_tracking(cfg, create_experiment=False)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(cfg["model_name"], "champion")
    assert str(mv.version) == summary["version"]
    assert mv.tags["gate_status"] == "passed" and "threshold" in mv.tags

    out = tmp_path / "scores.csv"
    scored = run_scoring(cfg, str(raw_csv), str(out))
    n = len(pd.read_csv(raw_csv, sep=";"))
    assert len(scored) == n and scored["score"].between(0, 1).all()
    assert set(scored["decile"].unique()) == set(range(1, 11))
    assert {"row_id", "contact_flag", "model_version", "scored_at"} <= set(scored.columns)

    rep = run_monitor(cfg, str(raw_csv), str(out), str(tmp_path / "drift.json"))
    assert rep["overall"] in {"ok", "warn", "alert"}
    assert "performance" in rep and (tmp_path / "drift.json").exists()


def test_failed_gate_registers_but_does_not_promote(cfg):
    first = run_training(cfg)  # becomes champion

    cfg["gates"] = {"min_roc_auc": 0.99, "min_pr_lift": 50.0}
    second = run_training(cfg)
    assert not second["gates_passed"]

    init_tracking(cfg, create_experiment=False)
    client = MlflowClient()
    assert str(client.get_model_version_by_alias(cfg["model_name"], "champion").version) == first["version"]
    assert str(client.get_model_version_by_alias(cfg["model_name"], "candidate").version) == second["version"]


def test_scoring_without_champion_fails_cleanly(cfg, raw_csv, tmp_path):
    init_tracking(cfg)
    with pytest.raises((SystemExit, MlflowException)):
        run_scoring(cfg, str(raw_csv), str(tmp_path / "s.csv"))
