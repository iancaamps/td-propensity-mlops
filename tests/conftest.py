from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

JOBS = ["admin.", "blue-collar", "student", "retired", "services", "technician"]


def make_raw(n: int = 900, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame with the same schema as the UCI bank-additional file."""
    rng = np.random.default_rng(seed)
    contacted = rng.random(n) < 0.15
    age = rng.integers(18, 85, n)
    euribor = np.round(np.linspace(4.8, 0.7, n) + rng.normal(0, 0.05, n), 3)
    logit = -2.0 + 1.8 * contacted + 0.02 * (age - 40) + 0.3 * rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {
            "age": age,
            "job": rng.choice(JOBS, n),
            "marital": rng.choice(["married", "single", "divorced"], n),
            "education": rng.choice(["university.degree", "high.school", "basic.9y"], n),
            "default": rng.choice(["no", "unknown"], n),
            "housing": rng.choice(["yes", "no"], n),
            "loan": rng.choice(["yes", "no"], n),
            "contact": rng.choice(["cellular", "telephone"], n),
            "month": rng.choice(["may", "jun", "sep", "oct"], n),
            "day_of_week": rng.choice(["mon", "tue", "wed", "thu", "fri"], n),
            "duration": rng.integers(5, 900, n),
            "campaign": rng.integers(1, 10, n),
            "pdays": np.where(contacted, rng.integers(1, 30, n), 999),
            "previous": np.where(contacted, rng.integers(1, 4, n), 0),
            "poutcome": np.where(contacted, "success", "nonexistent"),
            "emp.var.rate": np.round(np.linspace(1.1, -3.0, n), 1),
            "cons.price.idx": np.round(np.linspace(94.0, 92.2, n), 3),
            "cons.conf.idx": np.round(np.linspace(-36.4, -42.0, n), 1),
            "euribor3m": euribor,
            "nr.employed": np.round(np.linspace(5190, 5000, n), 1),
            "y": np.where(y, "yes", "no"),
        }
    )


@pytest.fixture()
def raw_csv(tmp_path):
    p = tmp_path / "raw.csv"
    make_raw().to_csv(p, sep=";", index=False)
    return p


@pytest.fixture()
def cfg(tmp_path, raw_csv, monkeypatch):
    c = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    c["data"]["path"] = str(raw_csv)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    c["tracking"] = {"uri": uri, "artifact_root": str(tmp_path / "artifacts")}
    # mlflow.set_tracking_uri() writes MLFLOW_TRACKING_URI into os.environ, which would leak
    # into the next test. Pin it per test so every test gets its own registry.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    c["model"]["params"].update(n_estimators=15, max_depth=2)
    c["gates"] = {"min_roc_auc": 0.5, "min_pr_lift": 1.0}
    return c
