"""Evaluation, threshold selection and promotion gates."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, proba) -> float:
    """F1-optimal threshold. Call this on VALIDATION data only, never on the test set."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    p, r = prec[:-1], rec[:-1]
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    y = np.asarray(y_true)
    p = np.asarray(proba)
    pred = (p >= threshold).astype(int)
    base = float(y.mean())
    pr_auc = float(average_precision_score(y, p))

    ys = y[np.argsort(-p, kind="stable")]
    total = max(int(ys.sum()), 1)

    def capture(frac: float) -> float:
        return float(ys[: max(int(len(ys) * frac), 1)].sum() / total)

    return {
        "n": float(len(y)),
        "base_rate": base,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": pr_auc,
        "pr_lift": pr_auc / base if base > 0 else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "capture_top10": capture(0.10),
        "capture_top30": capture(0.30),
    }


def check_gates(metrics: dict[str, float], cfg: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
    g = cfg["gates"]
    checks = {
        "roc_auc": metrics["roc_auc"] >= g["min_roc_auc"],
        "pr_lift": metrics["pr_lift"] >= g["min_pr_lift"],
    }
    return all(checks.values()), checks
