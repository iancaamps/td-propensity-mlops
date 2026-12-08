"""Reference profiles and Population Stability Index (PSI) drift checks.

A profile is a small JSON document (bin edges and proportions per feature, plus the score
distribution) saved next to the model at train time. Monitoring compares a new scoring batch
against it, so drift checks need no access to the original training data.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_OTHER, _MISSING = "__other__", "__missing__"
_ORDER = {"ok": 0, "warn": 1, "alert": 2}


def _numeric_props(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    nan = np.isnan(values)
    idx = np.searchsorted(edges, values[~nan], side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, float(nan.sum()))  # last bucket = missing
    return counts / max(counts.sum(), 1.0)


def _numeric_profile(s: pd.Series, bins: int) -> dict[str, Any]:
    v = pd.to_numeric(s, errors="coerce").to_numpy(float)
    finite = v[~np.isnan(v)]
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    edges = np.unique(np.quantile(finite, qs)) if finite.size else np.array([])
    return {"type": "numeric", "edges": edges.tolist(), "props": _numeric_props(v, edges).tolist()}


def _cat_props(s: pd.Series, cats: list[str]) -> np.ndarray:
    s = s.astype(object)
    s = s.where(s.notna(), _MISSING)
    vc = s.value_counts()
    counts = vc.reindex(cats).fillna(0).to_numpy(float)
    n_missing = float(vc.get(_MISSING, 0))
    n_other = float(len(s)) - counts.sum() - n_missing  # categories unseen at training time
    counts = np.append(counts, [n_other, n_missing])
    return counts / max(counts.sum(), 1.0)


def _cat_profile(s: pd.Series, max_cats: int = 50) -> dict[str, Any]:
    s = s.astype(object)
    s = s.where(s.notna(), _MISSING)
    cats = [c for c in s.value_counts().index if c != _MISSING][:max_cats]
    return {"type": "categorical", "categories": cats, "props": _cat_props(s, cats).tolist()}


def build_profile(X: pd.DataFrame, reference_scores, cfg: dict[str, Any]) -> dict[str, Any]:
    bins = cfg["monitoring"]["bins"]
    feats = {
        c: _numeric_profile(X[c], bins)
        if pd.api.types.is_numeric_dtype(X[c])
        else _cat_profile(X[c])
        for c in X.columns
    }
    return {
        "feature_names": list(X.columns),
        "features": feats,
        "score": _numeric_profile(pd.Series(np.asarray(reference_scores)), bins),
        "n_reference": len(X),
    }


def psi(expected, actual, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _status(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def _props(spec: dict[str, Any], s: pd.Series) -> np.ndarray:
    if spec["type"] == "numeric":
        v = pd.to_numeric(s, errors="coerce").to_numpy(float)
        return _numeric_props(v, np.asarray(spec["edges"], float))
    return _cat_props(s, spec["categories"])


def compare(
    profile: dict[str, Any], X: pd.DataFrame, scores, warn: float, alert: float
) -> dict[str, Any]:
    """PSI per feature and for the score. Rule of thumb: <0.1 stable, 0.1-0.25 moderate
    shift, >=0.25 major shift."""
    rows: dict[str, dict[str, Any]] = {}
    for name in profile["feature_names"]:
        v = psi(profile["features"][name]["props"], _props(profile["features"][name], X[name]))
        rows[name] = {"psi": round(v, 4), "status": _status(v, warn, alert)}
    rows = dict(sorted(rows.items(), key=lambda kv: -kv[1]["psi"]))

    sv = psi(profile["score"]["props"], _props(profile["score"], pd.Series(np.asarray(scores))))
    score = {"psi": round(sv, 4), "status": _status(sv, warn, alert)}

    worst = max([score["status"]] + [r["status"] for r in rows.values()], key=_ORDER.get)
    return {
        "overall": worst,
        "score": score,
        "features": rows,
        "n_features_alert": sum(r["status"] == "alert" for r in rows.values()),
        "n_features_warn": sum(r["status"] == "warn" for r in rows.values()),
        "n_rows": len(X),
    }
