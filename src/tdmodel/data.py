"""Data loading, feature construction and splitting."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# `duration` is only known after the call ends, so it can never be a scoring-time feature.
LEAKY = {"duration"}


def file_sha256(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_xy(
    df: pd.DataFrame, cfg: dict[str, Any], feature_names: list[str] | None = None
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Build the feature frame (and target, if present).

    At scoring time pass `feature_names` from the registered model's reference profile so the
    columns are guaranteed to match what the model was trained on.
    """
    f, d = cfg["features"], cfg["data"]
    if "pdays" not in df.columns:
        raise ValueError("Input is missing required column 'pdays'")

    out = df.copy()
    out["was_contacted_before"] = (out["pdays"] != 999).astype(int)

    drop = set(f.get("drop", []))
    if f.get("exclude_macro", False):
        drop |= set(f.get("macro", []))
    target = d["target"]
    y = (out[target] == d["positive"]).astype(int) if target in out.columns else None
    drop.add(target)

    X = out.drop(columns=[c for c in drop if c in out.columns])
    if feature_names is not None:
        missing = [c for c in feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Scoring input is missing model features: {missing}")
        X = X[feature_names]

    leaked = LEAKY & set(X.columns)
    if leaked:
        raise ValueError(f"Leaky feature(s) in model inputs: {sorted(leaked)}")
    return X, y


def split_indices(y: pd.Series, cfg: dict[str, Any]):
    """Return (train, val, test) positional indices.

    strategy=time   : rows are in campaign order, so earlier rows train and later rows test.
    strategy=random : stratified random split (reproduces the original notebook, optimistic).
    """
    s = cfg["split"]
    n = len(y)
    tr_f, va_f = s["train_frac"], s["val_frac"]
    idx = np.arange(n)
    if s["strategy"] == "time":
        a, b = int(n * tr_f), int(n * (tr_f + va_f))
        return idx[:a], idx[a:b], idx[b:]
    if s["strategy"] == "random":
        rest, te = train_test_split(
            idx, test_size=1 - tr_f - va_f, stratify=y, random_state=s["seed"]
        )
        tr, va = train_test_split(
            rest, train_size=tr_f / (tr_f + va_f), stratify=y.iloc[rest], random_state=s["seed"]
        )
        return np.sort(tr), np.sort(va), np.sort(te)
    raise ValueError(f"Unknown split strategy: {s['strategy']}")
