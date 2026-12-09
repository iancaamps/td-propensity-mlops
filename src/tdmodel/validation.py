"""Expanding windows restricted to the development partition."""
from __future__ import annotations

import numpy as np


def expanding_windows(n: int, folds: int, initial_fraction: float):
    if folds < 1 or not 0 < initial_fraction < 1:
        raise ValueError("Invalid walk-forward settings")
    initial = int(n * initial_fraction)
    if initial < 1 or n - initial < folds:
        raise ValueError("Insufficient development rows")
    for validation in np.array_split(np.arange(initial, n), folds):
        yield np.arange(validation[0]), validation
