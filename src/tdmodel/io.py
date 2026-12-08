"""Tiny table I/O. Local paths work out of the box; gs:// paths work once the `gcp` extra
(gcsfs) is installed, which is how the same code runs on GCS in Composer / GKE / Vertex."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_raw(path: str, sep: str = ";") -> pd.DataFrame:
    return pd.read_csv(path, sep=sep)


def read_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def write_table(df: pd.DataFrame, path: str) -> None:
    if "://" not in str(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
