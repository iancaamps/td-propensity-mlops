"""Batch scoring with the registered champion model."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from tdmodel.data import build_xy
from tdmodel.io import read_raw, write_table
from tdmodel.registry import load_champion
from tdmodel.tracking import init_tracking


def run_scoring(
    cfg: dict[str, Any], input_path: str, output_path: str, alias: str = "champion"
) -> pd.DataFrame:
    init_tracking(cfg, create_experiment=False)
    champ = load_champion(cfg["model_name"], alias)

    df = read_raw(input_path, cfg["data"].get("sep", ";"))
    X, _ = build_xy(df, cfg, feature_names=champ.profile["feature_names"])
    proba = champ.model.predict_proba(X)[:, 1]

    out = pd.DataFrame({"row_id": df.index, "score": proba})
    out["rank"] = out["score"].rank(method="first", ascending=False).astype(int)
    n_bins = min(10, len(out))
    out["decile"] = pd.qcut(out["rank"], n_bins, labels=False) + 1  # 1 = most likely to subscribe
    out["contact_flag"] = (out["score"] >= champ.threshold).astype(int)
    out["model_name"] = champ.name
    out["model_version"] = champ.version
    out["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    write_table(out, output_path)
    print(
        f"Scored {len(out):,} rows with {champ.name} v{champ.version} "
        f"({champ.alias}); flagged {int(out['contact_flag'].sum()):,} "
        f"at threshold {champ.threshold:.3f} -> {output_path}"
    )
    return out
