"""Post-deployment monitoring: feature drift, score drift and (when outcomes exist) performance."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.metrics import average_precision_score, roc_auc_score

from tdmodel.data import build_xy
from tdmodel.drift import compare
from tdmodel.io import read_raw, read_table
from tdmodel.registry import load_champion
from tdmodel.tracking import init_tracking


def run_monitor(
    cfg: dict[str, Any],
    input_path: str,
    scores_path: str,
    out_path: str,
    alias: str = "champion",
) -> dict[str, Any]:
    init_tracking(cfg, create_experiment=False)
    champ = load_champion(cfg["model_name"], alias)

    df = read_raw(input_path, cfg["data"].get("sep", ";"))
    X, y = build_xy(df, cfg, feature_names=champ.profile["feature_names"])
    scores = read_table(scores_path).set_index("row_id")["score"].reindex(df.index)

    mon = cfg["monitoring"]
    report = compare(champ.profile, X, scores.to_numpy(), mon["psi_warn"], mon["psi_alert"])
    report.update(model_name=champ.name, model_version=champ.version, alias=alias)

    # Performance needs outcomes, which usually arrive late (after the campaign closes).
    if y is not None and y.nunique() == 2:
        base = float(y.mean())
        pr = float(average_precision_score(y, scores))
        report["performance"] = {
            "roc_auc": round(float(roc_auc_score(y, scores)), 4),
            "pr_auc": round(pr, 4),
            "base_rate": round(base, 4),
            "pr_lift": round(pr / base, 3) if base > 0 else None,
        }

    if "://" not in out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")

    top = list(report["features"].items())[:5]
    print(
        f"[{report['overall'].upper()}] {champ.name} v{champ.version}: "
        f"score PSI={report['score']['psi']} ({report['score']['status']}), "
        f"{report['n_features_alert']} features alert / {report['n_features_warn']} warn"
    )
    for name, r in top:
        print(f"  {name:<24} PSI={r['psi']:<8} {r['status']}")
    if "performance" in report:
        print(f"  performance: {report['performance']}")
    return report
