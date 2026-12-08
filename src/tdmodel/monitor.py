"""Post-deployment monitoring: feature drift, score drift and (when outcomes exist) performance."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.metrics import average_precision_score, roc_auc_score

from tdmodel.data import build_xy
from tdmodel.drift import compare
from tdmodel.io import read_raw, read_table
from tdmodel.registry import resolve


def run_monitor(
    cfg: dict[str, Any],
    input_path: str,
    scores_path: str,
    out_path: str,
    alias: str = "champion",
) -> dict[str, Any]:

    df = read_raw(input_path, cfg["data"].get("sep", ";"))
    scored = read_table(scores_path)
    if scored["model_version"].nunique() != 1 or scored["model_version"].isna().any():
        raise ValueError("Expected exactly one model version")
    if scored["row_id"].duplicated().any() or set(scored["row_id"]) != set(df.index):
        raise ValueError("Score rows do not match input rows")
    champ = resolve(cfg, alias, str(scored["model_version"].iloc[0]))
    X, y = build_xy(df, cfg, feature_names=champ.profile["feature_names"])
    scores = scored.set_index("row_id")["score"].reindex(df.index)
    if not scores.between(0, 1).all():
        raise ValueError("Invalid scores")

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

    from tdmodel.quality import incident, quality_report

    report["quality"] = quality_report(X, champ.profile)
    if report["quality"]["errors"]:
        report["overall"] = "alert"
    report["incident"] = incident(report)
    if "://" not in out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    import fsspec

    with fsspec.open(out_path, "wt") as stream:
        stream.write(json.dumps(report, indent=2))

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
