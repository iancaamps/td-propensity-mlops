"""Batch quality checks and actionable incident classification."""
import numpy as np


def quality_report(X, profile):
    errors = []
    missing = X.isna().mean().to_dict()
    if X.empty:
        errors.append("empty batch")
    for name, spec in profile["features"].items():
        if name not in X:
            errors.append(f"missing feature: {name}")
        elif spec["type"] == "numeric":
            import pandas as pd

            numeric = pd.to_numeric(X[name], errors="coerce")
            if (numeric.isna() & X[name].notna()).any() or np.isinf(numeric).any():
                errors.append(f"invalid numeric feature: {name}")
        if missing.get(name, 0) > 0.10:
            errors.append(f"missing rate above 10%: {name}")
    return {"errors": errors, "missing_rates": missing, "duplicate_rows": int(X.duplicated().sum())}


def validate(X, profile):
    report = quality_report(X, profile)
    if report["errors"]:
        raise ValueError("Quarantine batch: " + "; ".join(report["errors"]))


def incident(report):
    if report.get("quality", {}).get("errors"):
        return {"action": "quarantine", "owner": "data engineering"}
    if report["overall"] == "alert":
        return {"action": "hold publication and investigate; retrain only if justified",
                "owner": "ml operations"}
    if report["overall"] == "warn":
        return {"action": "review trend", "owner": "ml operations"}
    return {"action": "release eligible", "owner": "ml operations"}
