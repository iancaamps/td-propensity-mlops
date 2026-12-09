"""Controlled development-only split and feature comparison."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tdmodel.data import build_xy, file_sha256
from tdmodel.io import read_raw
from tdmodel.metrics import evaluate
from tdmodel.modeling import build_pipeline, fit_model


def diagnostic_split(y, strategy, seed=42):
    idx = np.arange(len(y))
    if strategy == 'random':
        tr, va = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        return np.sort(tr), np.sort(va)
    if strategy == 'time':
        cut = len(y) - int(np.ceil(len(y) * 0.2))
        return idx[:cut], idx[cut:]
    raise ValueError(f'Unknown strategy: {strategy}')


def run_methodology(cfg, output):
    import mlflow

    from tdmodel.tracking import init_tracking
    from tdmodel.train import _git_sha

    raw = read_raw(cfg['data']['path'], cfg['data'].get('sep', ';'))
    raw = raw.iloc[:int(len(raw) * cfg['split']['train_frac'])]
    init_tracking(cfg)
    results = []
    for eid, strategy, exclude in [('D01', 'random', False), ('D02', 'random', True),
                                   ('D03', 'time', False), ('D04', 'time', True)]:
        local = copy.deepcopy(cfg)
        local['features']['exclude_macro'] = exclude
        X, y = build_xy(raw, local)
        if y is None:
            raise ValueError('Labels required')
        tr, va = diagnostic_split(y, strategy, cfg['split']['seed'])
        if y.iloc[tr].nunique() != 2 or y.iloc[va].nunique() != 2:
            raise ValueError('Both classes required in each partition')
        pipe = build_pipeline(X, cfg['model']['params'])
        # Match notebook preprocessing while retaining the existing pipeline API.
        prep = pipe.named_steps['prep']
        prep.transformers = [(name, StandardScaler() if name == 'num' else transformer, cols)
                             for name, transformer, cols in prep.transformers]
        fit_model(pipe, X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        metrics = evaluate(y.iloc[va], p, 0.5)
        with mlflow.start_run(run_name=eid) as run:
            mlflow.log_params({'strategy': strategy, 'exclude_macro': exclude,
                               **cfg['model']['params']})
            mlflow.set_tags({'purpose': 'methodology_only', 'git_sha': _git_sha(),
                             'data_sha256': file_sha256(cfg['data']['path']) or 'remote'})
            mlflow.log_metrics(metrics)
            mlflow.log_dict({'train': tr.tolist(), 'validation': va.tolist()}, 'indices.json')
            mlflow.log_dict(local, 'config.json')
            result = {'id': eid, 'strategy': strategy, 'exclude_macro': exclude,
                      'train_n': len(tr), 'train_base_rate': float(y.iloc[tr].mean()),
                      'features': X.columns.tolist(), 'run_id': run.info.run_id, **metrics}
            results.append(result)
        print(f"{eid} AUC={metrics['roc_auc']:.4f} PR lift={metrics['pr_lift']:.4f}")
    report = {'development_rows': len(raw), 'results': results}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
