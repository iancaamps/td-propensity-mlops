"""Development-only experiments: no model registration or alias mutations."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import mlflow
import numpy as np

from tdmodel.data import build_xy, file_sha256
from tdmodel.experiments import experiment_specs, prepare_features, training_rows
from tdmodel.io import read_raw
from tdmodel.metrics import evaluate
from tdmodel.modeling import build_pipeline, fit_model
from tdmodel.tracking import init_tracking
from tdmodel.train import _git_sha
from tdmodel.validation import expanding_windows


def run_benchmark(cfg, output):
    if cfg['split']['strategy'] != 'time':
        raise ValueError('Benchmark requires time-ordered development rows')
    raw = read_raw(cfg['data']['path'], cfg['data'].get('sep', ';'))
    n = int(len(raw) * cfg['split']['train_frac'])
    raw = raw.iloc[:n]
    settings = cfg['benchmark']
    windows = list(expanding_windows(n, settings['folds'], settings['initial_fraction']))
    init_tracking(cfg)
    results = []
    for spec in experiment_specs(settings):
        for exclude in spec['macro_options']:
            local = copy.deepcopy(cfg)
            local['features']['exclude_macro'] = exclude
            local['features']['drop'] = sorted(set(local['features']['drop']) | set(spec.get('drop', [])))
            X, y = build_xy(raw, local)
            X = prepare_features(X, spec)
            if y is None:
                raise ValueError('Benchmark requires labels')
            records = []
            with mlflow.start_run(run_name=f"{spec.get('id', spec['algorithm'])}-exclude-macro-{exclude}") as run:
                mlflow.log_params({'algorithm': spec['algorithm'], 'exclude_macro': exclude,
                                   **spec['params'], 'experiment_id': spec.get('id', 'phase1'),
                                   'weighting': spec.get('weighting', 'balanced'),
                                   'rolling_rows': spec.get('rolling_rows', 0),
                                   'drop_extra': json.dumps(spec.get('drop', [])),
                                   'engineer': spec.get('engineer', False)})
                mlflow.set_tags({'git_sha': _git_sha(), 'purpose': 'benchmark_only',
                                 'data_sha256': file_sha256(cfg['data']['path']) or 'remote'})
                for i, (tr, va) in enumerate(windows):
                    tr = training_rows(tr, spec)
                    if y.iloc[tr].nunique() != 2 or y.iloc[va].nunique() != 2:
                        raise ValueError(f'Fold {i + 1} lacks both classes')
                    pipe = build_pipeline(X, spec['params'], spec['algorithm'])
                    fit_model(pipe, X.iloc[tr], y.iloc[tr], spec.get('weighting', 'balanced'))
                    p = pipe.predict_proba(X.iloc[va])[:, 1]
                    metrics = evaluate(y.iloc[va], p, 0.5)
                    records.append({'fold': i + 1, 'train_n': len(tr),
                                    'train_start': int(tr[0]), 'validation_start': int(va[0]), **metrics})
                    mlflow.log_metrics(metrics, step=i + 1)
                keys = ('roc_auc', 'pr_auc', 'pr_lift', 'capture_top10', 'capture_top30')
                aggregate = {f'{k}_{stat}': float(fn([r[k] for r in records]))
                             for k in keys for stat, fn in [('mean', np.mean), ('sd', np.std)]}
                mlflow.log_metrics(aggregate)
                mlflow.log_dict(local, 'config.json')
                mlflow.log_dict(spec, 'experiment_spec.json')
                mlflow.log_dict({'folds': records}, 'folds.json')
                results.append({'experiment_id': spec.get('id', 'phase1'), 'spec': spec, 'algorithm': spec['algorithm'], 'params': spec['params'],
                                'exclude_macro': exclude, 'run_id': run.info.run_id,
                                **aggregate, 'folds': records})
    results.sort(key=lambda r: r['roc_auc_mean'], reverse=True)
    report = {'development_rows': n, 'ranking': 'mean ROC-AUC', 'results': results}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for r in results:
        print(f"{r['experiment_id']:8} {r['algorithm']:20} exclude_macro={r['exclude_macro']!s:5} "
              f"AUC={r['roc_auc_mean']:.4f} PR lift={r['pr_lift_mean']:.4f}")
    return report
