"""Development-only experiment options; no production feature changes."""
from __future__ import annotations

import pandas as pd


def experiment_specs(settings):
    if 'experiments' in settings:
        return settings['experiments']
    return [{**spec, 'macro_options': [False, True]} for spec in settings['models']]


def training_rows(tr, spec):
    size = spec.get('rolling_rows')
    if size is None:
        return tr
    if not isinstance(size, int) or size < 1:
        raise ValueError('rolling_rows must be a positive integer')
    return tr[-size:]


def prepare_features(X: pd.DataFrame, spec) -> pd.DataFrame:
    if not spec.get('engineer', False):
        return X
    out = X.copy()
    out['age_band'] = (out['age'] // 10).astype(str)
    out['previous_contact_flag'] = (out['previous'] > 0).astype(int)
    out['repeat_campaign_contact'] = (out['campaign'] > 1).astype(int)
    return out
