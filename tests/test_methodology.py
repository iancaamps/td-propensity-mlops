import numpy as np
import pandas as pd
import pytest

from tdmodel.methodology import diagnostic_split


@pytest.mark.parametrize('strategy', ['random', 'time'])
def test_split(strategy):
    y = pd.Series([0, 0, 0, 1, 1] * 21)
    tr, va = diagnostic_split(y, strategy)
    assert len(tr) == 84 and len(va) == 21
    assert not np.intersect1d(tr, va).size
    assert np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(y)))
    if strategy == 'time':
        assert tr.max() < va.min()
    else:
        assert abs(y.iloc[va].mean() - y.mean()) < 0.05
