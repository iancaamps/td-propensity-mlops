import numpy as np
import pytest

from tdmodel.validation import expanding_windows


def test_expanding_windows():
    windows = list(expanding_windows(100, 4, 0.5))
    assert len(windows) == 4
    for tr, va in windows:
        assert tr[-1] < va[0]
        assert tr[0] == 0
    assert np.array_equal(np.concatenate([va for _, va in windows]), np.arange(50, 100))


def test_invalid_windows():
    with pytest.raises(ValueError):
        list(expanding_windows(4, 5, 0.5))
