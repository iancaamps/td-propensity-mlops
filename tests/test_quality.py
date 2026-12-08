import pandas as pd
import pytest

from tdmodel.quality import incident, validate


def test_bad_batch_is_blocked():
    with pytest.raises(ValueError, match='Quarantine'):
        validate(pd.DataFrame({'age': ['bad']}), {'features': {'age': {'type': 'numeric'}}})


def test_alert_requires_investigation():
    assert 'investigate' in incident({'overall': 'alert'})['action']
