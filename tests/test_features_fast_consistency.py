import numpy as np

import pytest

from trader_es.features_fast import (
    NUMBA_AVAILABLE,
    compute_features_numba,
    compute_features_numpy,
)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="numba not installed")
def test_features_numba_matches_numpy():
    rng = np.random.default_rng(0)
    close = rng.lognormal(mean=10.0, sigma=0.1, size=500).astype(np.float64)
    high = close + rng.random(500) * 5.0
    low = close - rng.random(500) * 5.0
    low = np.minimum(low, high)

    base = compute_features_numpy(close, high, low)
    fast = compute_features_numba(close, high, low)

    for name in base:
        assert np.allclose(base[name], fast[name], rtol=1e-5, atol=1e-6, equal_nan=True)
