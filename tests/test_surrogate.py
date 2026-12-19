import numpy as np
import pytest

torch = pytest.importorskip("torch")
from degrada.surrogate import INPUTS  # noqa: E402
from degrada.surrogate.models import PCAMLPEnsemble  # noqa: E402


def _dados(n, seed):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(5, 45, n), rng.uniform(0.3, 3, n), rng.uniform(0.5, 4, n),
                         rng.uniform(0.5, 1, n)] + [10 ** rng.uniform(-22, -20, n)] * 4)
    assert X.shape[1] == len(INPUTS)
    t = np.arange(1, 51)
    Y = 1 - (0.002 * X[:, :1] / 25) * t + rng.normal(0, 0.002, (n, 50))
    return X, Y


def test_faixa_calibrada_cobre():
    X, Y = _dados(160, 0)
    m = PCAMLPEnsemble(n_members=2, k=3, width=16, depth=2, epochs=80).fit(X[:100], Y[:100])
    m.calibrate(X[100:130], Y[100:130])
    mu, lo, hi = m.predict_band(X[130:])
    assert np.all(lo <= mu) and np.all(mu <= hi)
    assert np.mean((Y[130:] >= lo) & (Y[130:] <= hi)) > 0.8
