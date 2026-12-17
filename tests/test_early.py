import numpy as np
import pandas as pd

from degrada.early import VarianceModel, bacon_watts, delta_q_features, knee_point, percent_error


def test_knee_found():
    n = np.arange(0, 1000, 5.0)
    q = bacon_watts(n, 1.0, -0.0002, -0.0001, 700, 20)
    q = q + np.random.default_rng(0).normal(0, 0.0005, len(n))
    r = knee_point(n, q)
    assert r["valid"] and abs(r["knee"] - 700) < 40


def test_variance_model_learns_loglinear():
    rng = np.random.default_rng(0)
    n, V = 60, 1000
    life = 10 ** rng.uniform(2.3, 3.3, n)
    var = 10 ** (-2.0 * np.log10(life) + 1.0 + rng.normal(0, 0.05, n))
    q10 = np.zeros((n, V))
    q100 = rng.normal(0, 1, (n, V)) * np.sqrt(var)[:, None]
    F = delta_q_features(q10, q100)
    m = VarianceModel(n_boot=50).fit(F.iloc[:40], life[:40])
    p = m.predict(F.iloc[40:])
    assert percent_error(life[40:], p["mid"]) < 20
    assert (p["lo"] <= p["mid"]).all() and (p["mid"] <= p["hi"]).all()
    assert isinstance(p, pd.DataFrame)
