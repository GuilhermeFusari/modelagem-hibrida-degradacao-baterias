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


def test_cycle_features_and_dq_stats():
    from degrada.early import cycle_features, dq_stats

    rows = []
    for cell, q0 in [("a", 1.05), ("b", 1.07)]:
        for c in range(1, 120):
            rows.append({"cell_id": cell, "cycle": c, "capacity_Ah": q0 - 1e-4 * c + 0.002 * (c == 5),
                         "resistance_ohm": 0.015 + 1e-6 * c, "qc_ok": True})
    f = cycle_features(pd.DataFrame(rows))
    assert list(f.index) == ["a", "b"]
    assert np.isclose(f.loc["a", "q_first"], 1.05 - 2e-4)
    assert np.isclose(f.loc["a", "q_max_minus_first"], 0.002 - 3e-4)
    assert f["ir_delta"].gt(0).all()
    rng = np.random.default_rng(1)
    s = dq_stats(np.zeros((5, 200)), rng.normal(0, 0.01, (5, 200)))
    assert {"log_var_dq", "log_skew_dq", "log_kurt_dq"} <= set(s.columns)
    assert np.isfinite(s.to_numpy()).all()
