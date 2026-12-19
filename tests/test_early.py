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


def test_fit_cell_severson_recupera_parametros():
    """Com modelos de brinquedo (curvas que dependem dos parâmetros de forma conhecida), o
    ajuste deve voltar aos parâmetros que geraram a célula."""
    import numpy as np

    from degrada.early.hybrid import fit_cell_severson
    from degrada.surrogate.generator import SEVERSON_DEGRADATION

    rs = list(SEVERSON_DEGRADATION.values())

    def u_of(X):
        return np.column_stack([(np.log10(X[:, 3 + j]) - np.log10(r.lo))
                                / (np.log10(r.hi) - np.log10(r.lo)) for j, r in enumerate(rs)])

    class Cap:
        def predict(self, X):
            u = u_of(X)
            t = np.arange(1, 201)
            return 1 - 0.0002 * (u[:, [2]] + 0.3 * u[:, [1]]) * t, None

    class DQ:
        def predict(self, X):
            u = u_of(X)
            v = np.linspace(0, 1, 100)
            return -0.01 * (u[:, [1]] * v + u[:, [2]] * v ** 3 + 0.5 * u[:, [0]] * np.sin(6 * v)), None

    alvo = np.array([[0.3, 0.6, 0.8]])
    Xa = np.array([[5.4, 0.4, 3.6] + [10 ** (np.log10(r.lo) + a * (np.log10(r.hi) - np.log10(r.lo)))
                                      for r, a in zip(rs, alvo[0])]])
    c = np.arange(2, 101)
    out = fit_cell_severson(Cap(), DQ(), {"c1": 5.4, "soc1": 0.4, "c2": 3.6}, c,
                            Cap().predict(Xa)[0][0][c - 1], DQ().predict(Xa)[0][0])
    est = [out[k] for k in out if k.startswith("log10_")]
    true = [np.log10(v) for v in Xa[0, 3:]]
    assert np.allclose(est, true, atol=0.1)
    assert out["fit_rmse_dq"] < 1e-3
