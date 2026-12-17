import numpy as np
import pandas as pd

from degrada.empirical import capacity_loss, early_split, fit_least_squares, prepare


def synthetic(n_cells=3, seed=0):
    rng = np.random.default_rng(seed)
    true = {"A": 0.004, "Ea": 35000, "z1": 0.5, "B": 0.0004, "Eb": 30000, "z2": 0.9}
    rows = []
    for c in range(n_cells):
        T = [25, 35, 45][c % 3]
        for cyc in range(0, 1500, 25):
            days, efc = cyc * 0.5, cyc * 0.95
            loss = capacity_loss(true, days, efc, T + 273.15)
            rows.append(dict(dataset="sint", cell_id=f"c{c}", cycle=cyc, time_s=days * 86400,
                             temperature_C=T, ah_throughput=efc * 2.0,
                             capacity_Ah=2.0 * (1 - loss) + rng.normal(0, 0.002),
                             resistance_ohm=np.nan, nominal_capacity_Ah=2.0))
    return pd.DataFrame(rows), true


def test_fit_recovers_prediction():
    df, _ = synthetic()
    d = prepare(df)
    fit = fit_least_squares(d)
    from degrada.empirical import predict_soh
    assert np.sqrt(np.mean((predict_soh(fit.params, d) - d["soh"]) ** 2)) < 0.005


def test_early_split_runs():
    df, _ = synthetic()
    d = prepare(df)
    r = early_split(d, "c2", frac=0.4, fixed={"Ea": 35000, "Eb": 30000})
    assert r["rmse_soh"] < 0.03
    assert 0 <= r["coverage_95"] <= 1
