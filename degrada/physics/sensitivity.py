"""Análise de sensibilidade de Sobol (Fase 2, tarefa 5) com SALib.

Mede quanto cada parâmetro de degradação mexe na perda de capacidade depois de ``n_cycles``.
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd
import pybamm
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample

from degrada.physics.run import simulate
from degrada.physics.scenarios import Scenario

# log10 dos parâmetros, uma década para cada lado do OKane2022
PROBLEM = {
    "num_vars": 6,
    "names": [
        "SEI solvent diffusivity [m2.s-1]",
        "SEI growth activation energy [J.mol-1]",
        "Lithium plating kinetic rate constant [m.s-1]",
        "Negative electrode LAM constant proportional term [s-1]",
        "Negative electrode cracking rate",
        "Dead lithium decay constant [s-1]",
    ],
    "bounds": [[-22.6, -20.6], [4.3, 4.8], [-10, -8], [-7.56, -5.56], [-20.4, -18.4],
               [-7, -5]],
}


def _one(args):
    x, sc, nominal = args
    pybamm.set_logging_level("ERROR")
    ov = {k: float(10 ** v) for k, v in zip(PROBLEM["names"], x)}
    try:
        df = simulate(sc, overrides=ov, nominal_capacity_Ah=nominal, save_every=10_000)
        if len(df) < sc.n_cycles:
            return np.nan
        return float(1 - df["soh"].iloc[-1])
    except Exception:
        return np.nan


def run_sobol(sc: Scenario, n_base: int = 8, processes: int = 3, nominal_capacity_Ah=None,
              seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    X = sobol_sample.sample(PROBLEM, n_base, calc_second_order=False, seed=seed)
    with Pool(processes) as pool:
        y = np.array(pool.map(_one, [(x, sc, nominal_capacity_Ah) for x in X], chunksize=1))
    ok = ~np.isnan(y)
    y_f = np.where(ok, y, np.nanmedian(y))  # Sobol precisa da matriz completa
    Si = sobol.analyze(PROBLEM, y_f, calc_second_order=False, seed=seed)
    table = pd.DataFrame({"parametro": PROBLEM["names"], "S1": Si["S1"], "S1_ic": Si["S1_conf"],
                          "ST": Si["ST"], "ST_ic": Si["ST_conf"]}).sort_values("ST",
                                                                             ascending=False)
    table.attrs["n_falhas"] = int((~ok).sum())
    return table, X, y
