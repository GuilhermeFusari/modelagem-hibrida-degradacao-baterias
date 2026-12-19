"""Calibração do modelo físico contra dados reais (Fase 2, tarefa 6).

Versão mínima: um parâmetro por vez (o mais sensível segundo o Sobol), em escala log10, por
busca limitada (``scipy.optimize.minimize_scalar``). O alvo é uma curva de SOH relativa ao
primeiro ciclo. Para mais parâmetros ao mesmo tempo o caminho é o PyBOP.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from degrada.physics.run import simulate
from degrada.physics.scenarios import Scenario


def median_curve(df: pd.DataFrame, max_cycle: int, step: int = 10) -> pd.DataFrame:
    """Curva mediana de SOH relativo ao ciclo 2 entre várias células (com faixa 10-90%)."""
    grid = np.arange(2, max_cycle + 1, step)
    curves = []
    for _, g in df.groupby("cell_id"):
        g = g.sort_values("cycle")
        rel = g["capacity_Ah"] / g["capacity_Ah"].iloc[1]
        curves.append(np.interp(grid, g["cycle"], rel, right=np.nan))
    C = np.array(curves)
    return pd.DataFrame({"cycle": grid, "soh_rel": np.nanmedian(C, 0),
                         "p10": np.nanquantile(C, 0.1, 0), "p90": np.nanquantile(C, 0.9, 0),
                         "n_cells": np.sum(~np.isnan(C), 0)})


def calibrate_one(sc: Scenario, target: pd.DataFrame, param: str, log10_bounds: tuple,
                  base_overrides: dict | None = None, nominal_capacity_Ah=None,
                  maxiter: int = 10, verbose: bool = True,
                  capacity: str = "cycle_capacity_Ah") -> dict:
    """Acha o valor de ``param`` que melhor reproduz ``target`` (colunas cycle, soh_rel).

    ``capacity``: coluna da simulação comparada ao alvo. O padrão é a capacidade na corrente do
    próprio ensaio (a 4C no Severson), a mesma grandeza medida; ``esoh_capacity_Ah`` é a
    capacidade a baixa corrente, usada na primeira versão.
    """
    base = dict(base_overrides or {})
    hist = []

    def loss(x):
        ov = {**base, param: float(10 ** x)}
        df = simulate(sc, overrides=ov, nominal_capacity_Ah=nominal_capacity_Ah,
                      save_every=10_000)
        col = capacity if capacity in df and df[capacity].notna().sum() > 1 else "esoh_capacity_Ah"
        sim = df[col] / df[col].iloc[min(1, len(df) - 1)]
        pred = np.interp(target["cycle"], df["cycle"], sim, right=np.nan)
        err = pred - target["soh_rel"].to_numpy()
        # ciclos que a simulação não alcançou contam como erro grande
        err = np.where(np.isnan(err), 0.2, err)
        r = float(np.sqrt(np.mean(err ** 2)))
        hist.append((x, r))
        if verbose:
            print(f"  log10({param[:30]}…) = {x:.3f} -> RMSE {r:.4f}", flush=True)
        return r

    res = minimize_scalar(loss, bounds=log10_bounds, method="bounded",
                          options={"maxiter": maxiter, "xatol": 0.02})
    return {"param": param, "value": float(10 ** res.x), "log10": float(res.x),
            "rmse": float(res.fun), "history": hist}
