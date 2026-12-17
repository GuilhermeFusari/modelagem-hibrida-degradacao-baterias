"""Modelo híbrido da Fase 4: features físicas tiradas do surrogate + feature do Severson.

Para cada célula, ajusta os 4 parâmetros de degradação do surrogate (condições fixas do
protocolo do Severson, limitadas à faixa de treino do surrogate) à curva de capacidade relativa
dos primeiros ``n_early`` ciclos. Os parâmetros estimados (em log10) viram features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from degrada.surrogate.generator import DEGRADATION, INPUTS, USAGE


def _clip_usage(name, v):
    r = USAGE[name]
    return float(np.clip(v, r.lo, r.hi))


def fit_cell_physics(model, cycles, rel_capacity, temperature_C=30.0, charge_C=4.0,
                     discharge_C=4.0, dod=1.0, n_starts: int = 4, seed: int = 0) -> dict:
    """Ajusta os parâmetros de degradação do surrogate a uma curva de capacidade relativa.

    ``model.predict(X)`` devolve (média, dp) com curvas de SOH por ciclo, ciclo 1 na coluna 0.
    Condições fora da faixa de treino do surrogate são cortadas para a borda (e isso é um limite).
    """
    usage = [_clip_usage("temperature_C", temperature_C), _clip_usage("charge_C", charge_C),
             _clip_usage("discharge_C", discharge_C), _clip_usage("dod", dod)]
    ranges = list(DEGRADATION.values())
    c = np.asarray(cycles, int)
    y = np.asarray(rel_capacity, float)
    keep = (c >= 1) & ~np.isnan(y)
    c, y = c[keep], y[keep]

    def to_x(u):
        return np.array([usage + [r.scale(ui) for r, ui in zip(ranges, u)]])

    def loss(u):
        mu, _ = model.predict(to_x(u))
        curve = mu[0] / mu[0][1]  # relativo ao ciclo 2, como o alvo
        idx = np.clip(c - 1, 0, curve.shape[0] - 1)
        return float(np.mean((curve[idx] - y) ** 2))

    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        u0 = np.full(len(ranges), 0.5) if s == 0 else rng.uniform(0.1, 0.9, len(ranges))
        r = minimize(loss, u0, method="L-BFGS-B", bounds=[(0, 1)] * len(ranges))
        if best is None or r.fun < best.fun:
            best = r
    out = {f"log10_{k.split(' [')[0]}": float(np.log10(r.scale(u)))
           for k, r, u in zip(DEGRADATION, ranges, best.x)}
    mu, _ = model.predict(to_x(best.x))
    out["soh_sur_150"] = float(mu[0][-1] / mu[0][1])
    out["fit_rmse"] = float(np.sqrt(best.fun))
    return out


def physics_features(model, sev: pd.DataFrame, n_early: int = 100) -> pd.DataFrame:
    """Features físicas para cada célula da tabela do Severson."""
    rows = []
    for cid, g in sev.groupby("cell_id", sort=False):
        g = g[g["cycle"] <= n_early].sort_values("cycle")
        if len(g) < 10:
            continue
        rel = g["capacity_Ah"] / g["capacity_Ah"].iloc[1]
        rows.append({"cell_id": cid, **fit_cell_physics(model, g["cycle"], rel)})
    return pd.DataFrame(rows)


__all__ = ["INPUTS", "fit_cell_physics", "physics_features"]
