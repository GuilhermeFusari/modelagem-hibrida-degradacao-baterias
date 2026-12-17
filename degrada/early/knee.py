"""Detecção do joelho da curva de capacidade (Fase 4, tarefa 2).

Modelo de Bacon-Watts, como em Fermín-Cueto et al. 2020 (Energy and AI 1, 100006):
    Q(n) = a0 + a1·(n - n_k) + a2·(n - n_k)·tanh((n - n_k)/γ)
O ponto de joelho é n_k: a curva troca de uma reta de inclinação (a1 - a2) para outra de
inclinação (a1 + a2). Joelho de verdade exige a2 < 0 (a queda acelera).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def bacon_watts(n, a0, a1, a2, nk, gamma=1e-8):
    x = n - nk
    return a0 + a1 * x + a2 * x * np.tanh(x / gamma)


def knee_point(cycles, capacity, gamma: float | None = None) -> dict:
    """Ajusta Bacon-Watts e devolve o ciclo do joelho com intervalo de 95% (do ajuste)."""
    n = np.asarray(cycles, float)
    q = np.asarray(capacity, float)
    ok = ~(np.isnan(n) | np.isnan(q))
    n, q = n[ok], q[ok]
    g = gamma if gamma is not None else max(0.02 * (n.max() - n.min()), 1.0)
    best = None
    for frac in (0.5, 0.6, 0.7, 0.8, 0.9):
        nk0 = n.min() + frac * (n.max() - n.min())
        p0 = [np.interp(nk0, n, q), -1e-4, -1e-4, nk0]
        try:
            p, cov = curve_fit(lambda x, a0, a1, a2, nk: bacon_watts(x, a0, a1, a2, nk, g),
                               n, q, p0=p0, maxfev=20_000)
        except (RuntimeError, ValueError):
            continue
        sse = float(np.sum((bacon_watts(n, *p, g) - q) ** 2))
        if best is None or sse < best[0]:
            best = (sse, p, cov)
    if best is None:
        return {"knee": np.nan, "lo": np.nan, "hi": np.nan, "valid": False}
    _, p, cov = best
    sd = float(np.sqrt(cov[3, 3])) if np.isfinite(cov[3, 3]) else np.nan
    valid = bool(p[2] < 0 and n.min() < p[3] < n.max())
    return {"knee": float(p[3]), "lo": float(p[3] - 1.96 * sd), "hi": float(p[3] + 1.96 * sd),
            "valid": valid, "params": p.tolist()}
