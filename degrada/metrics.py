"""Métricas comuns a todas as fases: RMSE do SOH, erro de RUL e cobertura do intervalo."""

from __future__ import annotations

import numpy as np

from degrada import EOL_SOH


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.nanmean((y_true - y_pred) ** 2)))


def coverage(y_true, lower, upper) -> float:
    """Fração dos valores reais dentro da faixa [lower, upper]."""
    y, lo, hi = (np.asarray(a, float) for a in (y_true, lower, upper))
    ok = ~(np.isnan(y) | np.isnan(lo) | np.isnan(hi))
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))


def crossing_cycle(cycles, soh, threshold: float = EOL_SOH) -> float:
    """Primeiro ciclo em que a curva de SOH cruza o limiar, com interpolação linear.

    Retorna NaN se a curva não chega ao limiar.
    """
    c, s = np.asarray(cycles, float), np.asarray(soh, float)
    below = np.nonzero(s <= threshold)[0]
    if below.size == 0:
        return float("nan")
    i = below[0]
    if i == 0:
        return float(c[0])
    c0, c1, s0, s1 = c[i - 1], c[i], s[i - 1], s[i]
    if s1 == s0:
        return float(c1)
    return float(c0 + (threshold - s0) * (c1 - c0) / (s1 - s0))


def rul_abs_error(true_eol_cycle: float, pred_eol_cycle: float) -> float:
    """Erro absoluto do fim de vida previsto, em ciclos (equivale ao erro do RUL)."""
    return float(abs(true_eol_cycle - pred_eol_cycle))
