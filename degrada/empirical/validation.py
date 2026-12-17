"""Validação do modelo empírico: corte precoce por célula e leave-one-cell-out (Fase 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from degrada import EOL_SOH
from degrada.empirical.model import (
    extend_usage,
    fit_bayes,
    fit_least_squares,
    predictive_band,
)
from degrada.metrics import coverage, crossing_cycle, rmse


def _fit(d, method, fixed, **kw):
    return fit_bayes(d, fixed=fixed, **kw) if method == "bayes" else fit_least_squares(d, fixed)


def _eol_from_band(cyc, band, threshold=EOL_SOH):
    """Ciclo de fim de vida previsto (mediana) e faixa: curva 'hi' cruza depois, 'lo' antes."""
    return (crossing_cycle(cyc, band["mid"], threshold),
            crossing_cycle(cyc, band["lo"], threshold),
            crossing_cycle(cyc, band["hi"], threshold))


def early_split(d: pd.DataFrame, cell_id: str, frac: float = 0.4, method: str = "ls",
                fixed: dict | None = None, extend_to_eol: bool = True, **kw) -> dict:
    """Ajusta nos primeiros ``frac`` da curva da célula e prevê o resto."""
    c = d[d["cell_id"] == cell_id].sort_values("cycle").reset_index(drop=True)
    n_train = max(int(np.ceil(frac * len(c))), 3)
    train, test = c.iloc[:n_train], c.iloc[n_train:]
    fit = _fit(train, method, fixed, **kw)
    band = predictive_band(fit, test)
    out = _summary(cell_id, test, band, fit)
    out.update({"frac": frac, "n_train": n_train})
    if extend_to_eol:
        fut = pd.concat([test, extend_usage(c, n_future=int(c["cycle"].max() * 2))],
                        ignore_index=True)
        fb = predictive_band(fit, fut)
        out["eol_pred"], out["eol_lo"], out["eol_hi"] = _eol_from_band(fut["cycle"], fb)
    out["fit"], out["band"], out["test"], out["train"] = fit, band, test, train
    return out


def leave_one_cell_out(d: pd.DataFrame, method: str = "ls", fixed: dict | None = None,
                       **kw) -> list[dict]:
    """Ajusta em todas as células menos uma e prevê a curva inteira da que ficou de fora."""
    out = []
    for cid in d["cell_id"].unique():
        train, test = d[d["cell_id"] != cid], d[d["cell_id"] == cid].reset_index(drop=True)
        fit = _fit(train, method, fixed, **kw)
        band = predictive_band(fit, test)
        r = _summary(cid, test, band, fit)
        r["fit"], r["band"], r["test"] = fit, band, test
        out.append(r)
    return out


def _summary(cell_id, test, band, fit) -> dict:
    true_eol = crossing_cycle(test["cycle"], test["soh"])
    pred_eol = crossing_cycle(test["cycle"], band["mid"])
    return {
        "cell_id": cell_id,
        "rmse_soh": rmse(test["soh"], band["mid"]),
        "coverage_95": coverage(test["soh"], band["lo"], band["hi"]),
        "eol_true": true_eol,
        "eol_pred_in_window": pred_eol,
        "params": fit.params,
    }
