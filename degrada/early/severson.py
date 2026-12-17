"""Baseline de Severson et al. 2019 (Fase 4, tarefa 1): modelo "variance".

Feature: log10 da variância de ΔQ_100-10(V) = Q_100(V) - Q_10(V), a diferença entre as curvas de
descarga (capacidade em função da tensão) do ciclo 100 e do ciclo 10.
Alvo: log10 da vida útil (ciclos até 80% da capacidade nominal, 0,88 Ah).
Regressão: elastic net. No artigo o erro desse modelo é 14,7% (teste primário) e 11,4%
(teste secundário, lote 2018-04-12).

Divisão do artigo: células dos lotes 1 e 2 alternadas entre treino e teste primário (ordem de
índice), lote 3 = teste secundário. A célula atípica de vida muito curta fica no teste primário.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def delta_q_features(qdlin_10: np.ndarray, qdlin_100: np.ndarray) -> pd.DataFrame:
    """Features de ΔQ(V) por célula (linhas = células, colunas = 1000 pontos de tensão)."""
    dq = np.asarray(qdlin_100) - np.asarray(qdlin_10)
    return pd.DataFrame({
        "log_var_dq": np.log10(np.abs(np.var(dq, axis=1))),
        "log_min_dq": np.log10(np.abs(np.min(dq, axis=1))),
        "log_abs_mean_dq": np.log10(np.abs(np.mean(dq, axis=1))),
    })


def severson_split(cells: pd.DataFrame) -> pd.Series:
    """'train', 'test1' (primário) ou 'test2' (secundário) seguindo a divisão do artigo.

    ``cells`` precisa da coluna ``batch`` com o nome/data do lote e estar na ordem original.
    """
    batches = sorted(cells["batch"].unique())
    if len(batches) < 3:
        raise ValueError("a divisão do Severson precisa dos três lotes")
    sec = cells["batch"] == batches[-1]
    split = pd.Series("test2", index=cells.index)
    idx = np.flatnonzero(~sec.to_numpy())
    split.iloc[idx[1::2]] = "train"
    split.iloc[idx[0::2]] = "test1"
    return split


class VarianceModel:
    """Elastic net sobre log10(var ΔQ) com intervalo por bootstrap."""

    features = ["log_var_dq"]

    def __init__(self, n_boot: int = 500, seed: int = 0):
        self.n_boot, self.seed = n_boot, seed

    def _new(self):
        return make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0],
                                                            cv=4, random_state=self.seed))

    def fit(self, F: pd.DataFrame, cycle_life):
        X, y = F[self.features].to_numpy(), np.log10(np.asarray(cycle_life, float))
        self.model = self._new().fit(X, y)
        rng = np.random.default_rng(self.seed)
        self.boot = []
        resid_sd = np.std(y - self.model.predict(X))
        for _ in range(self.n_boot):
            i = rng.integers(0, len(y), len(y))
            self.boot.append(self._new().fit(X[i], y[i]))
        self.resid_sd = resid_sd
        return self

    def predict(self, F: pd.DataFrame, interval: float = 0.95) -> pd.DataFrame:
        X = F[self.features].to_numpy()
        mid = 10 ** self.model.predict(X)
        rng = np.random.default_rng(self.seed + 1)
        sims = np.stack([b.predict(X) for b in self.boot])
        sims = sims + rng.normal(0, self.resid_sd, sims.shape)  # erro de previsão, não só da média
        a = (1 - interval) / 2
        lo, hi = np.quantile(10 ** sims, [a, 1 - a], axis=0)
        return pd.DataFrame({"mid": mid, "lo": lo, "hi": hi}, index=F.index)


def percent_error(true, pred) -> float:
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    return float(100 * np.mean(np.abs(pred - true) / true))


def cycle_features(df: pd.DataFrame, first: int = 2, last: int = 100) -> pd.DataFrame:
    """Features dos dados por ciclo (ciclos ``first`` a ``last``), uma linha por célula.

    Usa só linhas com ``qc_ok`` quando a coluna existe. Ciclos faltando são trocados pelo ciclo
    disponível mais próximo dentro da janela. Colunas: capacidade no primeiro e no último ciclo,
    diferença entre o máximo da janela e o primeiro ciclo, resistência interna média e sua
    variação na janela e, se houver, temperatura média da célula na descarga.
    """
    d = df[(df["cycle"] >= first) & (df["cycle"] <= last)]
    if "qc_ok" in d:
        d = d[d["qc_ok"]]
    rows = {}
    for cell, g in d.groupby("cell_id", sort=False):
        g = g.sort_values("cycle")
        q, c = g["capacity_Ah"].to_numpy(), g["cycle"].to_numpy()
        q_first, q_last = q[np.argmin(np.abs(c - first))], q[np.argmin(np.abs(c - last))]
        ir = g["resistance_ohm"].to_numpy()
        row = {"q_first": q_first, "q_last": q_last, "q_max_minus_first": q.max() - q_first,
               "ir_mean": np.nanmean(ir),
               "ir_delta": ir[np.argmin(np.abs(c - last))] - ir[np.argmin(np.abs(c - first))]}
        if "tdlin_mean_C" in g:
            row["t_mean"] = g["tdlin_mean_C"].mean()
        rows[cell] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def dq_stats(qdlin_10: np.ndarray, qdlin_100: np.ndarray) -> pd.DataFrame:
    """Resumo de ΔQ(V): log10 de |variância|, |mínimo|, |média|, assimetria e curtose."""
    from scipy.stats import kurtosis, skew

    dq = np.asarray(qdlin_100, float) - np.asarray(qdlin_10, float)
    F = delta_q_features(qdlin_10, qdlin_100)
    F["log_skew_dq"] = np.log10(np.abs(skew(dq, axis=1)))
    F["log_kurt_dq"] = np.log10(np.abs(kurtosis(dq, axis=1)))
    return F
