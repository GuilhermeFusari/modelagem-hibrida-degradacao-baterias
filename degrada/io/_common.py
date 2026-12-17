"""Definicoes comuns aos leitores de datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Colunas da tabela padrao, na ordem. Uma linha por (celula, medicao de capacidade).
#: Leitores podem acrescentar colunas extras depois destas.
STANDARD_COLUMNS: list[str] = [
    "dataset",  # str: nome curto do dataset
    "cell_id",  # str: identificador da celula dentro do dataset
    "cycle",  # int: numero do ciclo de envelhecimento
    "time_s",  # float: tempo decorrido desde o inicio do teste (NaN se desconhecido)
    "temperature_C",  # float: temperatura ambiente do ensaio
    "ah_throughput",  # float: Ah acumulado (ver doc de cada leitor: descarga ou (carga+descarga)/2)
    "capacity_Ah",  # float: capacidade de descarga medida
    "resistance_ohm",  # float: resistencia interna (NaN se nao houver)
    "nominal_capacity_Ah",  # float: capacidade nominal da celula
]

_DTYPES = {
    "dataset": "string",
    "cell_id": "string",
    "cycle": "int64",
    "time_s": "float64",
    "temperature_C": "float64",
    "ah_throughput": "float64",
    "capacity_Ah": "float64",
    "resistance_ohm": "float64",
    "nominal_capacity_Ah": "float64",
}

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw"
DEFAULT_PROCESSED = ROOT / "data" / "processed"


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena colunas (padrao primeiro), converte tipos e ordena linhas."""
    missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"faltam colunas padrao: {missing}")
    extra = [c for c in df.columns if c not in STANDARD_COLUMNS]
    df = df[STANDARD_COLUMNS + extra].copy()
    for c, t in _DTYPES.items():
        df[c] = df[c].astype(t)
    df = df.sort_values(["cell_id", "cycle"], kind="stable").reset_index(drop=True)
    return df


def as_float(x) -> float:
    """Converte escalares vindos de .mat (arrays vazios, complexos) em float."""
    a = np.asarray(x)
    if a.size == 0:
        return float("nan")
    v = a.ravel()[0]
    if np.iscomplexobj(v):
        v = v.real
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")
