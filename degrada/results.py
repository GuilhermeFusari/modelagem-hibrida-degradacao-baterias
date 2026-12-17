"""Tabela de resultados comum a todas as fases (results/resultados.csv)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "resultados.csv"
COLUMNS = [
    "data", "fase", "modelo", "dataset", "protocolo", "celula",
    "rmse_soh", "erro_rul_ciclos", "erro_vida_pct", "cobertura_95", "observacao",
]


def record(path: Path = RESULTS_PATH, **row) -> pd.DataFrame:
    """Acrescenta (ou substitui, se fase/modelo/dataset/protocolo/celula já existir) uma linha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {c: row.get(c) for c in COLUMNS}
    row["data"] = row["data"] or dt.date.today().isoformat()
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    key = ["fase", "modelo", "dataset", "protocolo", "celula"]
    if len(df):
        same = (df[key].astype(str) == pd.Series({k: str(row[k]) for k in key})).all(axis=1)
        df = df[~same]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    return df
