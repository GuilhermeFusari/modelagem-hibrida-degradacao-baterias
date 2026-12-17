"""Leitor do CALCE CS2 (celulas prismaticas LiCoO2 de 1,1 Ah, ciclador Arbin).

Celulas CS2_35, CS2_36, CS2_37 e CS2_38: carga CC-CV a 0,5 C ate 4,2 V
(corte 0,05 A) e descarga CC a 1 C (1,1 A) ate 2,7 V. Os dados vem em varios
``.xlsx`` por celula (um por sessao de teste, exportados pelo Arbin), com
``Cycle_Index`` reiniciando em cada arquivo.

Convencoes:

* Arquivos com conteudo duplicado (mesmo numero de linhas, mesmo inicio/fim
  e mesma soma de capacidade) entram uma vez so.
* Arquivos ordenados pelo primeiro ``Date_Time`` da planilha (o nome do
  arquivo nao e confiavel como data de inicio).
* ``cycle``: contador 1, 2, 3... de ciclos COM descarga valida (capacidade de
  descarga > 0,1 Ah), concatenando todos os arquivos da celula.
* ``capacity_Ah``: amplitude de ``Discharge_Capacity(Ah)`` nas linhas com
  corrente negativa daquele ciclo.
* ``resistance_ohm``: mediana dos valores > 0 de ``Internal_Resistance(Ohm)``
  no ciclo (medida pelo Arbin por pulso); NaN se nao houver.
* ``time_s``: ``Date_Time`` do fim da descarga menos o primeiro ``Date_Time``
  da celula (relogio de parede).
* ``ah_throughput``: SO DESCARGA, soma de ``capacity_Ah`` ate o ciclo.
* ``temperature_C``: 25 C ASSUMIDO (sala do laboratorio; o dataset nao
  registra temperatura ambiente nem da celula).

Colunas extras: ``discharge_current_A`` (mediana de |I| na descarga),
``source_file`` e ``qc_ok`` (False se a capacidade sai de 0,1-1,2 Ah, a
corrente de descarga foge de 1,1 A +- 10 %, ou o ponto esta a mais de 0,05 Ah
da mediana movel de 5 ciclos).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ._common import DEFAULT_RAW, finalize

DATASET = "calce_cs2"
RAW_SUBDIR = "calce"
NOMINAL_AH = 1.1
ASSUMED_AMBIENT_C = 25.0


def _read_xlsx(path: Path) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    chans = [v for k, v in sheets.items() if k.startswith("Channel")]
    if not chans:
        return pd.DataFrame()
    df = pd.concat(chans, ignore_index=True)
    df["Date_Time"] = pd.to_datetime(df["Date_Time"])
    return df


def _cell_rows(cell: str, files: list[Path]) -> list[dict]:
    data = []
    seen: set[tuple] = set()
    for f in files:
        d = _read_xlsx(f)
        if not len(d):
            continue
        # alguns arquivos sao copias de outra sessao (ex.: CS2_35_2_4_11 e
        # CS2_35_2_10_11): mantem so a primeira ocorrencia
        key = (
            len(d),
            d["Date_Time"].iloc[0],
            d["Date_Time"].iloc[-1],
            round(float(d["Discharge_Capacity(Ah)"].sum()), 6),
        )
        if key in seen:
            continue
        seen.add(key)
        d["source_file"] = f.name
        data.append(d)
    data.sort(key=lambda d: d["Date_Time"].iloc[0])
    if not data:
        return []
    t0 = data[0]["Date_Time"].iloc[0]
    rows: list[dict] = []
    n = 0
    ah = 0.0
    for d in data:
        for _, g in d.groupby("Cycle_Index", sort=True):
            dis = g[g["Current(A)"] < -0.01]
            if len(dis) < 2:
                continue
            cap = float(dis["Discharge_Capacity(Ah)"].max() - dis["Discharge_Capacity(Ah)"].min())
            if cap <= 0.1:
                continue
            n += 1
            ah += cap
            ir = g["Internal_Resistance(Ohm)"]
            ir = ir[ir > 0]
            rows.append(
                {
                    "dataset": DATASET,
                    "cell_id": cell,
                    "cycle": n,
                    "time_s": (dis["Date_Time"].iloc[-1] - t0).total_seconds(),
                    "temperature_C": ASSUMED_AMBIENT_C,
                    "ah_throughput": ah,
                    "capacity_Ah": cap,
                    "resistance_ohm": float(ir.median()) if len(ir) else np.nan,
                    "nominal_capacity_Ah": NOMINAL_AH,
                    "discharge_current_A": float(dis["Current(A)"].abs().median()),
                    "source_file": str(g["source_file"].iloc[0]),
                }
            )
    return rows


def load_calce(raw_dir: str | Path | None = None) -> pd.DataFrame:
    """Le ``data/raw/calce/CS2_*/*.xlsx`` e devolve a tabela padrao."""
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW / RAW_SUBDIR
    cells = sorted(p for p in raw_dir.glob("CS2_*") if p.is_dir())
    if not cells:
        raise FileNotFoundError(f"nenhuma pasta CS2_* em {raw_dir}; rode scripts/download_calce.py")
    rows: list[dict] = []
    for c in cells:
        rows.extend(_cell_rows(c.name, sorted(c.glob("*.xlsx"))))
    df = finalize(pd.DataFrame(rows))
    med = df.groupby("cell_id")["capacity_Ah"].transform(
        lambda s: s.rolling(5, center=True, min_periods=1).median()
    )
    df["qc_ok"] = (
        df["capacity_Ah"].between(0.1, 1.2)
        & df["discharge_current_A"].between(0.99, 1.21)
        & ((df["capacity_Ah"] - med).abs() <= 0.05)
    )
    return df
