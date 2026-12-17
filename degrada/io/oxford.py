"""Leitor do Oxford Battery Degradation Dataset 1 (Birkl, 2017).

8 celulas pouch Kokam SLPB533459H4 de 740 mAh, camara a 40 C, carga CC-CV e
descarga pelo perfil Artemis urbano; caracterizacao (1C e pseudo-OCV) a cada
100 ciclos ate o fim de vida.

O .mat original (262 MB, sha256 a8f0b928...) so existe no GitHub via Git LFS,
que nao e acessivel deste ambiente. Usamos duas extracoes publicas feitas a
partir do .mat original (ambas declaram o sha256 do original) e conferimos uma
contra a outra (diferenca maxima 0,0005 mAh):

* ``oxford_rpt_capacity.csv`` (Project_3): ``cell, char_cycle,
  capacity_mah_1c, temp_min_c, temp_max_c`` -> base da tabela (519 linhas).
* ``oxford_capacity_checkups.csv`` (sparse-checkup-capacity-forecasting): da o
  instante do fim de cada teste 1C (datas seriais MATLAB convertidas para
  segundos relativos). Esta extracao removeu uma caracterizacao duplicada
  byte a byte (Cell1, ciclo 7100), que aqui fica com ``time_s`` NaN e
  ``qc_ok`` False.

Convencoes:

* ``capacity_Ah``: capacidade da descarga de caracterizacao a 1C (C1dc).
* ``cycle``: numero do ciclo de envelhecimento (0, 100, 200, ...).
* ``time_s``: tempo desde a primeira caracterizacao da celula.
* ``ah_throughput``: ESTIMADO, so descarga: integral trapezoidal da
  capacidade medida ao longo dos ciclos (sum ``dN * (Q_i + Q_{i-1}) / 2``),
  ou seja, supoe que cada ciclo de perfil Artemis descarrega a capacidade
  disponivel. Nao ha corrente por ciclo nas extracoes; o valor real e menor
  se o perfil nao descarregar ate o corte.
* ``resistance_ohm``: NaN (nao extraido).

Colunas extras: ``cell_temp_min_C``, ``cell_temp_max_C`` (temperatura da
celula durante o teste 1C) e ``qc_ok``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ._common import DEFAULT_RAW, finalize

DATASET = "oxford"
NOMINAL_AH = 0.740
AMBIENT_C = 40.0


def load_oxford(raw_dir: str | Path | None = None) -> pd.DataFrame:
    """Le ``data/raw/oxford`` (ou ``raw_dir``) e devolve a tabela padrao."""
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW / DATASET
    cap_f = raw_dir / "oxford_rpt_capacity.csv"
    time_f = raw_dir / "oxford_capacity_checkups.csv"
    if not cap_f.exists():
        raise FileNotFoundError(f"{cap_f} nao existe; rode scripts/download_oxford.py")
    cap = pd.read_csv(cap_f)
    cap["cell_id"] = "Cell" + cap["cell"].astype(int).astype(str)
    cap = cap.rename(columns={"char_cycle": "cycle"})
    if time_f.exists():
        tm = pd.read_csv(time_f)[["cell_id", "cycle", "timestamp_s", "Q"]]
        cap = cap.merge(tm, on=["cell_id", "cycle"], how="left")
    else:
        cap["timestamp_s"] = np.nan
        cap["Q"] = np.nan
    cap = cap.sort_values(["cell_id", "cycle"]).reset_index(drop=True)
    q = cap["capacity_mah_1c"].to_numpy(float) / 1000.0

    ah = np.zeros(len(cap))
    for _, idx in cap.groupby("cell_id").indices.items():
        idx = np.sort(idx)
        n = cap["cycle"].to_numpy(float)[idx]
        qi = q[idx]
        inc = np.diff(n) * (qi[1:] + qi[:-1]) / 2.0
        ah[idx] = np.concatenate([[0.0], np.cumsum(inc)])

    df = pd.DataFrame(
        {
            "dataset": DATASET,
            "cell_id": cap["cell_id"],
            "cycle": cap["cycle"].astype(int),
            "time_s": cap["timestamp_s"].astype(float),
            "temperature_C": AMBIENT_C,
            "ah_throughput": ah,
            "capacity_Ah": q,
            "resistance_ohm": np.nan,
            "nominal_capacity_Ah": NOMINAL_AH,
            "cell_temp_min_C": cap["temp_min_c"].astype(float),
            "cell_temp_max_C": cap["temp_max_c"].astype(float),
            # linha ausente na extracao com tempo = caracterizacao duplicada
            "qc_ok": cap["timestamp_s"].notna() if time_f.exists() else True,
        }
    )
    return finalize(df)
