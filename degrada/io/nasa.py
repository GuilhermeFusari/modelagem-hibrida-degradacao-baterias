"""Leitor do NASA PCoE Li-ion Battery Aging Dataset (Saha & Goebel, 2007).

Celulas 18650 de 2,0 Ah ciclando a temperaturas ambientes de 4, 24 e 43/44 C.
Cada arquivo ``BXXXX.mat`` tem uma lista de ensaios ``cycle`` dos tipos
``charge``, ``discharge`` e ``impedance``.

Convencoes desta tabela:

* ``cycle``: contador 1, 2, 3... das descargas da celula (cada descarga = um
  ciclo de envelhecimento, porque toda descarga e precedida de uma carga).
* ``time_s``: instante do FIM da descarga, em segundos, contado a partir do
  inicio do primeiro ensaio do arquivo (relogio de parede: inclui pausas,
  descansos e ensaios de impedancia).
* ``ah_throughput``: soma das capacidades de descarga (Ah) ate este ciclo,
  inclusive. SO DESCARGA (nao divide carga+descarga).
* ``resistance_ohm``: ``Re`` (resistencia ohmica/eletrolito, ajuste do
  espectro EIS) do ensaio de impedancia mais recente ANTES desta descarga.
  NaN antes do primeiro EIS ou quando o ajuste e invalido (<= 0).
* ``temperature_C``: ``ambient_temperature`` do proprio ensaio de descarga
  (B0038-B0040 alternam 24 e 44 C ao longo do teste).

Colunas extras: ``rct_ohm`` (Rct do mesmo EIS), ``discharge_current_A``
(mediana de ``|Current_measured|`` na descarga), ``cutoff_V`` (tensao minima
medida), ``discharge_duration_s``, ``qc_ok`` (False para pontos suspeitos:
capacidade fora de 0,25-1,1 x nominal ou a mais de 0,1 Ah da mediana movel de
5 pontos da propria celula; nada e removido, so marcado).
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import DEFAULT_RAW, as_float, finalize

DATASET = "nasa_pcoe"
NOMINAL_AH = 2.0


def _t0(vec) -> _dt.datetime:
    v = np.asarray(vec, dtype=float).ravel()
    sec = float(v[5])
    return _dt.datetime(int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4])) + _dt.timedelta(
        seconds=sec
    )


def _load_cell(path: Path) -> list[dict]:
    import scipy.io as sio

    name = path.stem
    m = sio.loadmat(path, simplify_cells=True)
    cycles = m[name]["cycle"]
    if isinstance(cycles, dict):
        cycles = [cycles]
    start = _t0(cycles[0]["time"])
    rows: list[dict] = []
    re_last = np.nan
    rct_last = np.nan
    n = 0
    ah = 0.0
    for c in cycles:
        kind = str(c["type"]).strip()
        data = c["data"]
        if kind == "impedance":
            re = as_float(data.get("Re", np.nan))
            rct = as_float(data.get("Rct", np.nan))
            re_last = re if np.isfinite(re) and re > 0 else np.nan
            rct_last = rct if np.isfinite(rct) and rct > 0 else np.nan
            continue
        if kind != "discharge":
            continue
        cap = as_float(data.get("Capacity", np.nan))
        if not np.isfinite(cap) or cap <= 0:
            continue
        n += 1
        ah += cap
        t = np.asarray(data.get("Time", []), dtype=float).ravel()
        dur = float(t[-1] - t[0]) if t.size else np.nan
        t_start = (_t0(c["time"]) - start).total_seconds()
        i = np.abs(np.asarray(data.get("Current_measured", []), dtype=float).ravel())
        v = np.asarray(data.get("Voltage_measured", []), dtype=float).ravel()
        rows.append(
            {
                "dataset": DATASET,
                "cell_id": name,
                "cycle": n,
                "time_s": t_start + (dur if np.isfinite(dur) else 0.0),
                "temperature_C": as_float(c["ambient_temperature"]),
                "ah_throughput": ah,
                "capacity_Ah": cap,
                "resistance_ohm": re_last,
                "nominal_capacity_Ah": NOMINAL_AH,
                "rct_ohm": rct_last,
                "discharge_current_A": float(np.median(i[i > 0.05]))
                if np.any(i > 0.05)
                else np.nan,
                "cutoff_V": float(np.min(v)) if v.size else np.nan,
                "discharge_duration_s": dur,
            }
        )
    return rows


def load_nasa(raw_dir: str | Path | None = None) -> pd.DataFrame:
    """Le todos os ``B*.mat`` de ``raw_dir`` (padrao ``data/raw/nasa_pcoe``)."""
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW / DATASET
    files = sorted(raw_dir.glob("B*.mat"))
    if not files:
        raise FileNotFoundError(f"nenhum B*.mat em {raw_dir}; rode scripts/download_nasa.py")
    rows: list[dict] = []
    for f in files:
        rows.extend(_load_cell(f))
    df = finalize(pd.DataFrame(rows))
    med = df.groupby("cell_id")["capacity_Ah"].transform(
        lambda s: s.rolling(5, center=True, min_periods=1).median()
    )
    in_range = df["capacity_Ah"].between(0.25 * NOMINAL_AH, 1.1 * NOMINAL_AH)
    df["qc_ok"] = in_range & ((df["capacity_Ah"] - med).abs() <= 0.1)
    return df
