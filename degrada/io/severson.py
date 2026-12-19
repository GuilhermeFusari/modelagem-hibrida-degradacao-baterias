"""Leitor do dataset Severson/Attia (Nature Energy 2019), 124 celulas A123 LFP/grafite.

Celulas APR18650M1A (1,1 Ah nominal) em camara a 30 C, carga rapida com
politicas de 1 ou 2 etapas e descarga 4C ate 2,0 V. Tres lotes:
``b1`` = 2017-05-12, ``b2`` = 2017-06-30, ``b3`` = 2018-04-12.

Os .mat originais (data.matr.io, ~3 GB cada) nao sao acessiveis daqui. A fonte
e o espelho ``dsr-18/long-live-the-battery-dataset``: um TFRecord por celula,
um registro por ciclo, gerado a partir dos .mat originais pelo pipeline padrao
de Severson/Attia (``BuildPkl_Batch*.py`` + junção b2c7/8/9/15/16 nas celulas
b1c0..b1c4, remocao de b1c8/10/12/13/22 e de 5 canais ruidosos do lote 3), e a
divisao train/test/secondary_test do artigo (41/43/40 celulas).

Diferencas importantes em relacao ao .mat original (pipeline do dsr-18):

* So ciclos de 1 ate ``cycle_life`` (o ciclo 0 e os ciclos alem do fim de vida
  foram descartados). Alguns ciclos com dados ruins foram removidos, entao ha
  lacunas na numeracao.
* ``Qdlin`` foi RECALCULADO a partir de Qd(V) bruto da descarga 4C (I < -3,99
  A), com remocao de outliers e filtro Savitzky-Golay em V, e interpolado em
  1000 pontos de tensao de 3,5 V a 2,0 V (o original de Severson vai de 3,6 a
  2,0 V). Serve para as features dQ(V) (Q100 - Q10), mas nao e identico.
* Valores gravados em float32 e divididos por fatores de escala
  (``scaling_factors.csv``); aqui sao desescalados.

Convencoes da tabela padrao:

* ``capacity_Ah``: ``QD`` do resumo por ciclo (capacidade de descarga).
* ``resistance_ohm``: ``IR`` do resumo por ciclo (resistencia interna medida
  pelo ciclador no fim da carga).
* ``time_s``: NaN (o espelho nao tem tempo de teste).
* ``ah_throughput``: SO DESCARGA, integral trapezoidal de QD sobre o numero do
  ciclo (lacunas preenchidas linearmente), com ``ah(c0) = c0 * QD(c0)``.
* ``temperature_C``: 30 (camara).

Colunas extras: ``batch`` (data do lote), ``split`` (train/test/
secondary_test), ``cycle_life`` (ciclos ate 80 %), ``discharge_time``
(tempo de descarga 4C em minutos), ``tdlin_mean_C`` (temperatura media da
celula na descarga) e ``qc_ok`` (False se QD fora de 0,5-1,2 Ah ou a mais de
0,03 Ah da mediana movel de 9 ciclos; nada e removido).

Nao ha politica de carga por celula no espelho (ficou faltando).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import DEFAULT_RAW, finalize
from ._tfrecord import read_tfrecord

DATASET = "severson"
NOMINAL_AH = 1.1
AMBIENT_C = 30.0
BATCH_DATES = {"b1": "2017-05-12", "b2": "2017-06-30", "b3": "2018-04-12"}
VDLIN = np.linspace(3.5, 2.0, 1000)


def _scales(raw_dir: Path) -> dict[str, float]:
    s = pd.read_csv(raw_dir / "scaling_factors.csv").iloc[0].to_dict()
    s["Current_cycle"] = s["Remaining_cycles"]
    return {k: float(v) for k, v in s.items()}


def _files(raw_dir: Path) -> list[Path]:
    files = sorted(raw_dir.glob("*/b*c*.tfrecord"))
    if not files:
        raise FileNotFoundError(f"nenhum TFRecord em {raw_dir}; rode scripts/download_severson.py")
    return files


def _read_cell(path: Path, sc: dict[str, float]):
    recs = list(read_tfrecord(path))
    g = lambda k: np.array([r[k][0] for r in recs], dtype=np.float64) * sc[k]  # noqa: E731
    cyc = np.rint(g("Current_cycle")).astype(int)
    life = np.rint(g("Current_cycle") + g("Remaining_cycles")).astype(int)
    qd = g("QD")
    ir = g("IR")
    dt = g("Discharge_time")
    qdlin = np.stack([r["Qdlin"] for r in recs]).astype(np.float64) * sc["Qdlin"]
    tdlin = np.stack([r["Tdlin"] for r in recs]).astype(np.float64) * sc["Tdlin"]
    return cyc, int(np.median(life)), qd, ir, dt, qdlin, tdlin


def _ah(cyc: np.ndarray, q: np.ndarray) -> np.ndarray:
    inc = np.diff(cyc) * (q[1:] + q[:-1]) / 2.0
    return cyc[0] * q[0] + np.concatenate([[0.0], np.cumsum(inc)])


def load_severson(raw_dir: str | Path | None = None) -> pd.DataFrame:
    """Tabela padrao (uma linha por celula e ciclo) do espelho TFRecord."""
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW / DATASET
    sc = _scales(raw_dir)
    frames = []
    for f in _files(raw_dir):
        cell = f.stem
        cyc, life, qd, ir, dt, _, tdlin = _read_cell(f, sc)
        order = np.argsort(cyc, kind="stable")
        cyc, qd, ir, dt, tdlin = cyc[order], qd[order], ir[order], dt[order], tdlin[order]
        frames.append(
            pd.DataFrame(
                {
                    "dataset": DATASET,
                    "cell_id": cell,
                    "cycle": cyc,
                    "time_s": np.nan,
                    "temperature_C": AMBIENT_C,
                    "ah_throughput": _ah(cyc, qd),
                    "capacity_Ah": qd,
                    "resistance_ohm": ir,
                    "nominal_capacity_Ah": NOMINAL_AH,
                    "batch": BATCH_DATES[cell.split("c")[0]],
                    "split": f.parent.name,
                    "cycle_life": life,
                    "discharge_time": dt,
                    "tdlin_mean_C": tdlin.mean(axis=1),
                }
            )
        )
    df = finalize(pd.concat(frames, ignore_index=True))
    med = df.groupby("cell_id")["capacity_Ah"].transform(
        lambda x: x.rolling(9, center=True, min_periods=1).median()
    )
    df["qc_ok"] = df["capacity_Ah"].between(0.5, 1.2) & ((df["capacity_Ah"] - med).abs() <= 0.03)
    return df


def load_severson_qdlin(
    raw_dir: str | Path | None = None, cycles: tuple[int, ...] = (10, 100)
) -> dict[str, np.ndarray]:
    """Curvas Q(V) de descarga 4C por celula para os ciclos pedidos.

    Se um ciclo pedido foi descartado no espelho, usa o ciclo disponivel mais
    proximo e registra o numero real em ``cycle_used``.

    Retorna dict com ``cell_id`` (n,), ``batch`` (n,), ``split`` (n,),
    ``cycle_life`` (n,), ``cycles_requested`` (k,), ``cycle_used`` (n, k),
    ``voltage_V`` (1000,), ``qdlin_Ah`` (n, k, 1000), ``tdlin_C`` (n, k, 1000).
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW / DATASET
    sc = _scales(raw_dir)
    ids, batches, splits, lives, used, qs, ts = [], [], [], [], [], [], []
    for f in _files(raw_dir):
        cyc, life, _, _, _, qdlin, tdlin = _read_cell(f, sc)
        idx = [int(np.argmin(np.abs(cyc - c))) for c in cycles]
        ids.append(f.stem)
        batches.append(BATCH_DATES[f.stem.split("c")[0]])
        splits.append(f.parent.name)
        lives.append(life)
        used.append(cyc[idx])
        qs.append(qdlin[idx])
        ts.append(tdlin[idx])
    return {
        "cell_id": np.array(ids),
        "batch": np.array(batches),
        "split": np.array(splits),
        "cycle_life": np.array(lives),
        "cycles_requested": np.array(cycles),
        "cycle_used": np.array(used),
        "voltage_V": VDLIN.copy(),
        "qdlin_Ah": np.stack(qs).astype(np.float32),
        "tdlin_C": np.stack(ts).astype(np.float32),
    }


# Protocolo de carga de cada célula. O espelho dos dados não traz essa informação; a tabela
# vem de outro repositório público que leu os .mat originais (campo ``policy_readable``),
# Jayanthachar08/Capstone_Project@e2e4f3c, data/processed/cells_metadata.csv. Conferida com
# os dados daqui: as 124 células presentes, vida útil idêntica em todas, e o mesmo protocolo
# em outras quatro tabelas independentes.
POLICIES_CSV = Path(__file__).with_name("severson_policies.csv")
_POLICY_RE = re.compile(r"^([\d.]+)C\((\d+)%\)-([\d.]+)C?(-newstructure)?$")


def parse_policy(policy: str) -> dict:
    """``"5.4C(40%)-3.6C"`` -> C1 = 5,4C até 40% de carga, C2 = 3,6C de 40% a 80%.

    De 80% a 100% todas as células carregam a 1C com tensão constante no fim; a descarga é a
    4C. ``newstructure`` marca as células testadas com o procedimento revisado (pausas mais
    curtas entre os passos).
    """
    m = _POLICY_RE.match(policy.strip())
    if m is None:
        raise ValueError(f"protocolo não reconhecido: {policy!r}")
    return {"c1": float(m.group(1)), "soc1": int(m.group(2)) / 100, "c2": float(m.group(3)),
            "newstructure": m.group(4) is not None}


def severson_policies() -> pd.DataFrame:
    """Uma linha por célula: cell_id, policy, cycle_life, c1, soc1, c2, newstructure, tempo de
    carga estimado de 0 a 80% (minutos)."""
    df = pd.read_csv(POLICIES_CSV)
    parsed = pd.DataFrame([parse_policy(p) for p in df["policy"]])
    df = pd.concat([df, parsed], axis=1)
    df["t_0_80_min"] = 60 * (df["soc1"] / df["c1"] + (0.8 - df["soc1"]).clip(lower=0) / df["c2"])
    return df
