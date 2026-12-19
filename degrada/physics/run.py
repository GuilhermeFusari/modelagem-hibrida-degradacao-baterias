"""Rodar cenários no PyBaMM e guardar o resultado em disco (Fase 2).

Cada execução vira uma tabela por ciclo com capacidade, LLI, LAM e a perda de capacidade
atribuída a cada mecanismo. O resultado fica em ``results/cache/`` com o hash das entradas,
para não rodar duas vezes a mesma coisa.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pybamm

from degrada.physics.parameters import (
    CURRENT_LAM_KEY,
    MECHANISMS,
    apply_current_lam,
    degradation_options,
    lfp_prada,
    nmc_okane,
)
from degrada.physics.scenarios import Scenario, experiment

CACHE = Path(__file__).resolve().parents[2] / "results" / "cache"

SUMMARY_MAP = {
    "esoh_capacity_Ah": "Capacity [A.h]",
    "throughput_Ah": "Throughput capacity [A.h]",
    "time_h": "Time [h]",
    "LLI_pct": "Loss of lithium inventory [%]",
    "LAM_ne_pct": "Loss of active material in negative electrode [%]",
    "LAM_pe_pct": "Loss of active material in positive electrode [%]",
    "loss_SEI_Ah": "Loss of capacity to negative SEI [A.h]",
    "loss_SEI_cracks_Ah": "Loss of capacity to negative SEI on cracks [A.h]",
    "loss_plating_Ah": "Loss of capacity to negative lithium plating [A.h]",
}


def base_parameters(chemistry: str, nominal_capacity_Ah: float | None = None):
    return nmc_okane() if chemistry == "nmc" else lfp_prada(nominal_capacity_Ah)


# Grade de tensão da curva Q(V) na descarga, a mesma do Qdlin do Severson (3,5 V a 2,0 V).
QV_GRID = np.linspace(3.5, 2.0, 1000)


def _key(sc: Scenario, mechanisms, overrides, model, nominal, qv_cycles=()) -> str:
    d = {"sc": sc.as_dict(), "mech": sorted(mechanisms), "ov": overrides, "model": model,
         "nom": nominal, "pybamm": pybamm.__version__}
    if qv_cycles:
        d["qv"] = sorted(qv_cycles)
    blob = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _discharge_qv(cyc) -> np.ndarray | None:
    """Capacidade descarregada em função da tensão (grade ``QV_GRID``) no passo de descarga."""
    for st in cyc.steps:
        current = st["Current [A]"].entries
        if np.median(current) > 0:  # corrente positiva = descarga no PyBaMM
            q = st["Discharge capacity [A.h]"].entries
            v = st["Voltage [V]"].entries
            q = q - q[0]
            o = np.argsort(v)
            return np.interp(QV_GRID, v[o], q[o])
    return None


def simulate(sc: Scenario, mechanisms=MECHANISMS, overrides: dict | None = None,
             model: str = "SPMe", nominal_capacity_Ah: float | None = None,
             save_every: int = 10, use_cache: bool = True, qv_cycles=()) -> pd.DataFrame:
    """Simula o cenário e devolve uma linha por ciclo.

    ``cycle_capacity_Ah`` é a capacidade na corrente do próprio cenário (a 4C no Severson),
    tirada do Ah que passou no ciclo: carga e descarga completas, então metade do total. Bate
    com a capacidade medida na curva salva até a quarta casa. ``qv_cycles``: ciclos em que a
    curva Q(V) da descarga é guardada (em ``df.attrs["qv"]``, ciclo -> vetor em ``QV_GRID``).

    ``overrides``: parâmetros do PyBaMM a trocar (calibração, sensibilidade, surrogate). Se
    trouxer ``CURRENT_LAM_KEY``, a perda de material ativo passa a ser a proporcional à corrente.
    ``discharge_capacity_Ah`` (capacidade medida na descarga do próprio cenário) só é
    preenchida a cada ``save_every`` ciclos para poupar memória; ``esoh_capacity_Ah``
    (capacidade a baixa corrente pelo balanço de lítio) vem em todos os ciclos.
    """
    overrides = dict(overrides or {})
    key = _key(sc, mechanisms, overrides, model, nominal_capacity_Ah, qv_cycles)
    path = CACHE / f"{sc.name}_{key}.parquet"
    qv_path = path.with_suffix(".qv.npz")
    if use_cache and path.exists():
        df = pd.read_parquet(path)
        if qv_cycles and qv_path.exists():
            z = np.load(qv_path)
            df.attrs["qv"] = {int(k[1:]): z[k] for k in z.files}
        return df

    pv = base_parameters(sc.chemistry, nominal_capacity_Ah)
    lam = "current" if CURRENT_LAM_KEY in overrides else "stress"
    pv.update(apply_current_lam(pv, overrides))
    opts = degradation_options(sc.chemistry, mechanisms, lam=lam)
    m = getattr(pybamm.lithium_ion, model)(opts)
    sim = pybamm.Simulation(m, parameter_values=pv, experiment=experiment(sc),
                            solver=pybamm.IDAKLUSolver())
    t0 = time.time()
    n_total = len(sim.experiment.cycles)
    save = sorted(set(range(0, n_total, save_every)) | {n_total - 1}
                  | {c - 1 for c in qv_cycles if c <= n_total})
    status = "ok"
    try:
        sol = sim.solve(save_at_cycles=[c + 1 for c in save])
    except Exception as e:  # solver pode falhar no meio; guarda o que tiver
        sol = getattr(sim, "solution", None)
        status = f"falhou: {type(e).__name__}: {e}"[:200]
        if sol is None:
            raise
    summ = sol.summary_variables
    n = len(summ["Capacity [A.h]"])
    if status == "ok" and n < n_total:
        status = f"parou no ciclo {n} de {n_total} (protocolo inviável: a célula não chega ao limite)"
    df = pd.DataFrame({"cycle": np.arange(1, n + 1)})
    for col, var in SUMMARY_MAP.items():
        try:
            df[col] = np.asarray(summ[var])[:n]
        except KeyError:
            df[col] = np.nan
    dcap = np.full(n, np.nan)
    for i, cyc in enumerate(sol.cycles):
        if cyc is None or i >= n:
            continue
        try:
            q = cyc["Discharge capacity [A.h]"].entries
            dcap[i] = float(np.max(q) - np.min(q)) if sc.kind != "storage" else np.nan
        except Exception:
            pass
    df["discharge_capacity_Ah"] = dcap
    thr = df["throughput_Ah"].to_numpy()
    cc = np.diff(np.r_[0.0, thr]) / 2
    cc[0] = np.nan  # o primeiro ciclo começa da carga inicial, não de uma carga completa
    df["cycle_capacity_Ah"] = cc if sc.kind != "storage" else np.nan
    qv = {}
    for c in qv_cycles:
        if c - 1 < len(sol.cycles) and c <= n and sol.cycles[c - 1] is not None:
            curve = _discharge_qv(sol.cycles[c - 1])
            if curve is not None:
                qv[int(c)] = curve
    nominal = float(pv["Nominal cell capacity [A.h]"])
    df["nominal_capacity_Ah"] = nominal
    df["soh"] = df["esoh_capacity_Ah"] / df["esoh_capacity_Ah"].iloc[0]
    df["scenario"] = sc.name
    df["chemistry"] = sc.chemistry
    df["mechanisms"] = "+".join(m_ for m_ in MECHANISMS if m_ in set(mechanisms)) or "nenhum"
    df["status"] = status
    df["runtime_s"] = time.time() - t0
    if sc.kind == "storage":
        df["days"] = df["time_h"] / 24
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    if qv_cycles:
        np.savez_compressed(qv_path, **{f"c{k}": v for k, v in qv.items()})
        df.attrs["qv"] = qv
    return df


def mechanism_ablation(sc: Scenario, **kw) -> pd.DataFrame:
    """Liga os mecanismos um por vez (cumulativo: SEI, +plating, +rachadura, +LAM)."""
    out = []
    for i in range(len(MECHANISMS) + 1):
        out.append(simulate(sc, mechanisms=MECHANISMS[:i], **kw))
    return pd.concat(out, ignore_index=True)


def dominant_mechanism(df: pd.DataFrame) -> str:
    """Mecanismo com maior perda de capacidade no último ciclo (LAM entra pela perda %)."""
    last = df.iloc[-1]
    q0 = df["esoh_capacity_Ah"].iloc[0]
    contrib = {
        "SEI": last.get("loss_SEI_Ah", 0) or 0,
        "SEI nas rachaduras": last.get("loss_SEI_cracks_Ah", 0) or 0,
        "plating": last.get("loss_plating_Ah", 0) or 0,
        "LAM no anodo": (last.get("LAM_ne_pct", 0) or 0) / 100 * q0,
    }
    return max(contrib, key=lambda k: contrib[k])
