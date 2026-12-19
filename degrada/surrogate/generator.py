"""Gerador de dados para o surrogate (Fase 3).

Sorteia condições de uso e parâmetros de degradação com Latin Hypercube, roda o PyBaMM
(cenário de ciclagem, química LFP por padrão) e guarda uma curva de SOH por amostra.
O conjunto de parâmetros entra como argumento (``chemistry``), então gerar NMC depois é só
trocar o argumento.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pybamm
from scipy.stats import qmc

from degrada.physics import MECHANISMS, Scenario, simulate
from degrada.physics.parameters import CURRENT_LAM_KEY


@dataclass(frozen=True)
class Range:
    lo: float
    hi: float
    log: bool = False

    def scale(self, u):
        if self.log:
            return 10 ** (np.log10(self.lo) + u * (np.log10(self.hi) - np.log10(self.lo)))
        return self.lo + u * (self.hi - self.lo)


# Condições de uso
USAGE = {
    "temperature_C": Range(5, 45),
    "charge_C": Range(0.3, 3.0),
    "discharge_C": Range(0.5, 4.0),
    "dod": Range(0.5, 1.0),
}
# Parâmetros de degradação: uma década para cada lado do valor de referência. A perda de
# material ativo fica centrada no valor calibrado contra o Severson na Fase 2 (2,8e-8 s-1, 10x
# abaixo do OKane2022); os demais, no OKane2022. Centrar no OKane2022 fazia 40% das simulações
# colapsarem (SOH abaixo de 10% em 150 ciclos), uma região sem sentido físico para essas células.
DEGRADATION = {
    "SEI solvent diffusivity [m2.s-1]": Range(2.5e-23, 2.5e-21, log=True),
    "Lithium plating kinetic rate constant [m.s-1]": Range(1e-10, 1e-8, log=True),
    "Negative electrode LAM constant proportional term [s-1]": Range(2.8e-9, 2.8e-7, log=True),
    "Negative electrode cracking rate": Range(3.9e-21, 3.9e-19, log=True),
}
INPUTS = list(USAGE) + list(DEGRADATION)

# Modo "severson": célula A123 de 1,1 Ah a 30 °C, carga rápida em dois estágios (C1 até
# ``soc1``, C2 até 80%, depois 1C com tensão constante) e descarga a 4C, cobrindo todos os
# protocolos do conjunto do Severson (C1 de 1 a 8C, troca entre 2% e 80%, C2 de 3 a 6C).
SEVERSON_USAGE = {
    "c1": Range(1.0, 8.0),
    "soc1": Range(0.02, 0.80),
    "c2": Range(3.0, 6.0),
}
# Faixas de degradação do modo "severson": uma década para cada lado do valor calibrado com a
# célula do Severson (capacidade a 4C, ver results/fase2_calibracao_lfp.json). A perda de
# material ativo é a proporcional à corrente; a rachadura sai porque, com o grafite rápido,
# não muda nada (testado numa grade de 12 combinações).
SEVERSON_DEGRADATION = {
    "SEI solvent diffusivity [m2.s-1]": Range(2.5e-23, 2.5e-21, log=True),
    "Lithium plating kinetic rate constant [m.s-1]": Range(1e-10, 1e-8, log=True),
    CURRENT_LAM_KEY: Range(3e-11, 3e-9, log=True),
}
SEVERSON_MECHANISMS = ("SEI", "plating", "LAM")
SEVERSON_INPUTS = list(SEVERSON_USAGE) + list(SEVERSON_DEGRADATION)
QV_CYCLES = (10, 100)


def spaces(mode: str = "cycle") -> tuple[dict, dict]:
    """(faixas de uso, faixas de degradação) de cada modo do gerador."""
    if mode == "severson":
        return SEVERSON_USAGE, SEVERSON_DEGRADATION
    return USAGE, DEGRADATION


def sample_inputs(n: int, seed: int = 0, mode: str = "cycle") -> pd.DataFrame:
    usage, degr = spaces(mode)
    ranges = {**usage, **degr}
    names = list(ranges)
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    return pd.DataFrame({k: ranges[k].scale(u[:, i]) for i, k in enumerate(names)})


def _run_one(args):
    row, chemistry, n_cycles, mode = args
    pybamm.set_logging_level("ERROR")
    _, degr = spaces(mode)
    ov = {k: float(row[k]) for k in degr}
    qv_cycles, nominal = (), None
    if mode == "severson":
        from degrada.physics.parameters import SEVERSON_CELL, SEVERSON_NOMINAL_AH

        sc = Scenario("sur_severson", "lfp", "fastcharge", 30.0, n_cycles,
                      c1=round(row["c1"], 3), soc1=round(row["soc1"], 3), c2=round(row["c2"], 3),
                      discharge_C=4.0)
        ov.update(SEVERSON_CELL)
        qv_cycles, nominal = tuple(c for c in QV_CYCLES if c <= n_cycles), SEVERSON_NOMINAL_AH
    else:
        sc = Scenario(f"sur_{chemistry}", chemistry, "cycle", round(row["temperature_C"], 3),
                      n_cycles, charge_C=round(row["charge_C"], 3),
                      discharge_C=round(row["discharge_C"], 3), dod=round(row["dod"], 3))
    mech = SEVERSON_MECHANISMS if mode == "severson" else MECHANISMS
    try:
        df = simulate(sc, mechanisms=mech, overrides=ov, save_every=10_000,
                      nominal_capacity_Ah=nominal, qv_cycles=qv_cycles)
    except Exception as e:
        return {"ok": False, "err": str(e)[:200]}
    soh = np.full(n_cycles, np.nan)
    k = min(len(df), n_cycles)
    if mode == "severson":
        # capacidade a 4C relativa ao ciclo 2 (o ciclo 1 parte da carga inicial)
        cap = df["cycle_capacity_Ah"].to_numpy()
        soh[:k] = cap[:k] / cap[1]
        soh[0] = 1.0 if k else np.nan
    else:
        soh[:k] = df["soh"].to_numpy()[:k]
    last = df.iloc[-1]
    extra = {}
    if mode == "severson":
        qv = df.attrs.get("qv", {})
        nan = np.full(1000, np.nan)
        extra = {"qv10": qv.get(10, nan), "qv100": qv.get(100, nan),
                 "cap2_Ah": float(df["cycle_capacity_Ah"].iloc[1]) if k > 1 else np.nan}
    return {"ok": k == n_cycles, "soh": soh, "n_done": k, "runtime_s": float(last["runtime_s"]),
            **extra,
            "LLI_pct": float(last["LLI_pct"]), "LAM_ne_pct": float(last["LAM_ne_pct"]),
            "loss_SEI_Ah": float(last["loss_SEI_Ah"]), "loss_plating_Ah": float(last["loss_plating_Ah"]),
            "loss_SEI_cracks_Ah": float(last["loss_SEI_cracks_Ah"])}


def generate(n: int, n_cycles: int = 150, chemistry: str = "lfp", seed: int = 0,
             processes: int = 3, out: Path | None = None, mode: str = "cycle") -> dict:
    """Roda ``n`` simulações e salva um .npz com entradas, curvas e hash do conjunto.

    ``mode="severson"`` usa a célula e o protocolo do Severson e guarda também as curvas Q(V)
    da descarga nos ciclos 10 e 100 (``QV10``, ``QV100``, grade de 3,5 V a 2,0 V).
    """
    X = sample_inputs(n, seed, mode)
    with Pool(processes) as pool:
        res = pool.map(_run_one, [(r, chemistry, n_cycles, mode) for _, r in X.iterrows()],
                       chunksize=1)
    ok = np.array([r["ok"] for r in res])
    Y = np.stack([r["soh"] if "soh" in r else np.full(n_cycles, np.nan) for r in res])
    curves = ("soh", "qv10", "qv100")
    meta = pd.DataFrame([{k: v for k, v in r.items() if k not in curves} for r in res])
    data = {"X": X.to_numpy(), "inputs": np.array(list(X.columns)), "Y": Y, "ok": ok,
            "meta": meta.to_json(), "chemistry": chemistry, "seed": seed,
            "pybamm": pybamm.__version__, "mode": mode}
    if mode == "severson":
        nan = np.full(1000, np.nan)
        data["QV10"] = np.stack([r.get("qv10", nan) for r in res])
        data["QV100"] = np.stack([r.get("qv100", nan) for r in res])
    h = hashlib.sha256(np.ascontiguousarray(np.nan_to_num(Y)).tobytes()
                       + X.to_numpy().tobytes()).hexdigest()[:12]
    data["hash"] = h
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
        (out.with_suffix(".json")).write_text(json.dumps(
            {"n": n, "n_ok": int(ok.sum()), "n_cycles": n_cycles, "chemistry": chemistry,
             "mode": mode,
             "seed": seed, "pybamm": pybamm.__version__, "hash": h}, indent=2))
    return data


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = pd.read_json(io.StringIO(str(d["meta"])))
    return d
