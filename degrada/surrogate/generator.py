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

from degrada.physics import Scenario, simulate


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


def sample_inputs(n: int, seed: int = 0) -> pd.DataFrame:
    u = qmc.LatinHypercube(d=len(INPUTS), seed=seed).random(n)
    ranges = {**USAGE, **DEGRADATION}
    return pd.DataFrame({k: ranges[k].scale(u[:, i]) for i, k in enumerate(INPUTS)})


def _run_one(args):
    row, chemistry, n_cycles = args
    pybamm.set_logging_level("ERROR")
    sc = Scenario(f"sur_{chemistry}", chemistry, "cycle", round(row["temperature_C"], 3),
                  n_cycles, charge_C=round(row["charge_C"], 3),
                  discharge_C=round(row["discharge_C"], 3), dod=round(row["dod"], 3))
    ov = {k: float(row[k]) for k in DEGRADATION}
    try:
        df = simulate(sc, overrides=ov, save_every=10_000)
    except Exception as e:
        return {"ok": False, "err": str(e)[:200]}
    soh = np.full(n_cycles, np.nan)
    k = min(len(df), n_cycles)
    soh[:k] = df["soh"].to_numpy()[:k]
    last = df.iloc[-1]
    return {"ok": k == n_cycles, "soh": soh, "n_done": k, "runtime_s": float(last["runtime_s"]),
            "LLI_pct": float(last["LLI_pct"]), "LAM_ne_pct": float(last["LAM_ne_pct"]),
            "loss_SEI_Ah": float(last["loss_SEI_Ah"]), "loss_plating_Ah": float(last["loss_plating_Ah"]),
            "loss_SEI_cracks_Ah": float(last["loss_SEI_cracks_Ah"])}


def generate(n: int, n_cycles: int = 150, chemistry: str = "lfp", seed: int = 0,
             processes: int = 3, out: Path | None = None) -> dict:
    """Roda ``n`` simulações e salva um .npz com entradas, curvas e hash do conjunto."""
    X = sample_inputs(n, seed)
    with Pool(processes) as pool:
        res = pool.map(_run_one, [(r, chemistry, n_cycles) for _, r in X.iterrows()],
                       chunksize=1)
    ok = np.array([r["ok"] for r in res])
    Y = np.stack([r["soh"] if "soh" in r else np.full(n_cycles, np.nan) for r in res])
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "soh"} for r in res])
    data = {"X": X.to_numpy(), "inputs": np.array(INPUTS), "Y": Y, "ok": ok,
            "meta": meta.to_json(), "chemistry": chemistry, "seed": seed,
            "pybamm": pybamm.__version__}
    h = hashlib.sha256(np.ascontiguousarray(np.nan_to_num(Y)).tobytes()
                       + X.to_numpy().tobytes()).hexdigest()[:12]
    data["hash"] = h
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
        (out.with_suffix(".json")).write_text(json.dumps(
            {"n": n, "n_ok": int(ok.sum()), "n_cycles": n_cycles, "chemistry": chemistry,
             "seed": seed, "pybamm": pybamm.__version__, "hash": h}, indent=2))
    return data


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = pd.read_json(io.StringIO(str(d["meta"])))
    return d
