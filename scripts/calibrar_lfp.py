"""Calibra o LFP (Prada2013 + degradação do OKane2022 + difusividade do grafite da célula do
Severson) contra a curva mediana, medida a 4C, das células de TREINO do Severson. Uso: python scripts/calibrar_lfp.py [max_ciclo]"""

import json
import sys

import pandas as pd
import pybamm

from degrada.physics.calibration import calibrate_one, median_curve
from degrada.physics.parameters import SEVERSON_CELL, SEVERSON_NOMINAL_AH
from degrada.physics.scenarios import Scenario

if __name__ == "__main__":
    pybamm.set_logging_level("ERROR")
    max_cyc = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    sev = pd.read_parquet("data/processed/severson.parquet")
    train = sev[(sev["split"] == "train") & sev["qc_ok"]]
    target = median_curve(train, max_cyc)
    target = target[target["n_cells"] >= 0.5 * train["cell_id"].nunique()]
    target.to_csv("results/fase2_alvo_calibracao.csv", index=False)
    sc = Scenario("calib_severson", "lfp", "fastcharge", 30, int(target["cycle"].max()),
                  c1=5.4, soc1=0.4, c2=3.6, discharge_C=4.0)
    p = "Negative electrode LAM constant proportional term [s-1]"
    r = calibrate_one(sc, target, p, (-9.5, -6.0), base_overrides=SEVERSON_CELL,
                      nominal_capacity_Ah=SEVERSON_NOMINAL_AH)
    r["base_overrides"] = SEVERSON_CELL
    r["capacidade"] = "a 4C (Ah do ciclo / 2)"
    r.pop("history")
    r["target_cells"] = int(train["cell_id"].nunique())
    r["max_cycle"] = int(target["cycle"].max())
    json.dump(r, open("results/fase2_calibracao_lfp.json", "w"), indent=2)
    print(json.dumps(r, indent=2))
