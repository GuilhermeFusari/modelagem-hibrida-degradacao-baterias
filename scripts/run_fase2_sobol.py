"""Sensibilidade de Sobol no cenário tipo Severson (LFP, 30 °C, carga rápida)."""

import sys

import pandas as pd

from degrada.physics.scenarios import Scenario
from degrada.physics.sensitivity import run_sobol

if __name__ == "__main__":
    n_base = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_cyc = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    sc = Scenario("sobol_severson", "lfp", "fastcharge", 30, n_cyc, c1=5.4, soc1=0.4, c2=3.6,
                  discharge_C=4.0)
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    table, X, y = run_sobol(sc, n_base=n_base, nominal_capacity_Ah=1.1, processes=procs)
    table.to_csv("results/fase2_sobol.csv", index=False)
    pd.DataFrame(X).assign(perda=y).to_parquet("results/fase2_sobol_amostras.parquet")
    print(table.to_string(index=False))
    print("falhas:", table.attrs["n_falhas"], "de", len(y))
