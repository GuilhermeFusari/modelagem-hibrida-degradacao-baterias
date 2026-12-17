"""Fase 2: liga os mecanismos um por vez em cada cenário padrão, para NMC e LFP.

Uso: python scripts/run_fase2_mecanismos.py [n_ciclos] [processos]
Os resultados ficam em results/cache/ (um parquet por simulação) e o resumo em
results/fase2_mecanismos.parquet.
"""

import sys
from multiprocessing import Pool

import pandas as pd
import pybamm

from degrada.physics import MECHANISMS, simulate, standard_scenarios


def job(args):
    sc, i = args
    pybamm.set_logging_level("ERROR")
    nominal = 1.1 if sc.kind == "fastcharge" else None
    try:
        return simulate(sc, mechanisms=MECHANISMS[:i], nominal_capacity_Ah=nominal, save_every=25)
    except Exception as e:  # registra e segue
        print("falhou", sc.name, MECHANISMS[:i], e, flush=True)
        return None


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    jobs = [(sc, i) for chem in ("lfp", "nmc") for sc in standard_scenarios(chem, n)
            for i in range(len(MECHANISMS) + 1)]
    print(len(jobs), "simulações", flush=True)
    with Pool(procs) as pool:
        out = []
        for k, df in enumerate(pool.imap_unordered(job, jobs)):
            if df is not None:
                out.append(df)
                print(k + 1, df["scenario"].iloc[0], df["chemistry"].iloc[0],
                      df["mechanisms"].iloc[0], f"{df['runtime_s'].iloc[0]:.0f}s",
                      df["status"].iloc[0][:60], flush=True)
    pd.concat(out, ignore_index=True).to_parquet("results/fase2_mecanismos.parquet")
    print("pronto", flush=True)
