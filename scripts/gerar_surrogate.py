"""Gera o dataset do surrogate (Fase 3).

Uso: python scripts/gerar_surrogate.py N CICLOS SEMENTE PROCESSOS [MODO]
MODO: ``cycle`` (padrão, uso genérico) ou ``severson`` (célula e protocolo do Severson).
"""

import sys
from pathlib import Path

from degrada.surrogate.generator import generate

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    cyc = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    mode = sys.argv[5] if len(sys.argv) > 5 else "cycle"
    tag = "lfp" if mode == "cycle" else "severson"
    out = Path(f"results/surrogate/dataset_{tag}_n{n}_c{cyc}_s{seed}.npz")
    d = generate(n, cyc, "lfp", seed=seed, processes=int(sys.argv[4]) if len(sys.argv) > 4 else 3,
                 out=out, mode=mode)
    print(out, "ok:", int(d["ok"].sum()), "de", n, "hash", d["hash"])
