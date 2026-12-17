"""Baixa o Oxford Battery Degradation Dataset 1 (capacidade por caracterizacao).

O .mat original (Oxford_Battery_Degradation_Dataset_1.mat, 262 MB,
sha256 a8f0b928f4ea77d7ba98b97194b78cc77336f2338fee8b57573d043f0cf26781) so
esta em ora.ox.ac.uk e em repositorios GitHub via Git LFS, ambos inacessiveis
daqui. Baixamos duas extracoes publicas feitas a partir desse .mat (ambas
citam o sha256 acima) e o leitor confere uma contra a outra.

Uso:  python scripts/download_oxford.py [--no-process]
Gera data/raw/oxford/*.csv e data/processed/oxford.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _dl  # noqa: E402

SOURCES = {
    # capacidade 1C por (celula, ciclo) + temperatura da celula; 519 linhas
    "oxford_rpt_capacity.csv": (
        "https://raw.githubusercontent.com/giaminhh041223/Project_3/"
        "85086492d670b1a3e68c6a15caa544c53b250951/"
        "research/bess_evidence_validation/v3/data/oxford_rpt_capacity.csv",
        "0640fa1dcfea49e9fef30e280807f944e06f7d940559cd58d36499a55429aebb",
    ),
    # mesma capacidade + instante de cada caracterizacao; 518 linhas
    "oxford_capacity_checkups.csv": (
        "https://raw.githubusercontent.com/Simhaatt/sparse-checkup-capacity-forecasting/"
        "1bb891a9217065843db8c144a3e5d31ea3fcf713/"
        "data/processed/oxford/oxford_capacity_checkups.csv",
        "e30a5fe3fccd5930ae331899ae5751aabcdcb4fe19a0487d82c5bb39716ffaf9",
    ),
}
DEST = _dl.RAW / "oxford"


def main(argv: list[str]) -> None:
    for name, (url, digest) in SOURCES.items():
        _dl.fetch(url, DEST / name, digest)
    if "--no-process" in argv:
        return
    sys.path.insert(0, str(_dl.ROOT))
    from degrada.io.oxford import load_oxford

    df = load_oxford(DEST)
    out = _dl.ROOT / "data" / "processed" / "oxford.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{out.relative_to(_dl.ROOT)}: {len(df)} linhas, {df.cell_id.nunique()} celulas")


if __name__ == "__main__":
    main(sys.argv[1:])
