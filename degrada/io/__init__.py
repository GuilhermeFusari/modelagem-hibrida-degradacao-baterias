"""Leitores de datasets publicos de envelhecimento para a tabela padrao.

Cada ``load_<nome>(raw_dir=None)`` devolve um ``pandas.DataFrame`` com as
colunas de :data:`STANDARD_COLUMNS` (nessa ordem) e, depois delas, colunas
extras especificas do dataset (todas tem ``qc_ok``). Os parquets prontos ficam
em ``data/processed/<nome>.parquet`` (gerados por ``scripts/download_<nome>.py``).
Proveniencia e peculiaridades: ``docs/data_sources.md``.

``ah_throughput`` e sempre SO DESCARGA (Ah acumulado descarregado).
"""

from ._common import STANDARD_COLUMNS
from .calce import load_calce
from .nasa import load_nasa
from .oxford import load_oxford
from .severson import load_severson, load_severson_qdlin, parse_policy, severson_policies

PROCESSED_FILES = {
    "nasa_pcoe": "nasa_pcoe.parquet",
    "oxford": "oxford.parquet",
    "severson": "severson.parquet",
    "calce_cs2": "calce_cs2.parquet",
}

__all__ = [
    "PROCESSED_FILES",
    "STANDARD_COLUMNS",
    "load_calce",
    "load_nasa",
    "load_oxford",
    "load_severson",
    "load_severson_qdlin",
    "parse_policy",
    "severson_policies",
]
