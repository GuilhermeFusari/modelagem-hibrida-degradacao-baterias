"""Surrogate neural do PyBaMM (Fase 3). Importar ``models`` exige o extra ``surrogate`` (torch)."""

from degrada.surrogate.generator import DEGRADATION, INPUTS, USAGE, generate, load, sample_inputs

__all__ = ["DEGRADATION", "INPUTS", "USAGE", "generate", "load", "sample_inputs"]
