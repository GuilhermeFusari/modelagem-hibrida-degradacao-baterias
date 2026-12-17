"""Cenários de uso como ``pybamm.Experiment`` (Fase 2, tarefa 3/4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pybamm

from degrada.physics.parameters import voltage_limits


@dataclass(frozen=True)
class Scenario:
    """Um cenário de uso repetido por ``n_cycles`` ciclos.

    kind:
      - "cycle": descarga a ``discharge_C`` + carga CC-CV a ``charge_C``
      - "fastcharge": carga em dois estágios estilo Severson (C1 até SOC1, C2 até 80%),
        depois 1C CC-CV, descarga a ``discharge_C``
      - "storage": repouso em SOC alto, ``rest_days`` por "ciclo", com uma carga de
        manutenção curta (o envelhecimento é quase todo de calendário)
    """

    name: str
    chemistry: str = "lfp"
    kind: str = "cycle"
    temperature_C: float = 25.0
    n_cycles: int = 100
    charge_C: float = 1.0
    discharge_C: float = 1.0
    c1: float = 5.4
    soc1: float = 0.4
    c2: float = 3.6
    rest_days: float = 7.0
    dod: float = 1.0
    extra: dict = field(default_factory=dict, compare=False)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d


def _cycle_steps(sc: Scenario) -> list:
    vmin, vmax = voltage_limits(sc.chemistry)
    if sc.kind == "cycle":
        if sc.dod >= 0.999:
            dis = f"Discharge at {sc.discharge_C}C until {vmin} V"
        else:
            dis = (f"Discharge at {sc.discharge_C}C for {60 * sc.dod / sc.discharge_C:.3f} minutes "
                   f"or until {vmin} V")
        return [dis, "Rest for 5 minutes",
                f"Charge at {sc.charge_C}C until {vmax} V", f"Hold at {vmax} V until C/50",
                "Rest for 5 minutes"]
    if sc.kind == "fastcharge":
        t1 = 60 * sc.soc1 / sc.c1
        t2 = 60 * max(0.8 - sc.soc1, 0.0) / sc.c2
        steps = [f"Charge at {sc.c1}C for {t1:.3f} minutes or until {vmax} V"]
        if t2 > 0:
            steps.append(f"Charge at {sc.c2}C for {t2:.3f} minutes or until {vmax} V")
        steps += [f"Charge at 1C until {vmax} V", f"Hold at {vmax} V until C/50",
                  "Rest for 1 minute", f"Discharge at {sc.discharge_C}C until {vmin} V",
                  "Rest for 1 minute"]
        return steps
    if sc.kind == "storage":
        hours = 24 * sc.rest_days
        return [f"Rest for {hours:.1f} hours", f"Charge at 0.5C until {vmax} V",
                f"Hold at {vmax} V until C/50"]
    raise ValueError(f"tipo de cenário desconhecido: {sc.kind}")


def experiment(sc: Scenario) -> pybamm.Experiment:
    vmin, vmax = voltage_limits(sc.chemistry)
    steps = _cycle_steps(sc)
    if sc.kind == "storage":
        start = [f"Charge at 0.5C until {vmax} V", f"Hold at {vmax} V until C/50"]
        return pybamm.Experiment([tuple(start)] + [tuple(steps)] * sc.n_cycles,
                                 temperature=f"{sc.temperature_C} oC")
    return pybamm.Experiment([tuple(steps)] * sc.n_cycles, temperature=f"{sc.temperature_C} oC")


def standard_scenarios(chemistry: str, n_cycles: int = 300) -> list[Scenario]:
    """Cenários da Fase 2: ciclagem a 25 e 45 °C, carga rápida no frio, armazenamento."""
    out = [
        Scenario("1C_25C", chemistry, "cycle", 25, n_cycles),
        Scenario("1C_45C", chemistry, "cycle", 45, n_cycles),
        Scenario("carga_rapida_5C", chemistry, "cycle", 5, n_cycles, charge_C=2.0),
        Scenario("armazenamento_SOC_alto_45C", chemistry, "storage", 45, max(n_cycles // 7, 10),
                 rest_days=7),
    ]
    if chemistry == "lfp":
        out.append(Scenario("severson_5.4C-40%-3.6C", "lfp", "fastcharge", 30, n_cycles,
                            c1=5.4, soc1=0.4, c2=3.6, discharge_C=4.0))
    return out
