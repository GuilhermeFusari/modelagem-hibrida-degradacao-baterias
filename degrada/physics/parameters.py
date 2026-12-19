"""Conjuntos de parâmetros e opções de degradação do PyBaMM.

- NMC: ``OKane2022`` (célula LG M50, NMC811/grafite; o conjunto modela só o grafite no anodo).
- LFP: ``Prada2013`` (LFP/grafite, 2,3 Ah) mais os parâmetros de degradação do ``OKane2022``
  do lado do grafite (SEI, plating, rachadura, LAM). O Prada2013 não traz nenhum deles.
"""

from __future__ import annotations

import pybamm

# Parâmetros do OKane2022 que fazem sentido copiar para outra célula de anodo de grafite.
_GENERIC_PREFIXES = (
    "SEI", "Initial SEI", "Initial plated", "Lithium plating", "Lithium metal",
    "Exchange-current density for plating", "Exchange-current density for stripping",
    "Dead lithium", "Typical plated", "Bulk solvent", "EC ", "Ratio of lithium moles",
    "Lithium interstitial", "Negative electrode",
)


def nmc_okane() -> pybamm.ParameterValues:
    return pybamm.ParameterValues("OKane2022")


def lfp_prada(nominal_capacity_Ah: float | None = None) -> pybamm.ParameterValues:
    """Prada2013 com degradação do lado do grafite copiada do OKane2022.

    ``nominal_capacity_Ah`` reescala a área do eletrodo (altura) para outra capacidade,
    por exemplo 1,1 Ah das células A123 APR18650M1A do Severson.
    """
    pv = pybamm.ParameterValues("Prada2013")
    ok = pybamm.ParameterValues("OKane2022")
    new = {}
    for k in ok.keys():
        if k in pv.keys():
            continue
        if k.startswith(_GENERIC_PREFIXES):
            new[k] = ok[k]
    # Lado positivo (LFP): sem mecânica nem LAM; preenche só o que as opções exigem.
    new.update({
        "Positive electrode LAM constant proportional term [s-1]": 0.0,
        "Positive electrode LAM constant exponential term": 2.0,
        "Positive electrode reaction-driven LAM factor [m3.mol-1]": 0.0,
    })
    pv.update(new)
    if nominal_capacity_Ah is not None:
        scale = nominal_capacity_Ah / pv["Nominal cell capacity [A.h]"]
        pv.update({
            "Electrode height [m]": pv["Electrode height [m]"] * scale,
            "Nominal cell capacity [A.h]": nominal_capacity_Ah,
        })
    return pv


# Célula do Severson (A123 APR18650M1A, 1,1 Ah). Com a difusividade do grafite do Prada2013
# (3e-15 m2/s) a célula simulada só entrega 0,54 Ah a 4C, porque a superfície das partículas de
# grafite esvazia antes do interior; as células reais entregam 1,07 Ah. O valor abaixo foi
# ajustado para a capacidade a 4C do ciclo 2 bater com a mediana medida (1,074 Ah) e fica
# dentro da faixa publicada para grafite (1e-14 a 1e-13 m2/s).
SEVERSON_NOMINAL_AH = 1.1
SEVERSON_CELL = {"Negative particle diffusivity [m2.s-1]": 1.06e-13}

# Perda de material ativo proporcional à corrente (opção "current-driven" do PyBaMM). Com o
# grafite rápido acima, a perda causada por tensão mecânica quase some (a tensão vem da
# diferença de concentração dentro da partícula), então a célula do Severson usa esta. O
# PyBaMM soma a função direto em d(fração de material)/dt com o sinal da corrente; aqui ela
# recebe o módulo, para só tirar material. O coeficiente entra nos overrides por esta chave
# (um número), e ``apply_current_lam`` troca pela função.
CURRENT_LAM_KEY = "Negative electrode current-driven LAM coefficient [m2.A-1.s-1]"


def apply_current_lam(pv: pybamm.ParameterValues, overrides: dict) -> dict:
    """Tira ``CURRENT_LAM_KEY`` de ``overrides`` e põe a função correspondente em ``pv``."""
    ov = dict(overrides)
    beta = ov.pop(CURRENT_LAM_KEY, None)
    if beta is not None:
        b = float(beta)
        pv.update({"Negative electrode current-driven LAM rate":
                   lambda i, T: -b * pybamm.sqrt(i ** 2 + 1e-6)})
    return ov


# Mecanismos ligáveis um a um (Fase 2, tarefa 2).
MECHANISMS = ("SEI", "plating", "cracking", "LAM")


def degradation_options(chemistry: str, mechanisms=MECHANISMS, lam: str = "stress") -> dict:
    """Opções do modelo PyBaMM para os mecanismos pedidos.

    chemistry: "nmc" ou "lfp". No LFP a mecânica e o LAM ficam só no grafite.
    lam: "stress" (padrão, ligada à tensão mecânica) ou "current" (proporcional à corrente,
    usada na célula do Severson; só no grafite).
    """
    mech = set(mechanisms)
    unknown = mech - set(MECHANISMS)
    if unknown:
        raise ValueError(f"mecanismos desconhecidos: {unknown}")
    opts: dict = {}
    if "SEI" in mech:
        opts["SEI"] = "solvent-diffusion limited"
        opts["SEI porosity change"] = "true"
    if "plating" in mech:
        opts["lithium plating"] = "partially reversible"
        opts["lithium plating porosity change"] = "true"
    pos_mech = "swelling only" if chemistry == "nmc" else "none"
    if "cracking" in mech:
        opts["particle mechanics"] = ("swelling and cracking", pos_mech)
        if "SEI" in mech:
            opts["SEI on cracks"] = "true"
    if "LAM" in mech and lam == "current":
        opts["loss of active material"] = ("current-driven", "none")
    elif "LAM" in mech:
        if "particle mechanics" not in opts:
            opts["particle mechanics"] = ("swelling only", pos_mech)
        opts["loss of active material"] = (
            ("stress-driven", "stress-driven") if chemistry == "nmc" else ("stress-driven", "none")
        )
    return opts


def voltage_limits(chemistry: str) -> tuple[float, float]:
    """(mínima, máxima) em V usadas nos cenários."""
    return (2.5, 4.2) if chemistry == "nmc" else (2.0, 3.6)
