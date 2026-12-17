"""Camada de serviço usada pela API e pela demo: previsão a partir do histórico e simulação
de cenários futuros."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from degrada import EOL_SOH, __version__
from degrada.empirical import extend_usage, fit_least_squares, predictive_band, prepare
from degrada.metrics import crossing_cycle

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REQUIRED = {"cycle", "capacity_Ah"}


def read_history(raw: bytes | str | pd.DataFrame, nominal_capacity_Ah: float | None = None,
                 temperature_C: float = 25.0) -> pd.DataFrame:
    """Lê o CSV do usuário e completa as colunas da tabela padrão.

    Colunas mínimas: ``cycle``, ``capacity_Ah``. Opcionais: ``temperature_C``, ``time_s``,
    ``ah_throughput``, ``nominal_capacity_Ah``, ``cell_id``.
    """
    df = raw if isinstance(raw, pd.DataFrame) else pd.read_csv(
        io.BytesIO(raw) if isinstance(raw, bytes) else io.StringIO(raw))
    df.columns = [c.strip() for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"faltam colunas no CSV: {sorted(missing)}")
    df = df.sort_values("cycle").reset_index(drop=True)
    if "nominal_capacity_Ah" not in df:
        df["nominal_capacity_Ah"] = nominal_capacity_Ah or float(df["capacity_Ah"].iloc[0])
    if "temperature_C" not in df:
        df["temperature_C"] = temperature_C
    if "ah_throughput" not in df:
        # sem corrente: estima Ah acumulado como ciclo x capacidade média (só descarga)
        df["ah_throughput"] = df["cycle"] * df["capacity_Ah"].expanding().mean()
    if "time_s" not in df:
        df["time_s"] = np.nan
    df["cell_id"] = df.get("cell_id", "usuario")
    df["dataset"] = "usuario"
    df["resistance_ohm"] = np.nan
    return df


def predict_from_history(df: pd.DataFrame, horizon_factor: float = 3.0,
                         threshold: float = EOL_SOH) -> dict:
    """SOH atual, RUL com intervalo de 95% e a curva prevista."""
    d = prepare(df)
    if len(d) < 5:
        raise ValueError("histórico curto demais: mande pelo menos 5 medições de capacidade")
    T_unique = d["T_K"].nunique()
    fixed = {"Ea": 35_000.0, "Eb": 30_000.0} if T_unique == 1 else None
    fit = fit_least_squares(d, fixed=fixed)
    last_cycle = float(d["cycle"].max())
    fut = extend_usage(d, n_future=int(max(last_cycle * horizon_factor, 500)))
    full = pd.concat([d, fut], ignore_index=True)
    band = predictive_band(fit, full)
    cyc = full["cycle"].to_numpy()
    eol_mid = crossing_cycle(cyc, band["mid"], threshold)
    eol_early = crossing_cycle(cyc, band["lo"], threshold)
    eol_late = crossing_cycle(cyc, band["hi"], threshold)
    soh_now = float(d["soh"].iloc[-1])
    hist_band = band.iloc[: len(d)]

    def rul(x):
        return None if np.isnan(x) else max(x - last_cycle, 0.0)

    curva = pd.DataFrame({"cycle": cyc, "soh_medido": full["soh"], "mid": band["mid"],
                          "lo": band["lo"], "hi": band["hi"]})
    stop = eol_late if not np.isnan(eol_late) else eol_mid
    if not np.isnan(stop):  # corta o gráfico um pouco depois do fim de vida
        curva = curva[curva["cycle"] <= max(stop * 1.15, last_cycle)]
    return {
        "soh_atual": soh_now,
        "soh_atual_modelo": {"mid": float(hist_band["mid"].iloc[-1]),
                             "lo": float(hist_band["lo"].iloc[-1]),
                             "hi": float(hist_band["hi"].iloc[-1])},
        "ciclo_atual": last_cycle,
        "rul_ciclos": {"mid": rul(eol_mid), "lo_95": rul(eol_early), "hi_95": rul(eol_late)},
        "fim_de_vida_soh": threshold,
        "mecanismo_dominante": None,
        "aviso_mecanismo": ("Só a capacidade não separa perda de lítio (LLI) de perda de "
                            "material ativo (LAM). Mande curvas de tensão para estimar o "
                            "mecanismo."),
        "parametros": {k: float(v) for k, v in fit.params.items()},
        "curva": curva,
        "rul_fora_do_horizonte": bool(np.isnan(eol_mid)),
    }


# ---------------------------------------------------------------- simulação de cenários
_SURROGATE = None


def load_surrogate():
    """Carrega o surrogate treinado (models/surrogate_lfp.pt), se existir."""
    global _SURROGATE
    if _SURROGATE is None:
        path = MODELS_DIR / "surrogate_lfp.pt"
        if path.exists():
            import torch
            _SURROGATE = torch.load(path, weights_only=False)
    return _SURROGATE


def simulate_scenario(temperature_C: float, charge_C: float, discharge_C: float,
                      dod: float = 1.0, n_cycles: int | None = None) -> dict:
    """Curva de SOH prevista com faixa (surrogate) ou, sem surrogate, uma simulação PyBaMM."""
    sur = load_surrogate()
    if sur is not None:
        from degrada.surrogate.generator import DEGRADATION
        x = [temperature_C, charge_C, discharge_C, dod] + [
            sur.calibrated.get(k, np.sqrt(r.lo * r.hi)) for k, r in DEGRADATION.items()]
        mean, sd = sur.model.predict(np.array([x], float))
        cyc = np.arange(1, mean.shape[1] + 1) * getattr(sur.model, "stride", 1)
        lo, hi = mean[0] - 1.96 * sd[0], mean[0] + 1.96 * sd[0]
        return {"fonte": "surrogate", "cycle": cyc.tolist(), "mid": mean[0].tolist(),
                "lo": lo.tolist(), "hi": hi.tolist()}
    from degrada.physics import Scenario, simulate
    n = n_cycles or 100
    df = simulate(Scenario("api", "lfp", "cycle", temperature_C, n, charge_C=charge_C,
                           discharge_C=discharge_C, dod=dod), save_every=10_000)
    return {"fonte": "pybamm (sem faixa: surrogate não treinado)",
            "cycle": df["cycle"].tolist(), "mid": df["soh"].tolist(),
            "lo": df["soh"].tolist(), "hi": df["soh"].tolist()}


def compare_scenarios(scenarios: list[dict]) -> list[dict]:
    """Perda de SOH no fim do horizonte de cada cenário, relativa ao primeiro."""
    out = []
    for sc in scenarios:
        r = simulate_scenario(**sc)
        out.append({"cenario": sc, "soh_final": r["mid"][-1], "ciclos": r["cycle"][-1],
                    "fonte": r["fonte"]})
    base = 1 - out[0]["soh_final"]
    for o in out:
        loss = 1 - o["soh_final"]
        o["perda_relativa_ao_primeiro"] = loss / base if base > 0 else None
    return out


def health() -> dict:
    import pybamm
    return {"status": "ok", "degrada": __version__, "pybamm": pybamm.__version__,
            "surrogate_carregado": load_surrogate() is not None}
