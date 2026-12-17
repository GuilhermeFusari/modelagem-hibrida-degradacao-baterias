"""Modelo semi-empírico de perda de capacidade (Fase 1).

    perda = A·exp(-Ea/R·(1/T - 1/Tref))·t^z1  +  B·exp(-Eb/R·(1/T - 1/Tref))·EFC^z2
    SOH   = SOH0 - perda

- t em dias (envelhecimento parado, efeito da SEI, z1 perto de 0,5)
- EFC = ciclos equivalentes completos = Ah acumulado / capacidade nominal (desgaste por uso)
- Tref = 25 °C, para A e B terem escala legível
- SOH0 = SOH na primeira medição de cada célula (a célula nova já sai um pouco abaixo da nominal)

Com uma temperatura só (Oxford, toda a 40 °C) Ea e Eb não são identificáveis: ficam fixos
com valores da literatura e só afetam a leitura de A e B, não a previsão nessa temperatura.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

R = 8.314
TREF_K = 298.15
PARAMS = ("A", "Ea", "z1", "B", "Eb", "z2")

# Valores de partida e priors (J/mol para as energias). Faixas típicas da literatura:
# calendário 24 a 50 kJ/mol, ciclagem 20 a 40 kJ/mol (Wang et al. 2011 usa 31,5 kJ/mol).
DEFAULTS = {"A": 0.005, "Ea": 35_000.0, "z1": 0.5, "B": 0.0005, "Eb": 30_000.0, "z2": 1.0}
# Com uso constante, tempo e Ah crescem juntos e os dois termos trocam de papel. Fixar os
# expoentes na física (SEI em raiz do tempo, desgaste linear em Ah) resolve a ambiguidade.
PHYSICAL_EXPONENTS = {"z1": 0.5, "z2": 1.0}
PRIORS = {
    "log_A": (np.log(0.005), 2.0),
    "Ea": (35_000.0, 10_000.0),
    "z1": (0.5, 0.05),
    "log_B": (np.log(0.0005), 2.0),
    "Eb": (30_000.0, 10_000.0),
    "z2": (1.0, 0.15),
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Da tabela padrão para as colunas do modelo: soh, days, efc, T_K, soh0."""
    d = df.copy()
    d = d.dropna(subset=["capacity_Ah"]).sort_values(["cell_id", "cycle"])
    d["soh"] = d["capacity_Ah"] / d["nominal_capacity_Ah"]
    d["days"] = d["time_s"] / 86400.0 if "time_s" in d else np.nan
    if d["days"].isna().all():
        warnings.warn("sem tempo decorrido: o termo de calendário fica desligado (t = 0)",
                      stacklevel=2)
    d["days"] = d["days"].fillna(0.0)
    d["efc"] = d["ah_throughput"] / d["nominal_capacity_Ah"]
    d["T_K"] = d["temperature_C"] + 273.15
    first = d.groupby("cell_id")[["days", "efc", "soh"]].transform("first")
    # mede o envelhecimento a partir da primeira medição
    d["days"] = (d["days"] - first["days"]).clip(lower=0)
    d["efc"] = (d["efc"] - first["efc"]).clip(lower=0)
    d["soh0"] = first["soh"]
    return d.reset_index(drop=True)


def capacity_loss(p: dict, days, efc, T_K):
    arr_a = np.exp(-p["Ea"] / R * (1 / T_K - 1 / TREF_K))
    arr_b = np.exp(-p["Eb"] / R * (1 / T_K - 1 / TREF_K))
    days, efc = np.maximum(days, 0), np.maximum(efc, 0)
    return p["A"] * arr_a * days ** p["z1"] + p["B"] * arr_b * efc ** p["z2"]


def predict_soh(p: dict, d: pd.DataFrame) -> np.ndarray:
    return d["soh0"].to_numpy() - capacity_loss(p, d["days"].to_numpy(), d["efc"].to_numpy(),
                                                d["T_K"].to_numpy())


@dataclass
class FitResult:
    params: dict
    fixed: dict
    free: tuple
    cov: np.ndarray | None = None
    resid_sd: float = np.nan
    samples: pd.DataFrame | None = field(default=None, repr=False)  # só no bayesiano
    nu: float = 4.0

    def draws(self, n: int = 400, seed: int = 0) -> pd.DataFrame:
        """Amostras dos parâmetros: posterior (bayesiano) ou normal na escala log (LS)."""
        if self.samples is not None:
            idx = np.random.default_rng(seed).choice(len(self.samples), n, replace=True)
            return self.samples.iloc[idx].reset_index(drop=True)
        rng = np.random.default_rng(seed)
        x0 = _to_x(self.params, self.free)
        cov = self.cov if self.cov is not None else np.zeros((len(x0), len(x0)))
        xs = rng.multivariate_normal(x0, cov, size=n, check_valid="ignore")
        lo = np.array([_BOUNDS[k][0] for k in self.free])
        hi = np.array([_BOUNDS[k][1] for k in self.free])
        xs = np.clip(xs, lo, hi)  # amostras respeitam os mesmos limites do ajuste
        rows = [{**self.fixed, **_from_x(x, self.free)} for x in xs]
        df = pd.DataFrame(rows)
        df["sigma"] = self.resid_sd
        return df


_LOG = {"A", "B"}
_BOUNDS = {"A": (np.log(1e-8), np.log(1.0)), "B": (np.log(1e-9), np.log(1.0)),
           "Ea": (5e3, 120e3), "Eb": (5e3, 120e3), "z1": (0.2, 1.2), "z2": (0.2, 2.0)}


def _to_x(p, free):
    return np.array([np.log(p[k]) if k in _LOG else p[k] for k in free], float)


def _from_x(x, free):
    return {k: (float(np.exp(v)) if k in _LOG else float(v)) for k, v in zip(free, x)}


def fit_least_squares(d: pd.DataFrame, fixed: dict | None = None, x0: dict | None = None
                      ) -> FitResult:
    """Ajuste por mínimos quadrados (equivale ao curve_fit, com limites e escala log em A, B)."""
    fixed = dict(fixed or {})
    start = {**DEFAULTS, **(x0 or {})}
    free = tuple(k for k in PARAMS if k not in fixed)
    if (d["days"] == 0).all() and "A" not in fixed:
        fixed.update({"A": 0.0})
        free = tuple(k for k in free if k not in ("A", "Ea", "z1"))
        fixed.setdefault("Ea", DEFAULTS["Ea"])
        fixed.setdefault("z1", DEFAULTS["z1"])
    bounds_map = _BOUNDS
    lo = [bounds_map[k][0] for k in free]
    hi = [bounds_map[k][1] for k in free]
    y = d["soh"].to_numpy()

    def resid(x):
        return predict_soh({**fixed, **_from_x(x, free)}, d) - y

    x_start = np.clip(_to_x(start, free), np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    r = least_squares(resid, x_start, bounds=(lo, hi), x_scale="jac")
    dof = max(len(y) - len(free), 1)
    s2 = float(np.sum(r.fun ** 2) / dof)
    try:
        cov = np.linalg.pinv(r.jac.T @ r.jac) * s2
    except np.linalg.LinAlgError:
        cov = None
    return FitResult({**fixed, **_from_x(r.x, free)}, fixed, free, cov, float(np.sqrt(s2)))


def fit_bayes(d: pd.DataFrame, fixed: dict | None = None, draws: int = 800, tune: int = 1000,
              chains: int = 4, seed: int = 0, priors: dict | None = None,
              progressbar: bool = False) -> FitResult:
    """Versão bayesiana em PyMC: priors da literatura e ruído t de Student (robusto aos saltos
    de recuperação de capacidade). Devolve a posterior em ``samples``."""
    import pymc as pm

    fixed = dict(fixed or {})
    pri = {**PRIORS, **(priors or {})}
    calendar_on = not (d["days"] == 0).all() and fixed.get("A", 1) != 0
    days, efc, T = (d[c].to_numpy() for c in ("days", "efc", "T_K"))
    y, soh0 = d["soh"].to_numpy(), d["soh0"].to_numpy()
    with pm.Model():
        def par(name, dist):
            if name in fixed:
                return fixed[name]
            return dist()

        Eb = par("Eb", lambda: pm.TruncatedNormal("Eb", *pri["Eb"], lower=5e3))
        z2 = par("z2", lambda: pm.TruncatedNormal("z2", *pri["z2"], lower=0.1, upper=2.5))
        B = par("B", lambda: pm.Deterministic("B", pm.math.exp(pm.Normal("log_B", *pri["log_B"]))))
        loss = B * pm.math.exp(-Eb / R * (1 / T - 1 / TREF_K)) * efc ** z2
        if calendar_on:
            Ea = par("Ea", lambda: pm.TruncatedNormal("Ea", *pri["Ea"], lower=5e3))
            z1 = par("z1", lambda: pm.TruncatedNormal("z1", *pri["z1"], lower=0.1, upper=1.5))
            A = par("A", lambda: pm.Deterministic(
                "A", pm.math.exp(pm.Normal("log_A", *pri["log_A"]))))
            loss = loss + A * pm.math.exp(-Ea / R * (1 / T - 1 / TREF_K)) * days ** z1
        sigma = pm.HalfNormal("sigma", 0.02)
        pm.StudentT("obs", nu=4, mu=soh0 - loss, sigma=sigma, observed=y)
        idata = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed,
                          progressbar=progressbar, target_accept=0.95,
                          cores=min(chains, 4))
    post = idata.posterior
    cols = {}
    for k in PARAMS + ("sigma",):
        if k in post:
            cols[k] = post[k].values.reshape(-1)
    samples = pd.DataFrame(cols)
    for k in PARAMS:
        if k not in samples:
            samples[k] = fixed.get(k, 0.0 if k == "A" else DEFAULTS[k])
    params = samples[list(PARAMS)].median().to_dict()
    res = FitResult(params, fixed, tuple(k for k in PARAMS if k not in fixed),
                    samples=samples, resid_sd=float(samples["sigma"].median()))
    res.idata = idata
    return res


def predictive_band(fit: FitResult, d: pd.DataFrame, n: int = 400, q=(0.025, 0.5, 0.975),
                    noise: bool = True, seed: int = 0) -> pd.DataFrame:
    """Faixa de previsão do SOH (2,5%, 50%, 97,5%) somando incerteza dos parâmetros e ruído."""
    rng = np.random.default_rng(seed)
    dr = fit.draws(n, seed)
    sims = np.empty((n, len(d)))
    for i, row in dr.iterrows():
        sims[i] = predict_soh(row.to_dict(), d)
        if noise:
            sd = row.get("sigma", fit.resid_sd)
            sims[i] += sd * rng.standard_t(fit.nu, size=len(d))
    qs = np.nanquantile(sims, q, axis=0)
    return pd.DataFrame({"lo": qs[0], "mid": qs[1], "hi": qs[2]}, index=d.index)


def extend_usage(cell: pd.DataFrame, n_future: int, step: int | None = None) -> pd.DataFrame:
    """Prolonga o histórico de uma célula supondo o mesmo ritmo de uso (dias e EFC por ciclo)."""
    c = cell.sort_values("cycle")
    step = step or int(max(np.median(np.diff(c["cycle"])) if len(c) > 1 else 1, 1))
    k = np.polyfit(c["cycle"], c["efc"], 1)[0] if len(c) > 1 else 1.0
    kd = np.polyfit(c["cycle"], c["days"], 1)[0] if len(c) > 1 else 0.0
    last = c.iloc[-1]
    cyc = last["cycle"] + step * np.arange(1, n_future // step + 1)
    fut = pd.DataFrame({"cycle": cyc})
    fut["efc"] = last["efc"] + k * (cyc - last["cycle"])
    fut["days"] = last["days"] + kd * (cyc - last["cycle"])
    for col in ("T_K", "soh0", "cell_id", "nominal_capacity_Ah"):
        fut[col] = last[col]
    fut["soh"] = np.nan
    return fut
