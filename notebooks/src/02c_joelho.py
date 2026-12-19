# %% [markdown]
# # Fase 2c: o joelho
#
# As células do Severson perdem capacidade devagar por centenas de ciclos e depois despencam:
# é o "joelho". O modelo calibrado na Fase 2b cai de forma suave e não mostra isso. Aqui a
# pergunta é se o PyBaMM, com os mecanismos ligados entre si, consegue produzir um joelho, e
# por qual caminho.
#
# Hipótese (Attia et al. 2022, revisão sobre joelhos): o grafite vai perdendo material ativo;
# com menos material, a mesma corrente de carga fica concentrada em menos área; a densidade de
# corrente local sobe até o plating disparar, e o plating consome lítio cada vez mais rápido.
# No PyBaMM isso pede a perda de material ativo e o plating ligados juntos, com a mudança de
# porosidade do anodo (já ligada nas opções do projeto).
#
# Desenho: protocolo 5,4C(40%)-3,6C, célula do Severson, 1000 ciclos, variando a intensidade
# da perda de material ativo e do plating. Cada simulação guarda a perda por mecanismo.

# %%
import json
from itertools import product
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from degrada.io import severson_policies
from degrada.physics import SEVERSON_CELL, Scenario, simulate
from degrada.physics.parameters import CURRENT_LAM_KEY

cal = json.load(open("../results/fase2_calibracao_lfp.json"))
BETA0 = cal["escolhido"]["beta_lam_corrente"]
PL0 = 1e-9
N = 1000
sc = Scenario("joelho", "lfp", "fastcharge", 30, N, c1=5.4, soc1=0.4, c2=3.6, discharge_C=4.0)


def roda(args):
    import pybamm

    pybamm.set_logging_level("ERROR")
    f_lam, f_pl = args
    ov = {**SEVERSON_CELL, CURRENT_LAM_KEY: BETA0 * f_lam,
          "Lithium plating kinetic rate constant [m.s-1]": PL0 * f_pl}
    df = simulate(sc, mechanisms=("SEI", "plating", "LAM"), overrides=ov, nominal_capacity_Ah=1.1,
                  save_every=10_000)
    df["f_lam"], df["f_pl"] = f_lam, f_pl
    return df


grade = list(product([1, 3, 10], [1, 10]))
with Pool(4) as p:
    runs = pd.concat(p.map(roda, grade), ignore_index=True)
runs["cap_rel"] = runs.groupby(["f_lam", "f_pl"])["cycle_capacity_Ah"].transform(
    lambda s: s / s.iloc[1])
resumo = runs.groupby(["f_lam", "f_pl"]).agg(ciclos=("cycle", "max"), status=("status", "last"))
resumo["status"] = resumo["status"].str[:50]
resumo  # noqa: B018

# %% [markdown]
# ## Curvas e mecanismos

# %%
pol = severson_policies()
sev = pd.read_parquet("../data/processed/severson.parquet").query("qc_ok")
mesmas = pol.loc[pol["policy"] == "5.4C(40%)-3.6C", "cell_id"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for cid in mesmas:
    g = sev[sev["cell_id"] == cid].sort_values("cycle")
    axes[0].plot(g["cycle"], 100 * g["capacity_Ah"] / g["capacity_Ah"].iloc[1], color="0.6",
                 lw=1)
axes[0].plot([], [], color="0.6", label="células reais, mesmo protocolo")
for (fl, fp), g in runs.groupby(["f_lam", "f_pl"]):
    ls = "-" if fp == 1 else "--"
    axes[0].plot(g["cycle"], 100 * g["cap_rel"], ls, label=f"LAM x{fl}, plating x{fp}")
    lp = g["loss_plating_Ah"] * 1000
    axes[1].plot(g["cycle"], lp, ls)
    axes[2].plot(g["cycle"], g["LAM_ne_pct"], ls)
axes[0].set(ylim=(60, 102), xlabel="ciclo", ylabel="capacidade a 4C [%]")
axes[0].legend(fontsize=7)
axes[1].set(xlabel="ciclo", ylabel="lítio perdido para plating [mAh]")
axes[2].set(xlabel="ciclo", ylabel="perda de material ativo do grafite [%]")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Teste objetivo de joelho
#
# Uma curva tem joelho quando a queda acelera: a inclinação do fim é bem maior que a do
# começo. A razão abaixo compara a perda por ciclo nos últimos 20% da curva com a dos ciclos
# 50 a 250 (antes de 50 há efeitos de começo de vida). Curva suave tipo raiz dá razão abaixo
# de 1; reta dá 1; joelho dá bem mais que 1. Nas células reais, a mesma conta até o fim de vida.


# %%
def razao_aceleracao(c, y):
    c, y = np.asarray(c, float), np.asarray(y, float)
    ok = ~np.isnan(y)
    c, y = c[ok], y[ok]
    if c.max() < 300:
        return np.nan
    ini = (c >= 50) & (c <= 250)
    fim = c >= c.min() + 0.8 * (c.max() - c.min())
    a = -np.polyfit(c[ini], y[ini], 1)[0]
    b = -np.polyfit(c[fim], y[fim], 1)[0]
    return b / a if a > 0 else np.nan


tab = [{"curva": f"LAM x{fl}, plating x{fp}", "ciclos": int(g["cycle"].max()),
        "capacidade_final_%": 100 * g["cap_rel"].iloc[-1],
        "razão": razao_aceleracao(g["cycle"], g["cap_rel"])}
       for (fl, fp), g in runs.groupby(["f_lam", "f_pl"])]
reais = []
for cid in pol["cell_id"]:
    g = sev[sev["cell_id"] == cid].sort_values("cycle")
    if len(g) > 300:
        reais.append(razao_aceleracao(g["cycle"], g["capacity_Ah"] / g["capacity_Ah"].iloc[1]))
tab.append({"curva": f"células reais (mediana de {np.sum(~np.isnan(reais))})",
            "ciclos": np.nan, "capacidade_final_%": np.nan, "razão": np.nanmedian(reais)})
pd.DataFrame(tab).round(2)

# %% [markdown]
# ## O colapso da simulação mais forte, de perto

# %%
g = runs[(runs["f_lam"] == 10) & (runs["f_pl"] == 10)]
cols = ["cycle", "cap_rel", "LLI_pct", "LAM_ne_pct", "loss_plating_Ah", "loss_SEI_Ah"]
g.iloc[list(range(0, len(g), 150)) + list(range(len(g) - 12, len(g), 3))][cols].round(4)

# %% [markdown]
# ## Leitura
#
# - **As células reais têm joelho forte**: no fim da vida elas perdem capacidade, por ciclo,
#   umas 17 vezes mais rápido que entre os ciclos 50 e 250 (mediana de 122 células).
# - **O modelo não tem joelho de formato**: em todas as combinações a capacidade cai quase em
#   linha reta (razão entre 0,7 e 1,2). A perda de material ativo leva junto o lítio que está
#   dentro dele, então ela vira perda de capacidade desde o primeiro ciclo, em vez de ficar
#   escondida pela folga do grafite.
# - **Mas o mecanismo do joelho existe no modelo**: com perda de material ativo e plating 10
#   vezes mais fortes, depois de o grafite perder uns 37% do material, o plating dispara. O
#   lítio perdido para plating mais que dobra em 9 ciclos, a capacidade vai de 77% para 39% e o
#   protocolo deixa de ser cumprível. É exatamente a cadeia descrita na literatura (menos
#   material, mais corrente por área, plating em avalanche), só que tarde demais e depois de uma
#   queda reta, e não de uma fase plana.
# - **O que faltaria para reproduzir o joelho real**: um mecanismo que tire material do grafite
#   sem tirar lítio junto (material perdido já sem lítio, por exemplo isolado na descarga), para
#   a fase inicial ficar plana; e o modelo DFN em vez do SPMe, que resolve a corrente ao longo
#   da espessura do eletrodo, onde o plating começa perto do separador antes de a média mostrar
#   qualquer coisa. As duas coisas são mudanças no modelo físico, fora do alcance de calibrar
#   parâmetros.
