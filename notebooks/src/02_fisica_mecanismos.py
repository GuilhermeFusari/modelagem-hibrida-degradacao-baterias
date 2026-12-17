# %% [markdown]
# # Fase 2: contribuição de cada mecanismo de degradação
#
# Cada cenário foi simulado 5 vezes no PyBaMM (SPMe), ligando os mecanismos um por vez:
# nenhum, SEI, +plating, +rachadura (com SEI nas rachaduras), +perda de material ativo (LAM).
# Química NMC = conjunto OKane2022 (LG M50). Química LFP = Prada2013 com os parâmetros de
# degradação do grafite copiados do OKane2022, **ainda sem calibração**.
#
# Gerado por `scripts/run_fase2_mecanismos.py` (300 ciclos por cenário).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from degrada.physics import dominant_mechanism

df = pd.read_parquet("../results/fase2_mecanismos.parquet")
ordem = ["nenhum", "SEI", "SEI+plating", "SEI+plating+cracking", "SEI+plating+cracking+LAM"]
rotulo = {"nenhum": "nenhum", "SEI": "SEI", "SEI+plating": "+ plating",
          "SEI+plating+cracking": "+ rachadura", "SEI+plating+cracking+LAM": "+ LAM"}
res = df.groupby(["chemistry", "scenario", "mechanisms"]).agg(ciclos=("cycle", "max"))
print(res.unstack("mechanisms")["ciclos"][ordem].to_string())

# %% [markdown]
# ## Curvas de SOH por cenário, ligando um mecanismo de cada vez

# %%
for chem in ["nmc", "lfp"]:
    d = df[df["chemistry"] == chem]
    cen = sorted(d["scenario"].unique())
    fig, axes = plt.subplots(1, len(cen), figsize=(4 * len(cen), 3.6), sharey=True)
    for ax, sc in zip(axes, cen):
        for i, m in enumerate(ordem):
            x = d[(d["scenario"] == sc) & (d["mechanisms"] == m)]
            if len(x):
                xcol = "days" if sc.startswith("armazenamento") else "cycle"
                ax.plot(x[xcol], 100 * x["soh"], color=plt.cm.viridis(i / 4), label=rotulo[m])
        ax.set_title(sc, fontsize=10)
        ax.set_xlabel("dias" if sc.startswith("armazenamento") else "ciclo")
    axes[0].set_ylabel("SOH [%]")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"{chem.upper()}: efeito de cada mecanismo")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## Para onde foi a capacidade perdida (todos os mecanismos ligados)
#
# A perda por SEI, SEI nas rachaduras e plating vem direto do PyBaMM em Ah. A perda de
# material ativo do anodo vem em %, convertida em Ah pela capacidade inicial.

# %%
full = df[df["mechanisms"] == ordem[-1]]
linhas = []
for (chem, sc), x in full.groupby(["chemistry", "scenario"]):
    last, q0 = x.iloc[-1], x["esoh_capacity_Ah"].iloc[0]
    linhas.append({
        "química": chem, "cenário": sc, "ciclos": int(last["cycle"]),
        "SOH final [%]": round(100 * last["soh"], 2),
        "SEI [mAh]": 1000 * last["loss_SEI_Ah"],
        "SEI rachaduras [mAh]": 1000 * last["loss_SEI_cracks_Ah"],
        "plating [mAh]": 1000 * last["loss_plating_Ah"],
        "LAM anodo [%]": last["LAM_ne_pct"],
        "LLI [%]": last["LLI_pct"],
        "dominante": dominant_mechanism(x),
    })
tab = pd.DataFrame(linhas)
tab.round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
cols = ["SEI [mAh]", "SEI rachaduras [mAh]", "plating [mAh]"]
t = tab.set_index(tab["química"] + " | " + tab["cenário"])
bottom = np.zeros(len(t))
for c in cols:
    ax.barh(t.index, t[c], left=bottom, label=c.replace(" [mAh]", ""))
    bottom += t[c].to_numpy()
ax.set_xlabel("Capacidade perdida para reações paralelas [mAh]")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Leitura
#
# - **NMC, carga a 2C a 5 °C**: com plating ligado a célula para no primeiro ciclo. O lítio
#   metálico depositado consome cerca de 0,3 Ah numa carga só, e o protocolo deixa de ser
#   cumprível. É o "plating no frio" do plano, no extremo: na prática essa carga não se faz.
# - **NMC a 25 °C contra 45 °C**: a 45 °C a SEI perde mais (23 contra 14 mAh), mas o plating
#   cai pela metade, e o saldo em 300 ciclos é parecido. Calor acelera a SEI e alivia o plating.
# - **Armazenamento a 45 °C em SOC alto**: quase tudo vai para a SEI (inclusive nas rachaduras
#   já existentes), sem LAM, como esperado para célula parada.
# - **LFP sem calibrar**: a perda de material ativo do anodo domina (cerca de 25% em 300
#   ciclos). Os parâmetros de estresse vieram do grafite da LG M50, que tem partículas e curva
#   de tensão diferentes. O resultado (81,5% em 300 ciclos no protocolo do Severson) é rápido
#   demais para essas células, que duram de 150 a mais de 2000 ciclos.
#
# Os números do LFP aqui usam parâmetros de degradação de outra célula (LG M50) sem
# calibrar, então servem para ver o comportamento qualitativo (o que acelera com calor, com
# frio, com carga rápida), não para prever uma célula real. A calibração contra as células do
# Severson é o passo seguinte (notebook 02b).
