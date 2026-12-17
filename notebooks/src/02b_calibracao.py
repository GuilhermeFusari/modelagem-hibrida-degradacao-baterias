# %% [markdown]
# # Fase 2b: sensibilidade e calibração do LFP contra o Severson
#
# 1. **Sobol**: quais parâmetros de degradação mais mexem na perda de capacidade em 100 ciclos
#    do protocolo de carga rápida do Severson (5,4C até 40%, 3,6C até 80%, descarga a 4C, 30 °C).
# 2. **Calibração**: ajusta o parâmetro mais sensível para reproduzir a curva mediana das 41
#    células de **treino** do Severson. Nenhuma célula de teste entra aqui.
#
# Limite: o espelho dos dados não traz o protocolo de cada célula, então a simulação usa um
# protocolo representativo do estudo contra a mediana de células com protocolos variados.
# É um ajuste aproximado, documentado como tal.

# %%
import json

import matplotlib.pyplot as plt
import pandas as pd

from degrada.physics import Scenario, dominant_mechanism, simulate

sob = pd.read_csv("../results/fase2_sobol.csv")
sob["parâmetro"] = sob["parametro"].str.replace(r" \[.*\]", "", regex=True)
sob[["parâmetro", "S1", "ST", "ST_ic"]].round(3)

# %% [markdown]
# O índice total (ST) diz quanto da variação da perda some se aquele parâmetro for fixado.
# A amostra é pequena (64 simulações, parte delas com falha do solver), então as faixas são
# largas e só o ranking é confiável: a constante de perda de material ativo do anodo domina, com
# rachadura e plating bem atrás. A SEI quase não pesa em 100 ciclos de carga rápida.

# %%
alvo = pd.read_csv("../results/fase2_alvo_calibracao.csv")
cal = json.load(open("../results/fase2_calibracao_lfp.json"))
print(json.dumps(cal, indent=2))
sc = Scenario("calib_severson", "lfp", "fastcharge", 30, int(alvo["cycle"].max()),
              c1=5.4, soc1=0.4, c2=3.6, discharge_C=4.0)
sem = simulate(sc, nominal_capacity_Ah=1.1, save_every=10_000)
com = simulate(sc, overrides={cal["param"]: cal["value"]}, nominal_capacity_Ah=1.1,
               save_every=10_000)

# %%
sev = pd.read_parquet("../data/processed/severson.parquet").query("split == 'train' and qc_ok")
fig, ax = plt.subplots(figsize=(9, 4.5))
for _, g in list(sev.groupby("cell_id"))[:41]:
    ax.plot(g["cycle"], 100 * g["capacity_Ah"] / g["capacity_Ah"].iloc[1], color="0.85", lw=0.6)
ax.fill_between(alvo["cycle"], 100 * alvo["p10"], 100 * alvo["p90"], color="0.6", alpha=0.4,
                label="células de treino, faixa 10% a 90%")
ax.plot(alvo["cycle"], 100 * alvo["soh_rel"], "k", lw=2, label="mediana (alvo)")
for df, lab, cor in [(sem, "PyBaMM sem calibrar", "C3"), (com, "PyBaMM calibrado", "C0")]:
    rel = df["esoh_capacity_Ah"] / df["esoh_capacity_Ah"].iloc[1]
    ax.plot(df["cycle"], 100 * rel, color=cor, lw=2, label=lab)
ax.set(xlim=(0, alvo["cycle"].max() + 50), ylim=(75, 102), xlabel="ciclo",
       ylabel="capacidade relativa ao ciclo 2 [%]")
ax.legend(fontsize=8)
plt.show()

# %%
for nome, df in [("sem calibrar", sem), ("calibrado", com)]:
    last = df.iloc[-1]
    print(f"{nome}: LAM anodo {last['LAM_ne_pct']:.1f}%, LLI {last['LLI_pct']:.1f}%, "
          f"plating {1000 * last['loss_plating_Ah']:.1f} mAh, SEI {1000 * last['loss_SEI_Ah']:.1f} "
          f"mAh, dominante: {dominant_mechanism(df)}")

# %% [markdown]
# ## Leitura
#
# - Calibrar só a constante de perda de material ativo já tira o grosso do erro: o valor que
#   reproduz a mediana do Severson é 10 vezes menor que o da LG M50 (2,8e-8 contra 2,8e-7 por segundo).
# - O que o modelo **não** reproduz: o joelho. As células reais ficam quase planas por algumas
#   centenas de ciclos e depois caem de uma vez; o modelo cai de forma suave desde o começo.
#   No PyBaMM o joelho costuma vir do plating que dispara quando a porosidade do anodo cai
#   (O'Kane 2022). Calibrar o plating junto com o LAM, com PyBOP e o protocolo de cada célula, é
#   o próximo passo.
# - A curva mediana depois de uns 400 ciclos tem viés de sobrevivência: as células que já
#   morreram saem da conta. Por isso o alvo para onde menos da metade das células ainda vive.
