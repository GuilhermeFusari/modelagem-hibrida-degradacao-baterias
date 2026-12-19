# %% [markdown]
# # Fase 2b: sensibilidade e calibração do LFP contra o Severson
#
# 1. **Sobol**: quais parâmetros de degradação mais mexem na perda de capacidade em 100 ciclos
#    do protocolo de carga rápida do Severson (5,4C até 40%, 3,6C até 80%, descarga a 4C, 30 °C).
# 2. **Calibração**: ajusta o parâmetro mais sensível para reproduzir a curva mediana das 41
#    células de **treino** do Severson. Nenhuma célula de teste entra aqui.
#
# A calibração usa um protocolo representativo do estudo contra a mediana de células com
# protocolos variados. É um ajuste aproximado, documentado como tal. O protocolo de cada célula
# só entra depois, no surrogate da Fase 3b e no híbrido da Fase 4c.
#
# Há duas versões da calibração neste notebook. A primeira comparava a capacidade a baixa
# corrente do modelo com a capacidade medida a 4C. A segunda corrige a célula para descarregar
# a 4C como a real e compara a mesma grandeza. A segunda é a que vale.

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
cal = json.load(open("../results/fase2_calibracao_lfp_v1.json"))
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
# ### Leitura da primeira versão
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

# %% [markdown]
# ## Segunda versão: a célula precisa descarregar a 4C
#
# A primeira versão tinha um problema escondido: ela comparava a capacidade **a baixa
# corrente** do modelo com a capacidade **medida a 4C**. Simulando a descarga a 4C de verdade,
# a célula do modelo entrega só 0,54 Ah, metade do 1,07 Ah das células reais.
#
# A causa é o grafite: com a difusividade do Prada2013 (3e-15 m²/s), o lítio não sai rápido
# do interior das partículas, a superfície esvazia e a tensão cai antes da hora (na simulação,
# superfície com 2% de lítio enquanto o interior ainda tem 43%). Mexer no LFP, no eletrólito
# ou na condutividade não muda nada. A difusividade que faz a capacidade a 4C do ciclo 2 bater
# com a mediana medida (1,074 Ah) é 1,06e-13 m²/s, dentro da faixa publicada para grafite.

# %%
import pybamm  # noqa: E402

from degrada.physics import SEVERSON_CELL  # noqa: E402
from degrada.physics.run import base_parameters  # noqa: E402

pybamm.set_logging_level("ERROR")


def cap_4c(dn):
    pv = base_parameters("lfp", 1.1)
    pv.update({"Negative particle diffusivity [m2.s-1]": dn})
    exp = pybamm.Experiment([("Charge at 0.5C until 3.6 V", "Hold at 3.6 V until C/50",
                              "Rest for 10 minutes", "Discharge at 4C until 2.0 V")],
                            temperature="30 oC")
    sol = pybamm.Simulation(pybamm.lithium_ion.SPMe(), parameter_values=pv, experiment=exp).solve()
    q = sol.cycles[0].steps[-1]["Discharge capacity [A.h]"].entries
    return q.max() - q.min()


dns = [3e-15, 1e-14, 3e-14, 1.06e-13, 3e-13]
print(pd.DataFrame({"difusividade do grafite [m2/s]": dns,
                    "capacidade a 4C [Ah]": [round(cap_4c(d), 3) for d in dns]}).to_string(index=False))
print("medida (mediana do ciclo 2 ao 10): 1.074 Ah")

# %% [markdown]
# ### O que muda com o grafite corrigido
#
# Com o lítio difundindo 35 vezes mais rápido, a diferença de concentração dentro da partícula
# quase some, e com ela a tensão mecânica. Como a perda de material ativo do OKane2022 é
# causada por tensão mecânica, ela também some: recalibrar essa constante com a célula
# corrigida não sai de RMSE 0,02 em quatro ordens de grandeza, e a rachadura não muda nada. O
# valor 10 vezes menor da primeira versão compensava um grafite lento demais.
#
# A célula do Severson passa a usar a perda de material ativo **proporcional à corrente**
# (opção do PyBaMM), calibrada junto com a SEI numa grade, comparando agora a capacidade a 4C
# (calculada por ciclo como metade do Ah que passou, conferida contra a curva salva).

# %%
grade = pd.read_csv("../results/fase2_calibracao_grade_v2.csv")
cal2 = json.load(open("../results/fase2_calibracao_lfp.json"))
print(grade.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(json.dumps(cal2["escolhido"], indent=2, ensure_ascii=False))

# %%
from degrada.physics.parameters import CURRENT_LAM_KEY  # noqa: E402

ov2 = {**SEVERSON_CELL, CURRENT_LAM_KEY: cal2["escolhido"]["beta_lam_corrente"],
       "SEI solvent diffusivity [m2.s-1]": cal2["escolhido"]["sei_difusividade"]}
v2 = simulate(sc, mechanisms=("SEI", "plating", "LAM"), overrides=ov2, nominal_capacity_Ah=1.1,
              save_every=10_000)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.fill_between(alvo["cycle"], 100 * alvo["p10"], 100 * alvo["p90"], color="0.6", alpha=0.4,
                label="células de treino, faixa 10% a 90%")
ax.plot(alvo["cycle"], 100 * alvo["soh_rel"], "k", lw=2, label="mediana (alvo)")
rel1 = com["esoh_capacity_Ah"] / com["esoh_capacity_Ah"].iloc[1]
ax.plot(com["cycle"], 100 * rel1, color="C0", lw=1.5, ls="--",
        label="versão 1 (capacidade a baixa corrente)")
rel2 = v2["cycle_capacity_Ah"] / v2["cycle_capacity_Ah"].iloc[1]
ax.plot(v2["cycle"], 100 * rel2, color="C2", lw=2, label="versão 2 (capacidade a 4C)")
ax.set(xlim=(0, alvo["cycle"].max() + 50), ylim=(85, 102), xlabel="ciclo",
       ylabel="capacidade relativa ao ciclo 2 [%]")
ax.legend(fontsize=8)
plt.show()
last = v2.iloc[-1]
print(f"versão 2: LAM anodo {last['LAM_ne_pct']:.1f}%, LLI {last['LLI_pct']:.1f}%, "
      f"plating {1000 * last['loss_plating_Ah']:.1f} mAh, SEI {1000 * last['loss_SEI_Ah']:.1f} mAh, "
      f"dominante: {dominant_mechanism(v2)}")

# %% [markdown]
# ### Leitura da segunda versão
#
# - O erro até o ciclo 420 fica em 0,009, um pouco melhor que a primeira versão, e agora
#   comparando a mesma grandeza. A SEI quase não pesa; quem dá a inclinação é a perda de
#   material ativo.
# - O joelho continua sem aparecer: a curva simulada cai quase em linha reta. O que acontece
#   com perdas mais fortes está na Fase 2c.
