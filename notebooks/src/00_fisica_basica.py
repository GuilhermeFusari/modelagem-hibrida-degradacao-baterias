# %% [markdown]
# # Fase 0: física básica no PyBaMM
#
# Objetivo: rodar uma carga e descarga com SPM e DFN, ver a diferença entre os dois e
# ver o envelhecimento por SEI a 25 °C e a 45 °C.
#
# - **SPM** trata cada eletrodo como uma única partícula. É rápido.
# - **DFN** resolve o eletrodo inteiro, partícula por partícula ao longo da espessura. É mais fiel,
#   principalmente em corrente alta.
# - **SPMe** fica no meio: SPM mais a dinâmica do eletrólito. É o que o projeto usa nas fases 2 e 3.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pybamm

pybamm.set_logging_level("ERROR")
print("PyBaMM", pybamm.__version__)

# %% [markdown]
# ## 1. Uma descarga a 1C e a 3C com SPM e DFN (célula LG M50, conjunto OKane2022)

# %%
pv = pybamm.ParameterValues("OKane2022")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
tempos = {}
for ax, T in zip(axes, [25, 45]):
    for name, style in [("SPM", "--"), ("DFN", "-")]:
        for crate, color in [(1, "C0"), (3, "C3")]:
            model = getattr(pybamm.lithium_ion, name)()
            exp = pybamm.Experiment([f"Discharge at {crate}C until 2.5 V"], temperature=f"{T} oC")
            t = time.time()
            sol = pybamm.Simulation(model, parameter_values=pv, experiment=exp).solve()
            tempos[(name, crate, T)] = time.time() - t
            ax.plot(sol["Discharge capacity [A.h]"].entries, sol["Voltage [V]"].entries,
                    style, color=color, label=f"{name} {crate}C")
    ax.set_title(f"{T} °C")
    ax.set_xlabel("Capacidade descarregada [Ah]")
axes[0].set_ylabel("Tensão [V]")
axes[0].legend()
plt.tight_layout()
plt.show()
print({f"{k[0]} {k[1]}C {k[2]}°C": f"{v:.2f} s" for k, v in tempos.items()})

# %% [markdown]
# A 1C o SPM e o DFN quase coincidem. A 3C o SPM superestima a capacidade, porque ignora que
# o eletrólito e as partículas perto do separador trabalham mais que as do fundo do eletrodo.
# A 45 °C a curva fica mais alta e mais longa: tudo anda mais rápido (difusão, reação), então a
# célula perde menos tensão com a mesma corrente.

# %% [markdown]
# ## 2. Envelhecimento por SEI: 25 °C contra 45 °C
#
# Só o mecanismo de SEI ligado (crescimento limitado pela difusão do solvente), 300 ciclos a 1C.

# %%
from degrada.physics import Scenario, simulate  # noqa: E402

res = {}
for T in [25, 45]:
    sc = Scenario(f"fase0_SEI_{T}C", "nmc", "cycle", T, 300)
    res[T] = simulate(sc, mechanisms=("SEI",), save_every=50)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for T, df in res.items():
    axes[0].plot(df["cycle"], 100 * df["soh"], label=f"{T} °C")
    axes[1].plot(df["time_h"] / 24, df["loss_SEI_Ah"] * 1000, label=f"{T} °C")
axes[0].set(xlabel="Ciclo", ylabel="SOH [%]", title="Capacidade relativa")
axes[1].set(xlabel="Tempo [dias]", ylabel="Capacidade perdida para a SEI [mAh]",
            title="Perda para a SEI")
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Por que a SEI cresce com a raiz do tempo
#
# A SEI é uma "crosta" na superfície do grafite. Para ela crescer, o solvente precisa atravessar
# a crosta que já existe até chegar ao grafite. Quanto mais grossa a crosta, mais devagar o
# solvente passa. Crescimento que freia na proporção da própria espessura dá
# espessura ∝ √t (como uma poça que congela de cima para baixo).
#
# Se a perda for proporcional a t^z, num gráfico log-log a inclinação é z. Para SEI pura em
# repouso, z ≈ 0,5. Comparamos ciclagem (acima) com a célula parada a 100% de SOC.

# %%
sto = {T: simulate(Scenario(f"fase0_SEI_parada_{T}C", "nmc", "storage", T, 40, rest_days=7),
                   mechanisms=("SEI",)) for T in [25, 45]}


def expoente(df):
    d = df[df["loss_SEI_Ah"] > 0]
    d = d.iloc[len(d) // 5:]  # descarta o começo, onde a SEI inicial ainda domina
    return np.polyfit(np.log(d["time_h"]), np.log(d["loss_SEI_Ah"]), 1)[0]


for T in [25, 45]:
    print(f"{T} °C: z ciclando = {expoente(res[T]):.2f} | z parada = {expoente(sto[T]):.2f}")

# %% [markdown]
# Parada, a SEI fica perto de z = 0,5. Ciclando, o expoente sobe: a cada carga o grafite fica
# num potencial mais baixo, onde o solvente reage mais, e a partícula incha e desincha. Por isso
# o modelo empírico da Fase 1 separa um termo de calendário (z1 perto de 0,5) de um termo de
# ciclagem (em Ah).

# %% [markdown]
# ## 4. Por que o calor acelera tudo
#
# Cada reação e cada difusão segue Arrhenius: taxa ∝ exp(−Ea / RT). Subir de 25 °C para 45 °C
# multiplica a taxa por exp(Ea/R · (1/298 − 1/318)). A difusividade do solvente na SEI do
# OKane2022 usa a energia de ativação da SEI; a razão abaixo mostra o tamanho do efeito.

# %%
Ea = pv["SEI growth activation energy [J.mol-1]"]
R = 8.314
fator = np.exp(Ea / R * (1 / 298.15 - 1 / 318.15))
print(f"Ea = {Ea / 1000:.1f} kJ/mol -> a 45 °C a taxa é {fator:.1f}x a de 25 °C")
perda = {T: res[T]["loss_SEI_Ah"].iloc[-1] for T in res}
print(f"Perda para a SEI após 300 ciclos: 25 °C = {perda[25]*1000:.1f} mAh, "
      f"45 °C = {perda[45]*1000:.1f} mAh (razão {perda[45]/perda[25]:.1f}x)")
print(f"Raiz do fator de Arrhenius: {np.sqrt(fator):.1f}x")

# %% [markdown]
# A taxa sobe 2,6 vezes, mas a perda só sobe uns 1,6 vez. Não é contradição: como a SEI cresce
# com √(D·t), multiplicar a difusividade D por 2,6 multiplica a espessura por √2,6 ≈ 1,6.
# O calor acelera tudo, mas a crosta que se forma freia o próprio crescimento.
