# %% [markdown]
# # Fase 3: surrogate neural do PyBaMM
#
# Uma rede que responde em milissegundos o que o PyBaMM leva dezenas de segundos para calcular.
#
# - **Dados**: simulações LFP (SPMe, todos os mecanismos), sorteadas por Latin Hypercube em
#   8 entradas: temperatura, C-rate de carga e de descarga, profundidade de descarga e 4
#   parâmetros de degradação (SEI, plating, perda de material ativo, rachadura), uma década
#   para cada lado do OKane2022. Saída: curva de SOH em 150 ciclos.
# - **Modelos**: MLP que prevê os coeficientes de PCA da curva, e GRU que avança ciclo a
#   ciclo. Cada um é um ensemble de 5 redes; a dispersão entre elas vira a faixa.
# - **Teste honesto**: treino e teste separados por região do espaço de entradas (as amostras
#   mais quentes e com carga mais rápida ficam só no teste), não por sorteio.

# %%
import glob
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from degrada.metrics import coverage, rmse
from degrada.results import record
from degrada.surrogate import INPUTS, load
from degrada.surrogate.models import GRUEnsemble, PCAMLPEnsemble, SurrogateBundle

torch.set_num_threads(4)
path = sorted(glob.glob("../results/surrogate/dataset_lfp_*.npz"))[-1]
D = load(path)
meta = json.load(open(path.replace(".npz", ".json")))
print(meta)
X, Y, ok = D["X"], D["Y"], D["ok"].astype(bool)
print(f"simulações completas: {ok.sum()} de {len(ok)}")
falhas = pd.DataFrame(X[~ok], columns=INPUTS)
falhas.describe().loc[["mean", "min", "max"]].round(3)

# %% [markdown]
# As simulações que não completam os 150 ciclos são, em geral, as de carga rápida no frio: o
# plating consome tanto lítio que o protocolo deixa de ser cumprível (o mesmo efeito visto na
# Fase 2). Elas ficam fora do treino; a API avisa que essa região não é coberta.

# %%
X, Y = X[ok], Y[ok]
T = pd.DataFrame(X, columns=INPUTS)
fora = (T["temperature_C"] > 38) & (T["charge_C"] > 2.0)
fora |= T["temperature_C"] > 42
fora = fora.to_numpy()
Xtr, Ytr, Xte, Yte = X[~fora], Y[~fora], X[fora], Y[fora]
print(f"treino {len(Xtr)}, teste fora da região de treino {len(Xte)}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].scatter(T["temperature_C"], T["charge_C"], c=np.where(fora, "C3", "C0"), s=8)
ax[0].set(xlabel="temperatura [°C]", ylabel="carga [C]", title="treino (azul) e teste (vermelho)")
for y in Y[:60]:
    ax[1].plot(np.arange(1, len(y) + 1), 100 * y, lw=0.6, alpha=0.6)
ax[1].set(xlabel="ciclo", ylabel="SOH [%]", title="60 curvas do PyBaMM")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Curva de aprendizado do MLP: quantas simulações bastam?

# %%
rng = np.random.default_rng(0)
idx = rng.permutation(len(Xtr))
curva = []
for n in [50, 100, 200, int(0.8 * len(Xtr)), len(Xtr)]:
    m = PCAMLPEnsemble(n_members=3, epochs=600).fit(Xtr[idx[:n]], Ytr[idx[:n]])
    mu, _ = m.predict(Xte)
    curva.append({"n_treino": n, "rmse_soh_teste": rmse(Yte, mu)})
curva = pd.DataFrame(curva)
print(curva.round(5).to_string(index=False))

# %% [markdown]
# ## Os dois modelos completos (ensemble de 5) e a faixa calibrada
#
# A dispersão entre as 5 redes, sozinha, é estreita demais: as redes erram juntas. Por isso
# parte das simulações de treino fica de fora do ajuste e serve só para calibrar a faixa
# (conformal split): mede-se o erro de cada ponto dividido pela dispersão do ensemble, e o
# quantil de 95% desse quociente vira o fator ``k`` da faixa. A dispersão ganha uma folga de
# 0,1 ponto de SOH para a faixa nunca ter largura zero.
#
# As simulações de calibração são as da **borda** da região de treino (as mais quentes e com
# carga mais rápida que ainda estão no treino). Assim a calibração imita o uso real: prever um
# pouco além do que a rede viu. Calibrar com amostras sorteadas no meio do treino foi testado
# e falhou: dentro da região a rede erra menos, o fator sai baixo e a cobertura fora da região
# ficou em 87%.

# %%
Ttr = T[~fora]
cal = (((Ttr["temperature_C"] > 33) & (Ttr["charge_C"] > 1.6)) | (Ttr["temperature_C"] > 37)).to_numpy()
Xfit, Yfit, Xcal, Ycal = Xtr[~cal], Ytr[~cal], Xtr[cal], Ytr[cal]
t0 = time.time()
mlp = PCAMLPEnsemble(n_members=5, epochs=800).fit(Xfit, Yfit).calibrate(Xcal, Ycal)
t_mlp = time.time() - t0
t0 = time.time()
gru = GRUEnsemble(n_members=5, epochs=120).fit(Xfit, Yfit).calibrate(Xcal, Ycal)
t_gru = time.time() - t0
print(f"ajuste {len(Xfit)}, calibração {len(Xcal)}")
print(f"treino: MLP {t_mlp:.0f} s, GRU {t_gru:.0f} s; PCA explica {100 * mlp.pca.explained:.3f}%")
print(f"fator da faixa: MLP k={mlp.k_band:.2f}, GRU k={gru.k_band:.2f}")

res = []
for nome, m, step in [("MLP+PCA", mlp, 1), ("GRU", gru, gru.stride)]:
    for conj, Xs, Ys in [("treino", Xfit, Yfit), ("teste fora da região", Xte, Yte)]:
        mu, sd = m.predict(Xs)
        _, lo, hi = m.predict_band(Xs)
        Yc = Ys[:, step - 1::step] if step > 1 else Ys
        res.append({"modelo": nome, "conjunto": conj, "rmse_soh": rmse(Yc, mu),
                    "erro_soh_final_max": float(np.max(np.abs(Yc[:, -1] - mu[:, -1]))),
                    "cobertura_±1,96dp": coverage(Yc, mu - 1.96 * sd, mu + 1.96 * sd),
                    "cobertura_conformal": coverage(Yc, lo, hi),
                    "largura_media": float(np.mean(hi - lo))})
res = pd.DataFrame(res)
res.round(5)

# %% [markdown]
# ## Velocidade

# %%
runtime_pybamm = D["meta"]["runtime_s"].dropna()
x1 = Xte[:1]
for _ in range(3):
    mlp.predict(x1)
t0 = time.perf_counter()
for _ in range(200):
    mlp.predict(x1)
t_mlp_pred = (time.perf_counter() - t0) / 200
t0 = time.perf_counter()
mu_all, _ = mlp.predict(Xte)
t_lote = (time.perf_counter() - t0) / len(Xte)
print(f"PyBaMM: mediana {runtime_pybamm.median():.1f} s por curva de 150 ciclos")
print(f"MLP (ensemble de 5): {1000 * t_mlp_pred:.2f} ms por curva; em lote {1e3 * t_lote:.3f} ms")
print(f"ganho: {runtime_pybamm.median() / t_mlp_pred:,.0f}x (uma curva), "
      f"{runtime_pybamm.median() / t_lote:,.0f}x (em lote)")

# %%
fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
mu, lo, hi = mlp.predict_band(Xte)
mg, sg = gru.predict(Xte)
cyc = np.arange(1, Yte.shape[1] + 1)
cg = np.arange(gru.stride, Yte.shape[1] + 1, gru.stride)
pior = np.argsort(np.abs(Yte[:, -1] - mu[:, -1]))
for ax, i in zip(axes.flat, np.r_[pior[:4], pior[-4:]]):
    ax.plot(cyc, 100 * Yte[i], "k", lw=2, label="PyBaMM")
    ax.fill_between(cyc, 100 * lo[i], 100 * hi[i], alpha=0.3)
    ax.plot(cyc, 100 * mu[i], label="MLP+PCA")
    ax.plot(cg, 100 * mg[i], "--", label="GRU")
    t = T[fora].iloc[i]
    ax.set_title(f"{t.temperature_C:.0f} °C, carga {t.charge_C:.1f}C", fontsize=9)
axes[0, 0].legend(fontsize=7)
fig.suptitle("Teste fora da região de treino: 4 melhores (cima) e 4 piores (baixo)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## GRU: mudar as condições no meio do caminho
#
# A vantagem do GRU é aceitar condições que mudam ciclo a ciclo. Exemplo: 75 ciclos a 25 °C e
# depois 75 ciclos a 45 °C. Não há dado do PyBaMM com troca para comparar aqui; é uma
# demonstração do que o modelo permite, não uma validação.

# %%
from degrada.surrogate.models import encode_inputs  # noqa: E402

base = np.median(Xtr, axis=0)
a, b = base.copy(), base.copy()
a[0], b[0] = 25, 45
steps = gru.T
seq = np.repeat(encode_inputs(a[None])[:, None, :], steps, axis=1)
seq[:, steps // 2:, :] = encode_inputs(b[None])[:, None, :]
troca = gru.predict_members(None, x_seq=seq).mean(0)[0]
s25 = gru.predict(a[None])[0][0]
s45 = gru.predict(b[None])[0][0]
plt.figure(figsize=(6, 3.5))
for y, lab in [(s25, "sempre 25 °C"), (s45, "sempre 45 °C"), (troca, "25 °C e depois 45 °C")]:
    plt.plot(cg, 100 * y, label=lab)
plt.xlabel("ciclo")
plt.ylabel("SOH [%]")
plt.legend()
plt.show()

# %%
for _, r in res.iterrows():
    record(fase=3, modelo=r["modelo"], dataset=f"pybamm_lfp_{meta['hash']}", protocolo=r["conjunto"],
           celula=f"n={len(Xfit) if r['conjunto'] == 'treino' else len(Xte)}",
           rmse_soh=r["rmse_soh"], cobertura_95=r["cobertura_conformal"],
           observacao=f"ganho de velocidade {runtime_pybamm.median() / t_mlp_pred:,.0f}x por curva")

calib = {}
try:
    c = json.load(open("../results/fase2_calibracao_lfp.json"))
    calib[c["param"]] = c["value"]
except FileNotFoundError:
    pass
bundle = SurrogateBundle(mlp, calib, {"dataset": path, "hash": meta["hash"],
                                      "treino": int(len(Xfit)), "calibracao": int(len(Xcal)),
                                      "k_faixa": mlp.k_band, "inputs": INPUTS})
import os  # noqa: E402

os.makedirs("../models", exist_ok=True)
torch.save(bundle, "../models/surrogate_lfp.pt")
print("salvo em models/surrogate_lfp.pt; parâmetros calibrados:", calib)

# %% [markdown]
# ## Leitura
#
# - **Critério de "pronto" atingido**: fora da região de treino o MLP erra em média 0,3 ponto de
#   SOH (pior caso 2,5 pontos no fim da curva) e responde dezenas de milhares de vezes mais
#   rápido que o PyBaMM.
# - **O que fez diferença**: a primeira versão sorteava a perda de material ativo em torno do valor
#   da LG M50 e errava 10 pontos de SOH. 40% das simulações colapsavam (SOH abaixo de 10%) ou
#   paravam no meio, e a rede gastava capacidade aprendendo uma região sem sentido físico.
#   Centrar a faixa no valor calibrado contra o Severson (Fase 2b) derrubou o erro 50 vezes.
# - **MLP + PCA ganha do GRU** quando as condições são fixas. O GRU fica como opção para condições
#   que mudam no meio do caminho.
# - **Faixa**: a dispersão crua do ensemble cobria 86% (MLP) e 35% (GRU). Calibrada na borda da
#   região de treino, passa a cobrir 97% e 99% fora da região, com largura média de 1 ponto de
#   SOH. Ela mede o erro do surrogate em relação ao PyBaMM; o erro da física contra a bateria
#   real vem da calibração, à parte.
