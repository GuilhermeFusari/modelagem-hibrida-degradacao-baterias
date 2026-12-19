# %% [markdown]
# # Fase 3b: surrogate com o protocolo real do Severson
#
# O surrogate da Fase 3 foi treinado em ciclagem genérica (carga até 3C) e com a capacidade a
# baixa corrente. As células do Severson carregam de 3,6C a 8C, em dois estágios, e a
# capacidade medida é a 4C. Este surrogate fecha essa distância:
#
# - **Célula**: A123 de 1,1 Ah a 30 °C, com a difusividade do grafite ajustada para a
#   capacidade a 4C bater com a medida (Fase 2b).
# - **Entradas**: o protocolo de carga (C1, ponto de troca, C2) e 3 parâmetros de degradação
#   (SEI, plating e perda de material ativo proporcional à corrente), por Latin Hypercube.
# - **Saídas**: a capacidade a 4C relativa ao ciclo 2, por 200 ciclos, e a diferença entre as
#   curvas de descarga Q(V) dos ciclos 100 e 10, a mesma grandeza que o modelo do Severson usa.
# - **Teste honesto**: os protocolos mais agressivos (C1 acima de 7C) ficam só no teste.

# %%
import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from degrada.io import severson_policies
from degrada.metrics import coverage, rmse
from degrada.results import record
from degrada.surrogate import load
from degrada.surrogate.models import PCAMLPEnsemble

torch.set_num_threads(4)
path = sorted(glob.glob("../results/surrogate/dataset_severson_*.npz"))[-1]
D = load(path)
meta = json.load(open(path.replace(".npz", ".json")))
print(meta)
names = [str(n) for n in D["inputs"]]
X, Y, ok = D["X"], D["Y"], D["ok"].astype(bool)
QV10, QV100 = D["QV10"], D["QV100"]
ok &= ~np.isnan(QV100).any(1) & ~np.isnan(Y).any(1)
P = pd.DataFrame(X, columns=names)
print(f"simulações completas: {ok.sum()} de {len(ok)}")
P[~ok].describe().loc[["count", "mean", "min", "max"]].round(3).iloc[:, :3]

# %% [markdown]
# As simulações que não completam os 200 ciclos são as de carga mais agressiva com plating
# forte. Ficam fora do treino.

# %%
STRIDE = 10  # ΔQ(V) em 100 pontos (de 3,5 V a 2,0 V), em vez de 1000
DQ = (QV100 - QV10)[:, ::STRIDE]
X, Y, DQ, P = X[ok], Y[ok], DQ[ok], P[ok].reset_index(drop=True)

fora = (P["c1"] > 7.0).to_numpy()
borda = ((P["c1"] > 6.3) & ~fora).to_numpy()
fit = ~fora & ~borda
print(f"ajuste {fit.sum()}, calibração da faixa (borda) {borda.sum()}, teste fora da região {fora.sum()}")

# %% [markdown]
# ## A física cobre o que se mede?
#
# Antes de treinar: as curvas simuladas precisam cobrir o que as células reais fazem nos
# primeiros 100 ciclos. Duas grandezas: a capacidade no ciclo 100 e o log da variância de ΔQ(V),
# a feature do Severson.

# %%
qd = np.load("../data/processed/severson_qdlin.npz", allow_pickle=True)
assert np.allclose(qd["voltage_V"], np.linspace(3.5, 2.0, 1000))
dq_real = (qd["qdlin_Ah"][:, 1, :] - qd["qdlin_Ah"][:, 0, :])
sev = pd.read_parquet("../data/processed/severson.parquet").query("qc_ok")
cap100 = []
for cid in qd["cell_id"]:
    g = sev[sev["cell_id"] == cid].sort_values("cycle")
    c2 = g.loc[g["cycle"] == 2, "capacity_Ah"]
    c100 = g.loc[g["cycle"].between(95, 105), "capacity_Ah"].median()
    cap100.append(c100 / c2.iloc[0] if len(c2) else np.nan)
real = pd.DataFrame({"cap100": cap100, "log_var_dq": np.log10(np.var(dq_real, axis=1))})
sim = pd.DataFrame({"cap100": Y[:, 99], "log_var_dq": np.log10(np.var(DQ, axis=1))})
print(pd.concat({"real": real.describe(), "simulado": sim.describe()}, axis=1)
      .loc[["min", "25%", "50%", "75%", "max"]].round(4).to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].scatter(sim["log_var_dq"], sim["cap100"], s=6, alpha=0.5, label="PyBaMM")
ax[0].scatter(real["log_var_dq"], real["cap100"], s=10, color="k", label="células reais")
ax[0].set(xlabel="log10 var ΔQ(V)", ylabel="capacidade no ciclo 100 / ciclo 2")
ax[0].legend(fontsize=8)
v = np.linspace(3.5, 2.0, 1000)
for i in np.random.default_rng(0).choice(len(DQ), 30, replace=False):
    ax[1].plot(v[::STRIDE], 1000 * DQ[i], lw=0.6, color="C0", alpha=0.6)
for i in range(0, len(dq_real), 4):
    ax[2].plot(v, 1000 * dq_real[i], lw=0.6, color="k", alpha=0.6)
for a, t in [(ax[1], "PyBaMM, 30 amostras"), (ax[2], "células reais, 1 em 4")]:
    a.set(xlabel="tensão [V]", ylabel="ΔQ = Q100 − Q10 [mAh]", title=t)
    a.invert_xaxis()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Treino: capacidade e ΔQ(V)
#
# Dois ensembles (MLP sobre PCA, como na Fase 3), um para cada saída. A faixa de 95% de cada
# um é calibrada nas simulações da borda (C1 entre 6,3C e 7C), que imitam o uso fora do treino.

# %%
cap = PCAMLPEnsemble(n_members=5, epochs=800, mode="severson").fit(X[fit], Y[fit])
cap.calibrate(X[borda], Y[borda])
dqm = PCAMLPEnsemble(n_members=5, epochs=800, mode="severson").fit(X[fit], DQ[fit])
dqm.calibrate(X[borda], DQ[borda])
print(f"PCA explica: capacidade {100 * cap.pca.explained:.3f}%, ΔQ {100 * dqm.pca.explained:.3f}%")
res = []
for nome, m, T in [("capacidade", cap, Y), ("ΔQ(V) [Ah]", dqm, DQ)]:
    for conj, sel in [("ajuste", fit), ("teste fora da região", fora)]:
        mu, lo, hi = m.predict_band(X[sel])
        escala = float(np.std(T[sel]))
        res.append({"saída": nome, "conjunto": conj, "n": int(sel.sum()),
                    "rmse": rmse(T[sel], mu), "rmse/desvio do alvo": rmse(T[sel], mu) / escala,
                    "cobertura_95": coverage(T[sel], lo, hi)})
res = pd.DataFrame(res)
res.round(5)

# %%
mu, lo, hi = cap.predict_band(X[fora])
md, lod, hid = dqm.predict_band(X[fora])
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
pior = np.argsort(np.abs(Y[fora][:, -1] - mu[:, -1]))
for j, i in enumerate(np.r_[pior[:2], pior[-2:]]):
    a = axes[0, j]
    a.plot(100 * Y[fora][i], "k", lw=2, label="PyBaMM")
    a.fill_between(range(Y.shape[1]), 100 * lo[i], 100 * hi[i], alpha=0.3)
    a.plot(100 * mu[i], label="surrogate")
    p = P[fora].iloc[i]
    a.set_title(f"{p.c1:.1f}C({100 * p.soc1:.0f}%)-{p.c2:.1f}C", fontsize=9)
    b = axes[1, j]
    b.plot(v[::STRIDE], 1000 * DQ[fora][i], "k", lw=2)
    b.fill_between(v[::STRIDE], 1000 * lod[i], 1000 * hid[i], alpha=0.3)
    b.plot(v[::STRIDE], 1000 * md[i])
    b.invert_xaxis()
axes[0, 0].legend(fontsize=7)
axes[0, 0].set_ylabel("capacidade [%]")
axes[1, 0].set_ylabel("ΔQ [mAh]")
fig.suptitle("Teste fora da região (C1 > 7C): 2 melhores e 2 piores")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Modelo final
#
# Para usar nas células reais, que vão até 8C, o modelo final é treinado em tudo que não é
# borda (ajuste + teste), e a faixa continua calibrada na borda.

# %%
todos = ~borda
cap_f = PCAMLPEnsemble(n_members=5, epochs=800, mode="severson").fit(X[todos], Y[todos])
cap_f.calibrate(X[borda], Y[borda])
dq_f = PCAMLPEnsemble(n_members=5, epochs=800, mode="severson").fit(X[todos], DQ[todos])
dq_f.calibrate(X[borda], DQ[borda])
calib = json.load(open("../results/fase2_calibracao_lfp.json"))
torch.save({"cap": cap_f, "dq": dq_f, "stride": STRIDE, "inputs": names,
            "dataset": path, "hash": meta["hash"], "calibracao": calib},
           "../models/surrogate_severson.pt")
pol = severson_policies()
print("protocolos reais fora da faixa do surrogate:",
      int(((pol["c1"] > 8) | (pol["c1"] < 1) | (pol["c2"] > 6) | (pol["c2"] < 3)).sum()))

# %%
for _, r in res.iterrows():
    record(fase=3, modelo=f"surrogate_severson_{'cap' if r['saída'] == 'capacidade' else 'dq'}",
           dataset=f"pybamm_severson_{meta['hash']}", protocolo=r["conjunto"], celula=f"n={r['n']}",
           rmse_soh=r["rmse"] if r["saída"] == "capacidade" else np.nan,
           cobertura_95=r["cobertura_95"],
           observacao=f"{r['saída']}: rmse {r['rmse']:.2e}, rmse/desvio {r['rmse/desvio do alvo']:.3f}")

# %% [markdown]
# ## Leitura
#
# - **A física cobre a curva de tensão, não o amaciamento.** O ΔQ(V) simulado cobre a faixa
#   medida (log da variância de −5,7 a −2,9 contra −5,0 a −2,7 nas células reais). A capacidade
#   não: as células reais ganham um pouco de capacidade nos 100 primeiros ciclos (mediana 1,001
#   no ciclo 100), e o modelo sempre perde. Isso pesa no ajuste por célula (Fase 4c).
# - **Dentro da região de treino o surrogate é muito bom**: erro de 0,02 ponto de capacidade e
#   de um décimo da variação típica do ΔQ(V).
# - **Fora dela (C1 acima de 7C) piora bastante no ΔQ(V)**: o erro vai a dois terços da variação
#   típica, e a faixa ainda cobre 96%. Na capacidade o erro continua pequeno (0,08 ponto), mas a
#   faixa cobre só 83%: a borda usada na calibração (6,3C a 7C) não é agressiva o suficiente
#   para imitar 7C a 8C. Por isso o modelo final é treinado com tudo, e as células reais (até
#   8C) ficam dentro da região de treino.
