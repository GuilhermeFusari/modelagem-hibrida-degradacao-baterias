# %% [markdown]
# # Fase 4b: modelo híbrido (física + Severson)
#
# Para cada célula, o surrogate da Fase 3 é ajustado aos primeiros 100 ciclos da curva de
# capacidade, mexendo só nos 4 parâmetros de degradação (perda de material ativo, plating, SEI,
# rachadura). As condições ficam fixas no protocolo do Severson: 30 °C, descarga a 4C e carga
# cortada em 3C (o limite de treino do surrogate; as células reais carregam de 3,6C a 8C).
#
# Os parâmetros estimados viram features. Antes de montar o híbrido, a pergunta do plano:
# **essas estimativas carregam informação sobre a vida útil?**

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from degrada.early import delta_q_features, percent_error
from degrada.early.hybrid import physics_features
from degrada.metrics import coverage
from degrada.results import record

bundle = torch.load("../models/surrogate_lfp.pt", weights_only=False)
qd = np.load("../data/processed/severson_qdlin.npz", allow_pickle=True)
sev = pd.read_parquet("../data/processed/severson.parquet").query("qc_ok")
cells = pd.DataFrame({"cell_id": qd["cell_id"], "split": qd["split"],
                      "cycle_life": qd["cycle_life"].astype(float)})
cells["conj"] = cells["split"].map({"train": "train", "test": "test1", "secondary_test": "test2"})
F = delta_q_features(qd["qdlin_Ah"][:, 0, :], qd["qdlin_Ah"][:, 1, :])
cells = pd.concat([cells, F], axis=1)

phys = physics_features(bundle.model, sev, n_early=100)
cells = cells.merge(phys, on="cell_id", how="left")
fis = [c for c in phys.columns if c.startswith("log10_")] + ["soh_sur_150"]
print("RMSE médio do ajuste do surrogate:", round(phys["fit_rmse"].mean(), 4))
cells[fis + ["cycle_life"]].describe().round(3)

# %% [markdown]
# ## As estimativas físicas têm informação?
#
# Correlação (no treino) de cada feature com log10 da vida, ao lado da feature do Severson.

# %%
tr = cells[cells["conj"] == "train"]
corr = {c: np.corrcoef(tr[c], np.log10(tr["cycle_life"]))[0, 1] for c in fis + ["log_var_dq"]}
print(pd.Series(corr).round(3).to_string())
fig, axes = plt.subplots(1, len(fis), figsize=(3.2 * len(fis), 3), sharey=True)
for ax, c in zip(axes, fis):
    for conj, cor in [("train", "C0"), ("test1", "C1"), ("test2", "C2")]:
        x = cells[cells["conj"] == conj]
        ax.scatter(x[c], x["cycle_life"], s=8, color=cor, label=conj)
    ax.set_yscale("log")
    ax.set_xlabel(c.replace("log10_", "log10 ")[:28], fontsize=8)
axes[0].set_ylabel("vida [ciclos]")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Três modelos, mesma divisão

# %%
def ajusta(cols, seed=0, n_boot=300):
    X = cells.loc[cells["conj"] == "train", cols].to_numpy()
    y = np.log10(cells.loc[cells["conj"] == "train", "cycle_life"])

    def novo():
        return make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=4,
                                                            random_state=seed))
    m = novo().fit(X, y)
    rng = np.random.default_rng(seed)
    sd = np.std(y - m.predict(X))
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(novo().fit(X[i], y.iloc[i]))
    out = []
    for conj in ["train", "test1", "test2"]:
        sub = cells[cells["conj"] == conj]
        Xs = sub[cols].to_numpy()
        mid = 10 ** m.predict(Xs)
        sims = np.stack([b.predict(Xs) for b in boots]) + rng.normal(0, sd, (n_boot, len(sub)))
        lo, hi = np.quantile(10 ** sims, [0.025, 0.975], axis=0)
        out.append({"conjunto": conj, "erro_%": percent_error(sub["cycle_life"], mid),
                    "rmse_ciclos": float(np.sqrt(np.mean((mid - sub["cycle_life"]) ** 2))),
                    "cobertura_95": coverage(sub["cycle_life"], lo, hi)})
    return pd.DataFrame(out)


tabs = {"Severson (variance)": ajusta(["log_var_dq"]),
        "só física": ajusta(fis),
        "híbrido": ajusta(["log_var_dq"] + fis)}
res = pd.concat(tabs, names=["modelo"]).reset_index(level=0)
res.round(3)

# %%
for _, r in res.iterrows():
    record(fase=4, modelo={"Severson (variance)": "severson_variance_mesmo_script",
                           "só física": "fisica_surrogate", "híbrido": "hibrido"}[r["modelo"]],
           dataset="severson", protocolo=r["conjunto"], celula="todas",
           erro_vida_pct=r["erro_%"], erro_rul_ciclos=r["rmse_ciclos"],
           cobertura_95=r["cobertura_95"], observacao="elastic net + bootstrap; notebook 04b")

# %% [markdown]
# ## Leitura
#
# - **Física sozinha é fraca**: as estimativas tiradas dos primeiros 100 ciclos correlacionam
#   pouco com a vida (perto de −0,35, contra −0,87 da feature do Severson). Em boa parte das
#   células o ajuste quase não sai do ponto de partida: nos 100 primeiros ciclos a capacidade
#   dessas células muda menos de 1%, e com curva quase plana os 4 parâmetros não se distinguem.
#   É o risco que o plano previa ("LLI e LAM não identificáveis nos primeiros 100 ciclos").
# - **O híbrido melhora pouco**: menos de um ponto percentual de erro nos dois testes e alguns
#   ciclos de RMSE. Com 40 a 43 células por teste, essa diferença está dentro do que o sorteio
#   das células poderia produzir; não dá para dizer que o híbrido é melhor.
# - **Caminhos para a física ajudar de verdade**: usar a curva Q(V) inteira (não só a capacidade)
#   no ajuste, que é onde LLI e LAM se separam; treinar o surrogate no protocolo de carga rápida
#   real (3,6C a 8C, em estágios) em vez de cortar em 3C; e ter o protocolo de cada célula.
