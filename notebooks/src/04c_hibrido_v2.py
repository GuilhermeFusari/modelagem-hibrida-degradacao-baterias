# %% [markdown]
# # Fase 4c: híbrido com o protocolo de cada célula e a curva Q(V)
#
# Segunda tentativa de fazer a física ajudar a prever a vida útil. Muda em relação à 4b:
#
# - **Protocolo real**: cada célula entra com a sua carga em dois estágios (C1, ponto de
#   troca, C2), lida da tabela de protocolos, em vez de uma carga única cortada em 3C.
# - **Curva Q(V)**: o ajuste dos parâmetros físicos usa, além da capacidade dos ciclos 2 a 100,
#   a diferença entre as curvas de descarga dos ciclos 100 e 10. É ali que a perda de lítio e a
#   perda de material ativo deixam marcas diferentes.
# - **Célula e capacidade certas**: surrogate da Fase 3b (capacidade a 4C, grafite calibrado).
#
# Controle justo: o protocolo, sozinho, já carrega informação sobre a vida (carga mais
# agressiva gasta mais rápido). Então a comparação inclui um modelo com as features do
# Severson **mais o protocolo**, sem física. A física só ganha crédito pelo que acrescentar
# além disso.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from degrada.early import delta_q_features, percent_error
from degrada.early.hybrid import fit_cell_severson
from degrada.io import severson_policies
from degrada.metrics import coverage
from degrada.results import record

S = torch.load("../models/surrogate_severson.pt", weights_only=False)
qd = np.load("../data/processed/severson_qdlin.npz", allow_pickle=True)
sev = pd.read_parquet("../data/processed/severson.parquet").query("qc_ok")
pol = severson_policies().set_index("cell_id")
cells = pd.DataFrame({"cell_id": qd["cell_id"], "split": qd["split"],
                      "cycle_life": qd["cycle_life"].astype(float)})
cells["conj"] = cells["split"].map({"train": "train", "test": "test1", "secondary_test": "test2"})
cells = pd.concat([cells, delta_q_features(qd["qdlin_Ah"][:, 0, :], qd["qdlin_Ah"][:, 1, :])],
                  axis=1)
cells = cells.join(pol[["policy", "c1", "soc1", "c2", "t_0_80_min"]], on="cell_id")
assert cells["policy"].notna().all()
dq_obs = (qd["qdlin_Ah"][:, 1, :] - qd["qdlin_Ah"][:, 0, :])[:, ::S["stride"]]
cells.groupby("conj")[["c1", "soc1", "c2", "t_0_80_min"]].describe().T.round(2).iloc[::4]

# %% [markdown]
# ## Ajuste por célula
#
# Os 3 parâmetros físicos de cada célula são os que fazem o surrogate reproduzir a curva
# ΔQ(V) e, numa segunda versão, também a capacidade dos ciclos 2 a 100. O protocolo fica fixo
# no da célula.
#
# Por que duas versões: na Fase 3b ficou claro que as células reais ganham um pouco de
# capacidade nos 100 primeiros ciclos (mediana 1,001 no ciclo 100), o amaciamento, e o modelo
# sempre perde. Ajustar pela capacidade empurra os parâmetros para o piso da faixa.


# %%
def ajusta_fisica(w_cap):
    rows = []
    for i, r in cells.iterrows():
        g = sev[(sev["cell_id"] == r["cell_id"]) & (sev["cycle"] <= 100)].sort_values("cycle")
        c2 = g.loc[g["cycle"] == 2, "capacity_Ah"]
        if len(c2) == 0:
            rows.append({"cell_id": r["cell_id"]})
            continue
        out = fit_cell_severson(S["cap"], S["dq"], r[["c1", "soc1", "c2"]].to_dict(), g["cycle"],
                                g["capacity_Ah"] / c2.iloc[0], dq_obs[i], w_cap=w_cap)
        rows.append({"cell_id": r["cell_id"], **out})
    return pd.DataFrame(rows)


so_dq = ajusta_fisica(0.0)
com_cap = ajusta_fisica(1.0)
for nome, ph in [("só ΔQ(V)", so_dq), ("ΔQ(V) + capacidade", com_cap)]:
    print(f"{nome}: erro mediano capacidade {ph['fit_rmse_cap'].median():.4f}, "
          f"ΔQ {ph['fit_rmse_dq'].median():.4f} Ah; parâmetros no limite (de 3): "
          f"{ph['no_limite'].value_counts().sort_index().to_dict()}")
cells = cells.merge(so_dq, on="cell_id", how="left").merge(
    com_cap.add_suffix("_c").rename(columns={"cell_id_c": "cell_id"}), on="cell_id", how="left")
fis = [c for c in so_dq.columns if c.startswith("log10_")] + ["soh_sur_200", "log_var_dq_sur"]
fis_c = [c + "_c" for c in fis]
print("células sem ciclo 2:", int(cells["fit_rmse_cap"].isna().sum()))

# %% [markdown]
# ## As estimativas físicas têm informação?
#
# Correlação, no treino, com o log da vida. Ao lado, as features do Severson e o protocolo.
# Sem sufixo: ajuste só pelo ΔQ(V); com ``_c``: ΔQ(V) + capacidade.

# %%
tr = cells[cells["conj"] == "train"].dropna(subset=fis)
cols = fis + fis_c + ["log_var_dq", "t_0_80_min", "c1", "c2"]
corr = {c: np.corrcoef(tr[c], np.log10(tr["cycle_life"]))[0, 1] for c in cols}
print(pd.Series(corr).round(3).to_string())
fig, axes = plt.subplots(1, len(fis), figsize=(3.2 * len(fis), 3), sharey=True)
for ax, c in zip(axes, fis):
    for conj, cor in [("train", "C0"), ("test1", "C1"), ("test2", "C2")]:
        x = cells[cells["conj"] == conj]
        ax.scatter(x[c], x["cycle_life"], s=8, color=cor, label=conj)
    ax.set_yscale("log")
    ax.set_xlabel(c.replace("log10_", "log10 ")[:30], fontsize=8)
axes[0].set_ylabel("vida [ciclos]")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Os modelos, mesma divisão do Severson

# %%
def ajusta(cols, seed=0, n_boot=300):
    ok = cells[cols].notna().all(axis=1)
    trn = cells[ok & (cells["conj"] == "train")]
    X, y = trn[cols].to_numpy(), np.log10(trn["cycle_life"])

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
        sub = cells[ok & (cells["conj"] == conj)]
        Xs = sub[cols].to_numpy()
        mid = 10 ** m.predict(Xs)
        sims = np.stack([b.predict(Xs) for b in boots]) + rng.normal(0, sd, (n_boot, len(sub)))
        lo, hi = np.quantile(10 ** sims, [0.025, 0.975], axis=0)
        out.append({"conjunto": conj, "n": len(sub),
                    "erro_%": percent_error(sub["cycle_life"], mid),
                    "rmse_ciclos": float(np.sqrt(np.mean((mid - sub["cycle_life"]) ** 2))),
                    "cobertura_95": coverage(sub["cycle_life"], lo, hi)})
    return pd.DataFrame(out)


prot = ["t_0_80_min", "c1", "soc1", "c2"]
modelos = {
    "Severson (variance)": ["log_var_dq"],
    "variance + protocolo": ["log_var_dq"] + prot,
    "só física": fis,
    "variance + física": ["log_var_dq"] + fis,
    "variance + protocolo + física": ["log_var_dq"] + prot + fis,
    "variance + protocolo + física (com capacidade)": ["log_var_dq"] + prot + fis_c,
}
res = pd.concat({k: ajusta(v) for k, v in modelos.items()}, names=["modelo"])
res = res.reset_index(level=0)
res.pivot(index="modelo", columns="conjunto", values="erro_%").loc[list(modelos)].round(1)

# %%
res.round(3)

# %% [markdown]
# ## A diferença é maior que o acaso?
#
# Bootstrap pareado nas células de teste (os dois testes juntos): sorteia células com
# reposição e mede quanto o erro do melhor modelo com física fica abaixo do modelo sem física
# com as mesmas outras features.

# %%
def previsoes(cols):
    ok = cells[cols].notna().all(axis=1)
    trn = cells[ok & (cells["conj"] == "train")]
    m = make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=4,
                                                     random_state=0))
    m.fit(trn[cols].to_numpy(), np.log10(trn["cycle_life"]))
    te = cells[cells["conj"] != "train"]
    return pd.Series(10 ** m.predict(te[cols].fillna(te[cols].median()).to_numpy()),
                     index=te.index)


te = cells[cells["conj"] != "train"]
comparacoes = [("variance + física", "Severson (variance)"),
               ("variance + protocolo + física", "variance + protocolo")]
rng = np.random.default_rng(1)
for com, sem in comparacoes:
    a = np.abs(previsoes(modelos[com]) - te["cycle_life"]) / te["cycle_life"]
    b = np.abs(previsoes(modelos[sem]) - te["cycle_life"]) / te["cycle_life"]
    d = np.array([np.mean((b - a).iloc[rng.integers(0, len(a), len(a))]) for _ in range(2000)])
    print(f"{com} contra {sem}: ganho médio {100 * (b - a).mean():.1f} pontos de erro, "
          f"intervalo de 95% [{100 * np.quantile(d, 0.025):.1f}; {100 * np.quantile(d, 0.975):.1f}]")

# %%
for _, r in res.iterrows():
    record(fase=4, modelo="v2: " + r["modelo"], dataset="severson", protocolo=r["conjunto"],
           celula=f"n={r['n']}", erro_vida_pct=r["erro_%"], erro_rul_ciclos=r["rmse_ciclos"],
           cobertura_95=r["cobertura_95"],
           observacao="elastic net + bootstrap; surrogate severson; notebook 04c")

# %% [markdown]
# ## A física repete o que o ΔQ(V) já diz?
#
# Os parâmetros físicos são ajustados à mesma curva ΔQ(V) de onde sai a feature do Severson.
# Se eles forem quase uma função dela, o modelo estatístico não tem o que ganhar. Abaixo, o
# quanto de cada feature física a feature do Severson explica sozinha (R² de uma reta, treino).

# %%
r2 = {}
for c in fis + fis_c:
    x, y = tr["log_var_dq"], tr[c]
    r2[c] = np.corrcoef(x, y)[0, 1] ** 2
print(pd.Series(r2).round(2).to_string())

# %% [markdown]
# ## Leitura
#
# - **A física passou a ter informação.** Com o protocolo real e a curva Q(V) no ajuste, os
#   parâmetros estimados correlacionam com a vida perto de −0,7 a −0,8 (perda de material ativo
#   e plating), contra uns −0,35 na Fase 4b. E ficaram identificáveis: só 3 das 124 células têm
#   algum parâmetro no limite da faixa, quando antes a maioria ficava no piso.
# - **Mas não melhora a previsão.** Somar a física à feature do Severson não muda o erro: ganho
#   de −0,4 ponto, intervalo de −1,4 a 0,6. A física é ajustada à mesma curva ΔQ(V), e a
#   feature do Severson sozinha explica de 40% a 60% da variação dos parâmetros de plating e de
#   perda de material ativo (tabela acima). O que sobra não ajuda a prever a vida. O ganho
#   real da física é **explicar** a perda (quanto é plating, quanto é perda de material ativo),
#   não prever melhor.
# - **O protocolo atrapalha no teste secundário.** As células do lote 3 usam um procedimento
#   revisado (``newstructure``) e protocolos que quase não aparecem no treino; o modelo aprende
#   diferenças de lote que não valem lá, e o erro sobe de 11% para 24%. Com a física ajustada
#   também pela capacidade, ele cai um pouco (22%), mas continua pior que o Severson puro.
# - **O que limita**: o modelo não tem o amaciamento dos primeiros ciclos (as células reais
#   ganham capacidade, o modelo sempre perde), e o surrogate erra mais acima de 7C. Para a
#   física ganhar em previsão, ela precisaria trazer algo que o ΔQ(V) não tem, por exemplo a
#   curva de carga ou a temperatura, que o espelho dos dados não traz ciclo a ciclo.
