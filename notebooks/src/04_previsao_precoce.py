# %% [markdown]
# # Fase 4: previsão precoce da vida útil (Severson et al. 2019)
#
# Pergunta: olhando só os primeiros 100 ciclos de uma célula, dá para prever quantos ciclos ela
# vai durar até cair a 80% da capacidade nominal?
#
# Severson et al. (Nature Energy, 2019) mostraram que sim, usando uma única medida: a variância
# de ΔQ(V) = Q₁₀₀(V) − Q₁₀(V), a diferença entre a curva de descarga (capacidade em função da
# tensão) no ciclo 100 e no ciclo 10. A ideia é simples: se a curva já mudou muito de forma
# entre os ciclos 10 e 100, a célula está envelhecendo rápido, mesmo que a capacidade total
# ainda pareça boa.
#
# Dados: 124 células A123 LFP/grafite (1,1 Ah), lotes de 2017-05-12, 2017-06-30 e 2018-04-12.
# **Atenção:** as curvas Q(V) vêm de um espelho do dataset que recalculou o `Qdlin` de 3,5 V a
# 2,0 V com filtragem (o original vai de 3,6 V a 2,0 V). Por isso os números não precisam bater
# exatamente com o artigo.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from degrada.early import (
    VarianceModel,
    cycle_features,
    dq_stats,
    knee_point,
    percent_error,
    severson_split,
)
from degrada.metrics import coverage, rmse
from degrada.results import record

qd = np.load("../data/processed/severson_qdlin.npz", allow_pickle=True)
df = pd.read_parquet("../data/processed/severson.parquet")

cells = pd.DataFrame({
    "cell_id": qd["cell_id"], "batch": qd["batch"], "split": qd["split"],
    "cycle_life": qd["cycle_life"].astype(float),
}).set_index("cell_id")
print("ciclos usados (10, 100):", np.unique(qd["cycle_used"], axis=0).tolist())
print(cells["split"].value_counts().to_string())

# %% [markdown]
# ## A divisão do artigo
#
# O espelho já traz a divisão do artigo (coluna `split`): 41 treino, 43 teste primário e 40 teste
# secundário. Conferimos se ela coincide com a regra descrita no artigo (lotes 1 e 2 alternados
# entre treino e teste, lote 3 inteiro como teste secundário), implementada em `severson_split`.

# %%
nome = {"train": "train", "test": "test1", "secondary_test": "test2"}
cells["conj"] = cells["split"].map(nome)
regra = severson_split(cells.reset_index())
regra.index = cells.index
print("contagem:", cells["conj"].value_counts().to_dict())
print("concordância com a regra de alternância:", f"{(regra == cells['conj']).mean():.0%}")
print("célula de vida mais curta:", cells["cycle_life"].idxmin(), int(cells["cycle_life"].min()),
      "ciclos, conjunto", cells.loc[cells["cycle_life"].idxmin(), "conj"])

# %% [markdown]
# A contagem bate (41/43/40). A regra de alternância simples não reproduz exatamente quem ficou em
# cada lado (o artigo partiu da ordem interna dos arquivos, que o espelho não preserva), então
# usamos a coluna `split` original, que é a divisão real do artigo.

# %% [markdown]
# ## 1. A feature: variância de ΔQ(V)

# %%
q10, q100 = qd["qdlin_Ah"][:, 0], qd["qdlin_Ah"][:, 1]
F = dq_stats(q10, q100)
F.index = cells.index
cells = cells.join(F)
r = np.corrcoef(cells["log_var_dq"], np.log10(cells["cycle_life"]))[0, 1]
print(f"correlação log10 var(ΔQ) x log10 vida: {r:.3f}  (artigo: -0,93)")
for b, g in cells.groupby("batch"):
    rb = np.corrcoef(g["log_var_dq"], np.log10(g["cycle_life"]))[0, 1]
    print(f"  lote {b}: {rb:.3f}  (n={len(g)})")

# %%
V = qd["voltage_V"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
cor_lote = dict(zip(sorted(cells["batch"].unique()), ["tab:blue", "tab:orange", "tab:green"]))
vida = cells["cycle_life"].to_numpy()
norm = plt.Normalize(np.log10(vida.min()), np.log10(vida.max()))
for i in np.argsort(vida)[::4]:
    axes[0].plot(q100[i] - q10[i], V, color=plt.cm.viridis(norm(np.log10(vida[i]))), lw=0.8)
axes[0].set_xlabel("ΔQ₁₀₀₋₁₀ (Ah)")
axes[0].set_ylabel("tensão (V)")
axes[0].set_title("ΔQ(V) por célula (cor = log10 da vida)")
sm = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
fig.colorbar(sm, ax=axes[0], label="log10 vida (ciclos)")
for b, g in cells.groupby("batch"):
    axes[1].scatter(g["log_var_dq"], g["cycle_life"], s=18, color=cor_lote[b], label=b)
axes[1].set_yscale("log")
axes[1].set_xlabel("log10 var(ΔQ₁₀₀₋₁₀)")
axes[1].set_ylabel("vida (ciclos até 80%)")
axes[1].set_title(f"correlação = {r:.2f} (artigo: −0,93)")
axes[1].legend(title="lote")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Modelo "variance" com a divisão do artigo
#
# Elastic net com uma única entrada (log10 var ΔQ) e alvo log10 da vida, treinado só nas 41
# células de treino. O intervalo de 95% sai de 500 reamostragens (bootstrap) do treino, somando
# o erro típico do ajuste (senão o intervalo cobre só a incerteza da reta, não a da célula).
#
# "Sem atípica" tira do teste primário a célula de vida mais curta (148 ciclos), como o artigo
# faz entre parênteses.

# %%
ARTIGO = {  # Severson et al. 2019, Tabela 1, modelo "variance"
    "train": {"erro_pct": 14.1, "rmse": 103},
    "test1": {"erro_pct": 14.7, "rmse": 138},
    "test1 sem atípica": {"erro_pct": 13.2, "rmse": np.nan},
    "test2": {"erro_pct": 11.4, "rmse": 196},
}
atipica = cells.loc[cells["conj"] == "test1", "cycle_life"].idxmin()
conjuntos = {
    "train": cells["conj"] == "train",
    "test1": cells["conj"] == "test1",
    "test1 sem atípica": (cells["conj"] == "test1") & (cells.index != atipica),
    "test2": cells["conj"] == "test2",
}
tr = conjuntos["train"]


def avalia(pred: pd.DataFrame, alvo: str = "cycle_life") -> pd.DataFrame:
    linhas = {}
    for k, m in conjuntos.items():
        t, p = cells.loc[m, alvo], pred.loc[m[m].index]
        ok = t.notna()
        t, p = t[ok], p[ok]
        linhas[k] = {"n": int(ok.sum()), "erro_pct": percent_error(t, p["mid"]),
                     "rmse": rmse(t, p["mid"]),
                     "cobertura_95": coverage(t, p["lo"], p["hi"]) if "lo" in p else np.nan}
    return pd.DataFrame(linhas).T


var_model = VarianceModel(n_boot=500, seed=0).fit(cells[tr], cells.loc[tr, "cycle_life"])
pred_var = var_model.predict(cells)
res_var = avalia(pred_var)
tab = res_var.join(pd.DataFrame(ARTIGO).T.add_suffix("_artigo"))
tab = tab[["n", "erro_pct", "erro_pct_artigo", "rmse", "rmse_artigo", "cobertura_95"]]
print(tab.astype(float).round({"n": 0, "erro_pct": 1, "erro_pct_artigo": 1, "rmse": 0,
                               "rmse_artigo": 0, "cobertura_95": 2}).to_string())

# %% [markdown]
# **Nota:** o RMSE de treino do artigo (103 ciclos) foi tirado da Tabela 1 de memória e não foi
# conferido aqui; os demais números do artigo são os usados como referência no projeto. O artigo
# não informa o RMSE do teste primário sem a célula atípica.

# %%
fig, ax = plt.subplots(figsize=(5.2, 5))
mk = {"train": "o", "test1": "s", "test2": "^"}
for k in ["train", "test1", "test2"]:
    m = cells["conj"] == k
    p = pred_var[m]
    ax.errorbar(cells.loc[m, "cycle_life"], p["mid"],
                yerr=[p["mid"] - p["lo"], p["hi"] - p["mid"]],
                fmt=mk[k], ms=4, alpha=0.7, elinewidth=0.6, label=k)
lim = [100, 2600]
ax.plot(lim, lim, "k--", lw=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("vida real (ciclos)")
ax.set_ylabel("vida prevista (ciclos)")
ax.set_title("Modelo variance: previsto x real (barras = 95%)")
ax.legend()
plt.show()

# %% [markdown]
# ## 3. Referências para comparação
#
# * **Média do treino:** prevê para todo mundo a vida média do treino (em log10, depois volta para
#   ciclos). Intervalo de 95% = quantis 2,5% e 97,5% da vida no treino. É o "não sei nada"; um
#   modelo útil tem que ganhar dele com folga.
# * **ML puro (árvores):** Gradient Boosting sobre um conjunto maior de features dos 100 primeiros
#   ciclos: estatísticas de ΔQ (variância, mínimo, média, assimetria, curtose, todas em log10 do
#   valor absoluto), capacidade nos ciclos 2 e 100, diferença entre a capacidade máxima e a do
#   ciclo 2, resistência interna média (ciclos 2 a 100) e sua variação, e temperatura média da
#   célula na descarga. O espelho não tem tempo de carga, então essa feature ficou de fora.
#   Alvo log10 vida. Intervalo por regressão de quantis (perda "quantile" em 2,5% e 97,5%).

# %%
y_tr = np.log10(cells.loc[tr, "cycle_life"])
q_lo, q_hi = np.quantile(cells.loc[tr, "cycle_life"], [0.025, 0.975])
pred_media = pd.DataFrame({"mid": 10 ** y_tr.mean(), "lo": q_lo, "hi": q_hi}, index=cells.index)
res_media = avalia(pred_media)

CF = cycle_features(df, first=2, last=100)
cells = cells.join(CF)
feats_ml = ["log_var_dq", "log_min_dq", "log_abs_mean_dq", "log_skew_dq", "log_kurt_dq",
            "q_first", "q_last", "q_max_minus_first", "ir_mean", "ir_delta", "t_mean"]
print("células com features faltando:", int(cells[feats_ml].isna().any(axis=1).sum()))
X = cells[feats_ml].fillna(cells.loc[tr, feats_ml].median())


def gbr(**kw):
    return GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2,
                                     subsample=0.8, min_samples_leaf=3, random_state=0, **kw)


m_mid = gbr().fit(X[tr], y_tr)
m_lo = gbr(loss="quantile", alpha=0.025).fit(X[tr], y_tr)
m_hi = gbr(loss="quantile", alpha=0.975).fit(X[tr], y_tr)
pm, plo, phi = (10 ** m.predict(X) for m in (m_mid, m_lo, m_hi))
pred_ml = pd.DataFrame({"mid": pm, "lo": np.minimum(plo, pm), "hi": np.maximum(phi, pm)},
                       index=cells.index)
res_ml = avalia(pred_ml)

imp = pd.Series(m_mid.feature_importances_, index=feats_ml).sort_values(ascending=False)
print("importância das features (árvores):")
print(imp.round(3).to_string())

# %%
comp = pd.concat({"média do treino": res_media, "variance (elastic net)": res_var,
                  "árvores (GBR, 11 features)": res_ml})
comp = comp[["n", "erro_pct", "rmse", "cobertura_95"]].astype(float).round(2)
print(comp.to_string())

# %% [markdown]
# Com 41 células de treino, um modelo de árvores com 11 entradas tem pouco dado para aprender e
# tende a decorar o treino (erro de treino bem menor que o de teste). As árvores também não
# extrapolam: preveem no máximo a maior vida vista no treino, o que pesa no lote secundário.
# O intervalo por regressão de quantis com tão poucas células costuma ser estreito demais.

# %% [markdown]
# ## 4. Joelho da curva de capacidade
#
# O joelho é o ponto em que a queda de capacidade passa de lenta para rápida. Ajustamos o modelo
# de Bacon-Watts (duas retas ligadas por uma curva suave, Fermín-Cueto et al. 2020) à capacidade
# por ciclo de cada célula (só ciclos que passaram no controle de qualidade, `qc_ok`). O joelho é
# considerado válido se a inclinação depois dele é mais negativa que antes e ele cai dentro da
# faixa de ciclos observada.

# %%
dq_ok = df[df["qc_ok"]]
joelhos = {}
for cell, g in dq_ok.groupby("cell_id"):
    joelhos[cell] = knee_point(g["cycle"].to_numpy(), g["capacity_Ah"].to_numpy())
kn = pd.DataFrame(joelhos).T[["knee", "lo", "hi", "valid"]]
kn = kn.astype({"knee": float, "lo": float, "hi": float, "valid": bool})
cells = cells.join(kn.add_prefix("knee_").rename(columns={"knee_knee": "knee"}))
cells["knee_ok"] = cells["knee_valid"].fillna(False).astype(bool)
cells.loc[~cells["knee_ok"], "knee"] = np.nan
print(f"joelho válido em {cells['knee_ok'].mean():.0%} das células "
      f"({int(cells['knee_ok'].sum())} de {len(cells)})")
print("ciclo do joelho / vida útil:")
print((cells["knee"] / cells["cycle_life"]).describe().round(2).to_string())
r_kn = np.corrcoef(np.log10(cells.loc[cells["knee_ok"], "knee"]),
                   np.log10(cells.loc[cells["knee_ok"], "cycle_life"]))[0, 1]
print(f"correlação log10 joelho x log10 vida: {r_kn:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(cells["knee"].dropna(), bins=25, color="tab:blue", alpha=0.8)
axes[0].set_xlabel("ciclo do joelho")
axes[0].set_ylabel("número de células")
axes[0].set_title("Distribuição do joelho")
axes[1].hist((cells["knee"] / cells["cycle_life"]).dropna(), bins=25, color="tab:orange")
axes[1].set_xlabel("joelho / vida útil")
axes[1].set_title("Em que fração da vida está o joelho")
fig.tight_layout()
plt.show()

# %%
ok_ids = cells.index[cells["knee_ok"]]
exemplos = cells.loc[ok_ids, "cycle_life"].sort_values()
exemplos = exemplos.index[np.linspace(0, len(exemplos) - 1, 4).astype(int)]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, cell in zip(axes, exemplos):
    g = dq_ok[dq_ok["cell_id"] == cell]
    ax.plot(g["cycle"], g["capacity_Ah"], ".", ms=2, color="gray")
    k = cells.loc[cell]
    ax.axvline(k["knee"], color="tab:red", lw=1.2, label="joelho")
    ax.axvspan(k["knee_lo"], k["knee_hi"], color="tab:red", alpha=0.15)
    ax.axhline(0.88, color="k", ls=":", lw=0.8, label="80% (0,88 Ah)")
    ax.set_title(f"{cell}: joelho {k['knee']:.0f}, vida {k['cycle_life']:.0f}", fontsize=9)
    ax.set_xlabel("ciclo")
axes[0].set_ylabel("capacidade (Ah)")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Prever o joelho com a mesma feature
#
# Mesmo modelo variance (log10 var ΔQ, elastic net, bootstrap), agora com alvo log10 do ciclo do
# joelho, treinado nas células de treino com joelho válido.

# %%
tr_k = tr & cells["knee_ok"]
knee_model = VarianceModel(n_boot=500, seed=0).fit(cells[tr_k], cells.loc[tr_k, "knee"])
pred_knee = knee_model.predict(cells)
res_knee = avalia(pred_knee, alvo="knee")
print(res_knee[["n", "erro_pct", "rmse", "cobertura_95"]].astype(float).round(2).to_string())

# %% [markdown]
# ## 5. Registro na tabela de resultados

# %%
proto = {"train": "train", "test1": "test1", "test2": "test2"}
modelos = {
    "severson_variance": (res_var, "vida até 80%; Qdlin recalculado 3,5-2,0 V"),
    "media_treino": (res_media, "prevê a vida média do treino"),
    "gbr_arvores": (res_ml, "GBR 11 features dos 100 primeiros ciclos; IC por quantis"),
    "severson_variance_joelho": (res_knee, "alvo = ciclo do joelho (Bacon-Watts)"),
}
for nome_m, (res, obs) in modelos.items():
    for k, p in proto.items():
        record(fase=4, modelo=nome_m, dataset="severson", protocolo=p, celula="todas",
               erro_vida_pct=round(res.loc[k, "erro_pct"], 2),
               erro_rul_ciclos=round(res.loc[k, "rmse"], 1),
               cobertura_95=round(res.loc[k, "cobertura_95"], 3), observacao=obs)
    k = "test1 sem atípica"
    record(fase=4, modelo=nome_m, dataset="severson", protocolo="test1_sem_atipica",
           celula="todas", erro_vida_pct=round(res.loc[k, "erro_pct"], 2),
           erro_rul_ciclos=round(res.loc[k, "rmse"], 1),
           cobertura_95=round(res.loc[k, "cobertura_95"], 3), observacao=obs)
tabela = pd.read_csv("../results/resultados.csv")
print(tabela[tabela["fase"] == 4].drop(columns=["data", "rmse_soh"]).to_string(index=False))

# %% [markdown]
# ## Leitura
#
# **O que bateu com o artigo.**
#
# * A variância de ΔQ(V) continua sendo uma feature muito forte: correlação de −0,91 com a vida
#   (artigo: −0,93), mesmo com o Qdlin recalculado.
# * Com uma única feature e 41 células de treino, o modelo variance erra cerca de 17% no teste
#   primário e 11% no secundário. O secundário bate quase exato (11,3% contra 11,4%) e o RMSE do
#   teste primário também (136 contra 138 ciclos). No secundário nosso RMSE ficou até melhor
#   (173 contra 196).
# * O modelo ganha com folga da "média do treino" (erro de 35% nos dois testes) e o intervalo
#   de 95% por bootstrap cobre de 95% a 100% das células, ou seja, é honesto (talvez um pouco
#   largo).
#
# **O que não bateu, e por quê.**
#
# * No treino e no teste primário nosso erro ficou uns 2 pontos acima do artigo (16,2% e 16,9%
#   contra 14,1% e 14,7%; sem a célula atípica, 15,4% contra 13,2%). A causa mais provável é o
#   Qdlin do espelho: foi recalculado de 3,5 V (não 3,6 V) até 2,0 V, com remoção de pontos
#   ruins e filtro de suavização. Isso muda um pouco a variância de ΔQ, principalmente no lote
#   2017-06-30, onde a correlação cai para −0,76.
# * A regra simples de alternância de células não reproduz a divisão do artigo (só 67% de
#   concordância), porque a ordem interna dos arquivos se perdeu no espelho. Usamos a divisão
#   original que vem no próprio espelho, então essa diferença não afeta os números acima.
#
# **Árvores (ML puro).** Com 11 features, o Gradient Boosting decora o treino (2% de erro) mas
# no teste fica parecido ou pior que a reta de uma feature: 15,8% no teste primário (melhor sem a
# atípica: 12,7%), porém RMSE bem maior (180 e 253 ciclos), porque erra feio as células de vida
# longa que estão fora da faixa do treino (árvores não extrapolam). O intervalo por quantis cobre
# só 84% a 85%, abaixo dos 95% prometidos. Com 41 células, mais features não compensam.
#
# **Joelho.** O ajuste de Bacon-Watts achou joelho válido em todas as células, em média a 76% da
# vida útil. A correlação de 0,99 entre joelho e vida é em boa parte construída: o espelho só tem
# ciclos até o fim de vida, então o joelho é sempre procurado dentro dessa janela e acaba numa
# fração quase fixa dela. Prever o joelho com a mesma feature dá erro parecido com prever a vida
# (18,5% no teste primário, 11,9% no secundário, RMSE de 107 e 146 ciclos). A vantagem prática é
# que o joelho avisa antes: na média ele chega uns 24% da vida antes dos 80% de capacidade.
