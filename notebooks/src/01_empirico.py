# %% [markdown]
# # Fase 1: modelo empírico com dados reais
#
# perda = A·exp(−Ea/R·(1/T − 1/Tref))·t^z1 + B·exp(−Eb/R·(1/T − 1/Tref))·EFC^z2
#
# - t em dias (envelhecimento parado), EFC = ciclos equivalentes completos (Ah / capacidade nominal)
# - SOH = SOH na primeira medição − perda
#
# Três perguntas:
# 1. Na Oxford (8 células, todas a 40 °C), olhando só o começo da curva, dá para prever o resto?
# 2. Na NASA (4 a 44 °C), dá para medir as energias de ativação?
# 3. Um modelo ajustado em Oxford + NASA prevê a CALCE, que ele nunca viu?

# %%
import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from degrada.empirical import (
    PHYSICAL_EXPONENTS,
    early_split,
    early_split_conformal,
    fit_bayes,
    fit_least_squares,
    leave_one_cell_out,
    predict_soh,
    predictive_band,
    prepare,
)
from degrada.metrics import coverage, rmse
from degrada.results import record

warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)
P = "../data/processed/"
ox = prepare(pd.read_parquet(P + "oxford.parquet").query("qc_ok"))
print(ox.groupby("cell_id")["cycle"].max().to_dict())

# %% [markdown]
# ## 1. Oxford: a primeira tentativa, com todos os parâmetros livres
#
# Com uma temperatura só, Ea e Eb ficam fixos (35 e 30 kJ/mol). Eles só mudam a escala de A e B,
# não a previsão a 40 °C.

# %%
fx_T = {"Ea": 35_000.0, "Eb": 30_000.0}
livre = pd.DataFrame([{**{"célula": c, "fração": f}, **{
    k: v for k, v in early_split(ox, c, f, fixed=fx_T).items()
    if k in ("rmse_soh", "coverage_95", "eol_true", "eol_pred")}}
    for f in (0.3, 0.4, 0.5) for c in ox["cell_id"].unique()])
livre["erro_fim_de_vida"] = livre["eol_pred"] - livre["eol_true"]
livre.groupby("fração")[["rmse_soh", "coverage_95", "erro_fim_de_vida"]].mean().round(3)

# %% [markdown]
# Dois problemas:
# - **viés**: o fim de vida sai cedo demais, centenas de ciclos.
# - **faixa estreita**: a faixa de 95% cobre bem menos da metade da curva real.
#
# A causa do viés: nesta bancada a célula cicla num ritmo constante, então tempo e Ah crescem
# juntos e o ajuste não tem como saber quanto é calendário e quanto é uso. Os expoentes trocam
# de papel. A saída é fixar o que a física já diz: SEI em raiz do tempo (z1 = 0,5) e desgaste
# proporcional ao uso (z2 = 1). Sobram só A e B.

# %%
fx = {**fx_T, **PHYSICAL_EXPONENTS}
fis = pd.DataFrame([{**{"célula": c, "fração": f}, **{
    k: v for k, v in early_split(ox, c, f, fixed=fx).items()
    if k in ("rmse_soh", "coverage_95", "eol_true", "eol_pred")}}
    for f in (0.3, 0.4, 0.5) for c in ox["cell_id"].unique()])
fis["erro_fim_de_vida"] = fis["eol_pred"] - fis["eol_true"]
fis.groupby("fração")[["rmse_soh", "coverage_95", "erro_fim_de_vida"]].agg(["mean", "std"]).round(3)

# %% [markdown]
# O viés some. A faixa continua estreita: ela só enxerga o ruído da medição, que é pequeno,
# e não o erro de forma do modelo (a curva real não é exatamente raiz + reta).
#
# ## 2. Faixa calibrada nas outras células (predição conformal)
#
# Para a célula alvo: ajusta cada uma das outras 7 com o mesmo corte, mede quantas vezes o erro
# real passou da meia-largura da faixa, e usa o quantil de 95% dessa razão para alargar a faixa
# da célula alvo. A célula alvo nunca entra nessa conta.

# %%
conf = {}
for f in (0.3, 0.4, 0.5):
    for c in ox["cell_id"].unique():
        conf[(f, c)] = early_split_conformal(ox, c, f, fixed=fx)
tab = pd.DataFrame([{"fração": f, "célula": c, "rmse_soh": r["rmse_soh"],
                     "cobertura": r["coverage_95"], "fator k": r["conformal_k"],
                     "fim de vida real": r["eol_true"], "previsto": r["eol_pred"],
                     "faixa": f"{r['eol_lo']:.0f} a {r['eol_hi']:.0f}",
                     "real dentro da faixa": r["eol_lo"] <= r["eol_true"] <= (
                         r["eol_hi"] if not np.isnan(r["eol_hi"]) else np.inf)}
                    for (f, c), r in conf.items()])
tab["erro [ciclos]"] = tab["previsto"] - tab["fim de vida real"]
print(tab.groupby("fração")[["rmse_soh", "cobertura", "fator k", "real dentro da faixa"]]
      .mean().round(3).to_string())
tab[tab["fração"] == 0.4].round(3)

# %%
fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharey=True)
for ax, c in zip(axes.flat, ox["cell_id"].unique()):
    r = conf[(0.4, c)]
    fut, fb = r["future"], r["future_band"]
    ax.fill_between(fut["cycle"], 100 * fb["lo"], 100 * fb["hi"], alpha=0.25, label="faixa 95%")
    ax.plot(fut["cycle"], 100 * fb["mid"], label="previsão")
    ax.plot(r["train"]["cycle"], 100 * r["train"]["soh"], "k.", ms=4, label="usado no ajuste")
    ax.plot(r["test"]["cycle"], 100 * r["test"]["soh"], ".", color="C3", ms=4, label="não visto")
    ax.axhline(80, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{c}: cobertura {100 * r['coverage_95']:.0f}%", fontsize=10)
    ax.set_xlim(0, max(r["test"]["cycle"].max(), r["eol_true"]) * 1.1)
axes[0, 0].legend(fontsize=7)
for ax in axes[:, 0]:
    ax.set_ylabel("SOH [%]")
for ax in axes[-1]:
    ax.set_xlabel("ciclo")
fig.suptitle("Oxford: ajuste nos primeiros 40% da curva, previsão do resto")
plt.tight_layout()
plt.show()

# %%
for f in (0.3, 0.4, 0.5):
    t = tab[tab["fração"] == f]
    record(fase=1, modelo="empirico_LS_expoentes_fisicos+conformal", dataset="oxford",
           protocolo=f"corte_{int(100 * f)}%", celula="todas",
           rmse_soh=t["rmse_soh"].mean(), erro_rul_ciclos=t["erro [ciclos]"].abs().mean(),
           cobertura_95=t["cobertura"].mean(),
           observacao=f"fim de vida dentro da faixa em {t['real dentro da faixa'].mean():.0%}")

# %% [markdown]
# ## 3. A versão bayesiana (PyMC) numa célula
#
# Priors: z1 ~ N(0,5; 0,05), z2 ~ N(1; 0,15), A e B log-normais, ruído t de Student (robusto a
# saltos). A posterior mostra o quanto os dados mexeram nos priors.

# %%
c1 = ox[ox["cell_id"] == "Cell1"].reset_index(drop=True)
treino = c1.iloc[: int(0.4 * len(c1))]
fb = fit_bayes(treino, fixed=fx_T, draws=500, tune=800, chains=4)
import arviz as az  # noqa: E402

print(az.summary(fb.idata, var_names=["z1", "z2", "A", "B", "sigma"])[
    ["mean", "sd", "r_hat"]].round(4).to_string())
bb = predictive_band(fb, c1)
teste = c1.index >= len(treino)
print(f"bayesiano, Cell1, 40%: RMSE {rmse(c1.soh[teste], bb.mid[teste]):.4f}, "
      f"cobertura {coverage(c1.soh[teste], bb.lo[teste], bb.hi[teste]):.0%}")

# %% [markdown]
# Mesmo com priors, a faixa bayesiana fica estreita na extrapolação. O motivo é o mesmo do
# mínimo quadrado: o modelo não sabe que a forma dele está errada. A calibração conformal é o
# que de fato entrega a cobertura prometida.

# %% [markdown]
# ## 4. NASA: medindo a energia de ativação
#
# A NASA tem células a 4, 22, 24, 43 e 44 °C, mas com protocolos misturados. Primeiro, o
# quadro geral: quanto cada célula perde a cada 100 ciclos, por temperatura (mediana).

# %%
na_raw = pd.read_parquet(P + "nasa_pcoe.parquet").query("qc_ok")
na_all = prepare(na_raw)
taxa = na_all.groupby("cell_id").apply(
    lambda g: pd.Series({"T": g["temperature_C"].iloc[0],
                         "perda_pct_100_ciclos": -100 * 100 * np.polyfit(g["cycle"], g["soh"], 1)[0]
                         if len(g) > 5 else np.nan}), include_groups=False)
print(taxa.groupby("T")["perda_pct_100_ciclos"].median().round(1).to_string())

# %% [markdown]
# O frio vai **contra** o Arrhenius: a 4 °C as células perdem mais rápido que a 24 °C. Isso é
# plating de lítio, que piora no frio, e um termo exp(−Ea/RT) só consegue dizer "calor acelera".
# Ajustando com todas as células, Ea vai para o mínimo permitido. O modelo empírico vale da
# temperatura ambiente para cima; o frio fica como limite, e é a física da Fase 2 que cobre.
#
# Para medir a energia de ativação, a NASA tem um par limpo: B0025 a B0027 (24 °C) e B0029 a
# B0032 (43 °C), com o mesmo protocolo (descarga a 4 A). Num ensaio só de ciclagem o termo de
# calendário não se separa do de uso, então só o termo de ciclagem fica ligado.

# %%
par = ["B0025", "B0026", "B0027", "B0029", "B0030", "B0031", "B0032"]
na = prepare(na_raw[na_raw["cell_id"].isin(par)])
fx_na = {"z1": 0.5, "z2": 1.0, "A": 0.0, "Ea": 35_000.0}
fn = fit_least_squares(na, fixed=fx_na)
sd = dict(zip(fn.free, np.sqrt(np.diag(fn.cov))))
print(f"Eb = {fn.params['Eb'] / 1000:.0f} ± {1.96 * sd['Eb'] / 1000:.0f} kJ/mol (95%)")
print(f"RMSE no ajuste: {rmse(na.soh, predict_soh(fn.params, na)):.4f}")
loco_na = leave_one_cell_out(na, fixed=fx_na)
t_na = pd.DataFrame([{k: r[k] for k in ("cell_id", "rmse_soh", "coverage_95")} for r in loco_na])
print(t_na.round(4).to_string(index=False))
record(fase=1, modelo="empirico_LS_Arrhenius", dataset="nasa_pcoe",
       protocolo="leave_one_cell_out_24C_vs_43C_4A", celula="7 células",
       rmse_soh=t_na["rmse_soh"].mean(), cobertura_95=t_na["coverage_95"].mean(),
       observacao=f"Eb={fn.params['Eb']/1000:.0f}±{1.96*sd['Eb']/1000:.0f} kJ/mol; só termo de ciclagem")

# %% [markdown]
# ## 5. Generalização: ajusta em Oxford + NASA, prevê a CALCE
#
# A CALCE (CS2, LCO, 1,1 Ah) não registra a temperatura; os 25 °C são assumidos.

# %%
ca = prepare(pd.read_parquet(P + "calce_cs2.parquet").query("qc_ok"))
both = pd.concat([ox, na], ignore_index=True)
fg = fit_least_squares(both, fixed={**PHYSICAL_EXPONENTS, "Ea": 35_000.0,
                                    "Eb": float(fn.params["Eb"])})
bg = predictive_band(fg, ca)
linhas = []
for c, g in ca.groupby("cell_id"):
    m = ca["cell_id"] == c
    linhas.append({"célula": c, "rmse_soh": rmse(g.soh, bg.mid[m]),
                   "cobertura": coverage(g.soh, bg.lo[m], bg.hi[m])})
gen = pd.DataFrame(linhas)
print(gen.round(3).to_string(index=False))
record(fase=1, modelo="empirico_LS_oxford+nasa", dataset="calce_cs2", protocolo="generalizacao",
       celula="todas", rmse_soh=gen["rmse_soh"].mean(), cobertura_95=gen["cobertura"].mean(),
       observacao="química e protocolo diferentes; temperatura assumida 25 °C")

fig, ax = plt.subplots(figsize=(8, 4))
for i, (c, g) in enumerate(ca.groupby("cell_id")):
    m = ca["cell_id"] == c
    ax.plot(g.cycle, 100 * g.soh, ".", ms=2, color=f"C{i}", label=f"{c} real")
    ax.plot(g.cycle, 100 * bg.mid[m], color=f"C{i}")
ax.set(xlabel="ciclo", ylabel="SOH [%]", title="CALCE: previsão de um modelo que nunca a viu")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ## Leitura
#
# - Na Oxford, com os expoentes fixados pela física e a faixa calibrada nas outras células, o
#   modelo prevê o fim de vida de uma célula a partir de 30% a 50% da curva, e a curva real cai
#   dentro da faixa de 95% na maior parte do tempo: **o critério de "pronto" da Fase 1**.
# - A faixa "de fábrica" (mínimos quadrados ou bayesiana) é várias vezes estreita demais. Sem a
#   calibração, o projeto estaria prometendo 95% e entregando bem menos.
# - Arrhenius: só funciona da temperatura ambiente para cima. No frio a NASA mostra perda mais
#   rápida (plating), o oposto do que o termo prevê. O par 24 °C contra 43 °C com o mesmo
#   protocolo dá uma energia de ativação com faixa larga, por ter poucas células e ciclos.
# - Generalizar entre químicas e bancadas com um único conjunto de parâmetros não funciona bem:
#   cada célula precisa de pelo menos o começo da sua própria curva. É isso que a Fase 4 ataca.
