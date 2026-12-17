"""Gera docs/img/oxford_previsao.png (figura do topo do README)."""

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from degrada.empirical import PHYSICAL_EXPONENTS, early_split_conformal, prepare  # noqa: E402

warnings.filterwarnings("ignore")
ox = prepare(pd.read_parquet("data/processed/oxford.parquet").query("qc_ok"))
fx = {"Ea": 35_000.0, "Eb": 30_000.0, **PHYSICAL_EXPONENTS}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, c in zip(axes, ["Cell2", "Cell3", "Cell8"]):
    r = early_split_conformal(ox, c, 0.4, fixed=fx)
    fut, fb = r["future"], r["future_band"]
    ax.fill_between(fut["cycle"], 100 * fb["lo"], 100 * fb["hi"], alpha=0.25, label="faixa de 95%")
    ax.plot(fut["cycle"], 100 * fb["mid"], label="previsão")
    ax.plot(r["train"]["cycle"], 100 * r["train"]["soh"], "k.", ms=5, label="usado no ajuste")
    ax.plot(r["test"]["cycle"], 100 * r["test"]["soh"], "o", mfc="none", color="C3", ms=4,
            label="medido depois (não visto)")
    ax.axhline(80, color="gray", ls="--", lw=0.8)
    ax.set_xlim(0, 8800)
    ax.set_xticks(range(0, 8001, 2000))
    ax.set_ylim(55, 102)
    ax.set_title(f"Oxford {c}", fontsize=11)
    ax.set_xlabel("ciclo")
axes[0].set_ylabel("SOH [%]")
axes[0].legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig("docs/img/oxford_previsao.png", dpi=150)
print("ok")
