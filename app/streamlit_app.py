"""Demo do degrada. Rodar: streamlit run app/streamlit_app.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from degrada import EOL_SOH, service

st.set_page_config(page_title="degrada", layout="wide")
st.title("degrada: saúde e vida útil de baterias de lítio")
st.caption("SOH = capacidade atual / capacidade de fábrica. Fim de vida = SOH de 80%.")

aba1, aba2 = st.tabs(["Prever a partir do histórico", "Simular e comparar cenários"])

with aba1:
    st.markdown(
        "Suba um CSV com pelo menos as colunas `cycle` e `capacity_Ah` (uma linha por medição "
        "de capacidade). Opcionais: `temperature_C`, `time_s`, `ah_throughput`, "
        "`nominal_capacity_Ah`.")
    exemplo = Path(__file__).resolve().parents[1] / "examples" / "historico_exemplo.csv"
    if exemplo.exists():
        st.download_button("Baixar CSV de exemplo", exemplo.read_bytes(), "historico_exemplo.csv")
    c1, c2 = st.columns(2)
    nominal = c1.number_input("Capacidade de fábrica [Ah] (0 = usar a primeira medição)",
                              min_value=0.0, value=0.0, step=0.1)
    temp = c2.number_input("Temperatura de uso [°C] (se o CSV não tiver)", value=25.0)
    up = st.file_uploader("CSV do histórico", type="csv")
    usar_exemplo = st.checkbox("Usar o CSV de exemplo", value=up is None and exemplo.exists())
    raw = up.getvalue() if up is not None else (exemplo.read_bytes() if usar_exemplo else None)
    if raw is not None:
        try:
            df = service.read_history(raw, nominal or None, temp)
            r = service.predict_from_history(df)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        rul = r["rul_ciclos"]
        m1, m2, m3 = st.columns(3)
        m1.metric("SOH atual", f"{100 * r['soh_atual']:.1f}%")
        if rul["mid"] is None:
            m2.metric("Vida útil restante", "além do horizonte")
        else:
            m2.metric("Vida útil restante", f"{rul['mid']:.0f} ciclos")
            lo = "?" if rul["lo_95"] is None else f"{rul['lo_95']:.0f}"
            hi = "além do horizonte" if rul["hi_95"] is None else f"{rul['hi_95']:.0f}"
            m3.metric("Faixa de 95%", f"{lo} a {hi} ciclos")
        curva = r["curva"]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.fill_between(curva["cycle"], 100 * curva["lo"], 100 * curva["hi"], alpha=0.25,
                        label="faixa de 95%")
        ax.plot(curva["cycle"], 100 * curva["mid"], label="previsão")
        ax.plot(curva["cycle"], 100 * curva["soh_medido"], "k.", ms=4, label="medido")
        ax.axhline(100 * EOL_SOH, color="C3", ls="--", lw=1, label="fim de vida (80%)")
        ax.set(xlabel="Ciclo", ylabel="SOH [%]")
        ax.legend()
        st.pyplot(fig)
        st.info(r["aviso_mecanismo"])
        st.caption("Modelo: semi-empírico calendário + ciclagem com Arrhenius, ajustado só "
                   "nesta célula. A faixa soma a incerteza dos parâmetros e o ruído da medição.")

with aba2:
    st.markdown("Célula LFP/grafite. Use o surrogate treinado, ou o PyBaMM se ele não existir.")
    cols = st.columns(2)
    cenarios = []
    for i, col in enumerate(cols):
        with col:
            st.subheader(f"Cenário {i + 1}")
            cenarios.append({
                "temperature_C": st.slider("Temperatura [°C]", 5, 45, 25 if i == 0 else 40,
                                           key=f"t{i}"),
                "charge_C": st.slider("Carga [C]", 0.3, 3.0, 1.0, key=f"c{i}"),
                "discharge_C": st.slider("Descarga [C]", 0.5, 4.0, 1.0, key=f"d{i}"),
                "dod": st.slider("Profundidade de descarga", 0.5, 1.0, 1.0, key=f"p{i}"),
            })
    if st.button("Simular"):
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, sc in enumerate(cenarios):
            r = service.simulate_scenario(**sc)
            ax.fill_between(r["cycle"], [100 * v for v in r["lo"]], [100 * v for v in r["hi"]],
                            alpha=0.2, color=f"C{i}")
            ax.plot(r["cycle"], [100 * v for v in r["mid"]], color=f"C{i}",
                    label=f"Cenário {i + 1}")
        ax.set(xlabel="Ciclo", ylabel="SOH [%]")
        ax.legend()
        st.pyplot(fig)
        comp = service.compare_scenarios(cenarios)
        st.dataframe(pd.DataFrame([{
            "cenário": i + 1, "SOH no fim": f"{100 * c['soh_final']:.2f}%",
            "perda vs cenário 1": "-" if c["perda_relativa_ao_primeiro"] is None
            else f"{c['perda_relativa_ao_primeiro']:.2f}x", "fonte": c["fonte"]}
            for i, c in enumerate(comp)]))
