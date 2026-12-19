# degrada

Simulador aberto que prevê a saúde (SOH) e a vida útil restante (RUL) de células de lítio,
juntando física (PyBaMM) e IA.

- **SOH**: capacidade atual dividida pela capacidade de fábrica.
- **RUL**: ciclos que faltam até o SOH chegar a 80%, o fim de vida usual.

![Previsão na Oxford](docs/img/oxford_previsao.png)

*Ajuste nos primeiros 40% da curva de cada célula da Oxford e previsão do resto, com a faixa de
95% calibrada nas outras células.*

## Rodar em 3 comandos

```bash
uv venv --python 3.12 && uv pip install -e ".[api,surrogate,dev]"
```

```bash
.venv/bin/python scripts/download_oxford.py
```

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

A API: `.venv/bin/uvicorn api.main:app` (rotas `/predict`, `/simulate`, `/compare`, `/health`;
documentação em `/docs`).

## O que tem aqui

| camada | módulo | o que faz |
|---|---|---|
| dados | `degrada.io` | NASA PCoE, Oxford, Severson/Attia e CALCE numa tabela padrão (célula, ciclo, tempo, temperatura, Ah acumulado, capacidade, resistência) |
| empírica | `degrada.empirical` | perda = calendário (√t) + ciclagem (Ah), com Arrhenius; mínimos quadrados, PyMC e faixa conformal |
| física | `degrada.physics` | cenários PyBaMM (SPMe) com SEI, plating, rachadura e perda de material ativo; NMC (OKane2022) e LFP (Prada2013 + degradação); sensibilidade de Sobol; calibração |
| surrogate | `degrada.surrogate` | gerador por Latin Hypercube, MLP sobre PCA da curva e GRU ciclo a ciclo, ensemble de 5 redes |
| previsão precoce | `degrada.early` | baseline de Severson et al. 2019 (variance), árvores, joelho por Bacon-Watts |
| produto | `api/`, `app/`, `degrada.service` | FastAPI e demo em Streamlit |

Notebooks em `notebooks/` (fonte legível em `notebooks/src/*.py`, formato jupytext):
`00_fisica_basica`, `01_empirico`, `02_fisica_mecanismos`, `02b_calibracao`, `03_surrogate`,
`04_previsao_precoce`, `04b_hibrido`; e, na segunda rodada, `02c_joelho`,
`03b_surrogate_severson`, `04c_hibrido_v2`.

## Resultados até agora

Tabela completa em `results/resultados.csv`.

| fase | o quê | resultado |
|---|---|---|
| 1 | Oxford, ajuste em 40% da curva, prevê o resto | RMSE do SOH 0,015; faixa de 95% cobre 90% da curva real; fim de vida real dentro da faixa em 7 de 8 células |
| 1 | NASA, par 24 °C x 43 °C com o mesmo protocolo | energia de ativação do desgaste por ciclagem 53 ± 7 kJ/mol |
| 1 | generalizar para a CALCE sem ver nada dela | não funciona (RMSE 0,30): cada célula precisa do começo da própria curva |
| 2 | mecanismos no PyBaMM | NMC: plating no frio, SEI no calor e na célula parada; LFP sem calibrar: perda de material ativo domina |
| 2 | Sobol, 6 parâmetros de degradação do LFP | perda de material ativo explica quase toda a variância; SEI quase nada |
| 2b | calibrar o LFP na mediana de 41 células do Severson | o grafite do modelo não descarregava a 4C (0,54 de 1,07 Ah); corrigida a difusividade, RMSE 0,009 até o ciclo 420 com a capacidade a 4C |
| 2c | o modelo produz joelho? | não no formato: a queda é quase reta; o plating em avalanche aparece, mas só depois de o grafite perder 37% do material |
| 3 | surrogate (MLP + PCA) em condições fora do treino | RMSE do SOH 0,003; faixa de 95% calibrada cobre 97%; cerca de 80 mil vezes mais rápido que o PyBaMM |
| 3b | surrogate com o protocolo real do Severson (1C a 8C em dois estágios), capacidade a 4C e ΔQ(V) | dentro da região: erro de 0,02 ponto de capacidade; acima de 7C o ΔQ(V) piora (erro de 2/3 da variação típica) |
| 4 | Severson "variance", teste primário / secundário | erro 16,9% / 11,3% (artigo: 14,7% / 11,4%) |
| 4b | híbrido: features do Severson + parâmetros físicos ajustados nos 100 primeiros ciclos | erro 16,7% / 10,6%; ganho pequeno, dentro do ruído |
| 4c | híbrido com o protocolo de cada célula e a curva Q(V) | física identificável e informativa (correlação com a vida perto de −0,8), mas sem ganho de previsão sobre o Severson (−0,4 ponto, intervalo −1,4 a 0,6): ela explica o desgaste, não prevê melhor |

## Limitações conhecidas

- Os sites oficiais dos dados estavam fora do alcance; os arquivos vêm de espelhos públicos
  no GitHub, fixados por commit e conferidos por sha256 (`docs/data_sources.md`). A curva Qdlin
  do Severson foi recalculada pelo espelho (3,5 V a 2,0 V, o original vai de 3,6 V), o que
  explica parte da diferença para o artigo.
- O modelo empírico com Arrhenius só vale da temperatura ambiente para cima: no frio a perda
  acelera (plating), o oposto do que o termo prevê.
- O LFP do PyBaMM usa parâmetros de degradação de outra célula (LG M50), com a difusividade do
  grafite e a perda de material ativo recalibradas contra a mediana do Severson. O protocolo de
  cada célula vem de uma tabela de terceiros (conferida contra cinco fontes; ver
  `docs/data_sources.md`).
- O modelo físico não reproduz o joelho nem o amaciamento dos primeiros ciclos (as células
  reais ganham um pouco de capacidade, o modelo sempre perde).
- Os parâmetros físicos ajustados por célula explicam o desgaste, mas não melhoram a previsão
  de vida sobre a feature do Severson: os dois saem da mesma curva ΔQ(V).
- A previsão da API não estima o mecanismo dominante sem curvas de tensão.

## Licença

MIT.
