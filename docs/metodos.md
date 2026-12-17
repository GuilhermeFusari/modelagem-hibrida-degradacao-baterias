# Métodos

## Dados (`degrada.io`)

Quatro conjuntos públicos numa tabela única, uma linha por medição de capacidade: célula,
ciclo, tempo, temperatura, Ah acumulado (só descarga), capacidade, resistência, capacidade
nominal e uma coluna `qc_ok` que marca pontos suspeitos sem apagar nada. Origem e sha256 de
cada arquivo em `data_sources.md`.

## Fase 1: modelo empírico (`degrada.empirical`)

perda = A·exp(−Ea/R·(1/T − 1/Tref))·t^z1 + B·exp(−Eb/R·(1/T − 1/Tref))·EFC^z2, com t em dias,
EFC = Ah acumulado / capacidade nominal e Tref = 25 °C.

Decisões, cada uma motivada por um problema visto nos dados:

1. **Expoentes fixos na física (z1 = 0,5, z2 = 1).** Num ensaio de ritmo constante, tempo e Ah
   crescem juntos; com os expoentes livres os dois termos trocam de papel e o fim de vida sai
   centenas de ciclos cedo demais. Fixando, o viés some.
2. **Energias de ativação fixas quando só há uma temperatura** (Oxford, 40 °C): elas só
   mudariam a escala de A e B.
3. **Faixa conformal.** A faixa de mínimos quadrados ou da posterior bayesiana só enxerga o ruído
   da medição e cobre bem menos que 95% na extrapolação. Para cada célula alvo, ajusta-se cada
   uma das outras com o mesmo corte, mede-se quantas meias-larguras o erro real andou, e o
   quantil de 95% dessa razão alarga a faixa da célula alvo (que não entra na conta).
4. **Arrhenius só da temperatura ambiente para cima.** No frio a perda acelera (plating), o que
   um termo exp(−Ea/RT) não representa.

## Fase 2: física (`degrada.physics`)

SPMe do PyBaMM com SEI limitada por difusão do solvente, plating parcialmente reversível,
rachadura com SEI nas rachaduras e perda de material ativo por estresse. NMC com o conjunto
OKane2022; LFP com o Prada2013 mais os parâmetros de degradação do grafite do OKane2022 e área
reescalada para 1,1 Ah. Cada simulação vai para `results/cache/` com o hash das entradas.

- Mecanismos ligados um por vez em cada cenário (`scripts/run_fase2_mecanismos.py`).
- Sobol (SALib) em 6 parâmetros no protocolo do Severson (`scripts/run_fase2_sobol.py`).
- Calibração do parâmetro dominante (perda de material ativo) contra a curva mediana das células
  de treino do Severson, por busca limitada em escala log (`scripts/calibrar_lfp.py`).

## Fase 3: surrogate (`degrada.surrogate`)

Latin Hypercube em 8 entradas (temperatura, carga, descarga, profundidade de descarga e 4
parâmetros de degradação centrados na calibração), uma simulação PyBaMM de 150 ciclos por
amostra. Dois modelos, ensemble de 5 cada: MLP que prevê os coeficientes de PCA da curva e GRU
que avança ciclo a ciclo. Treino e teste separados por região (temperatura e carga altas só no
teste).

## Fase 4: previsão precoce (`degrada.early`)

Modelo "variance" de Severson et al. 2019 (elastic net em log10 var ΔQ_100−10), com a divisão
do artigo e intervalo por bootstrap; árvores com 11 features como "ML puro"; joelho por
Bacon-Watts (Fermín-Cueto et al. 2020).

## Fase 5: produto

`degrada.service` (lógica), `api/main.py` (FastAPI), `app/streamlit_app.py` (demo), Dockerfile e
CI no GitHub Actions.
