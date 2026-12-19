# Fontes de dados

Os dados brutos ficam em `data/raw/<dataset>/` e as tabelas prontas em
`data/processed/` (tudo fora do git). Para recriar do zero:

```bash
python scripts/download_nasa.py       # ~190 MB
python scripts/download_oxford.py     # ~200 kB
python scripts/download_severson.py   # ~770 MB
python scripts/download_calce.py      # ~170 MB, leitura dos xlsx ~2 min (openpyxl)
```

Cada script baixa de uma URL fixa (espelho público no GitHub, fixado em um
commit), confere o sha256 de cada arquivo (manifesto dentro do script), não
baixa de novo o que já está certo e gera o parquet chamando o leitor em
`degrada/io/`. Os sites oficiais (data.nasa.gov, ora.ox.ac.uk, data.matr.io,
calce.umd.edu) não são acessíveis do ambiente onde isto foi montado, por isso
os espelhos.

## Tabela padrão

Uma linha por (célula, medição de capacidade). Colunas em
`degrada.io.STANDARD_COLUMNS`:

| coluna | tipo | significado |
|---|---|---|
| dataset | str | `nasa_pcoe`, `oxford`, `severson`, `calce_cs2` |
| cell_id | str | id da célula no dataset |
| cycle | int | ciclo de envelhecimento |
| time_s | float | tempo desde o início do teste (NaN se não houver) |
| temperature_C | float | temperatura ambiente do ensaio |
| ah_throughput | float | Ah acumulado **só de descarga** em todos os datasets |
| capacity_Ah | float | capacidade de descarga medida |
| resistance_ohm | float | resistência interna (NaN se não houver) |
| nominal_capacity_Ah | float | capacidade nominal |

Todo parquet tem também `qc_ok` (bool): `False` marca pontos suspeitos
(fora da faixa física ou longe da mediana móvel da própria célula). Nada é
apagado, só marcado.

## Resumo

| dataset | parquet | células | linhas | temperatura | química / nominal |
|---|---|---|---|---|---|
| NASA PCoE | `nasa_pcoe.parquet` | 34 | 2750 | 4, 22, 24, 43, 44 °C | 18650 Li-ion, 2,0 Ah |
| Oxford 1 | `oxford.parquet` | 8 | 519 | 40 °C | pouch Kokam 740 mAh |
| Severson/Attia | `severson.parquet` + `severson_qdlin.npz` | 124 | 98822 | 30 °C | A123 LFP 18650, 1,1 Ah |
| CALCE CS2 | `calce_cs2.parquet` | 4 | 3917 | 25 °C (assumido) | prismática LiCoO2, 1,1 Ah |

## NASA PCoE Li-ion Battery Aging (Saha & Goebel, 2007)

- Espelho: <https://github.com/natskiu/Nasa-Battery>, commit
  `563f8eecffb04a94b0c84e29f0159983c482d129`, pasta `Data/`.
- Arquivos: 34 `.mat` originais (B0005-B0007, B0018, B0025-B0056).
  Os blobs git de B0005/6/7/18 são idênticos em outros espelhos
  independentes (wenjmis/BatteryData, InternScience/ResearchClawBench), o que
  indica arquivos sem modificação.
- sha256 por arquivo: `MANIFEST` em `scripts/download_nasa.py`
  (ex.: B0005.mat `0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0`).
- Leitor: `degrada.io.load_nasa`. `cycle` conta descargas; `time_s` é o fim da
  descarga em relógio de parede; `resistance_ohm` é o `Re` do EIS mais recente
  (`Rct` em coluna extra). Extras: `discharge_current_A`, `cutoff_V`,
  `discharge_duration_s`, `rct_ohm`.
- Peculiaridades que afetam modelagem:
  - **Recuperação de capacidade** após pausas longas (saltos de até +0,09 Ah em
    B0005, 7 saltos > 0,02 Ah). É relaxação real, não erro.
  - A corrente de descarga varia entre grupos (1, 2 e 4 A) e **muda no meio do
    teste** em B0042-B0044 (2 A a 22 °C, depois 4 A a 4 °C, depois 1 A a 4 °C).
    A 4 A e 4 °C a célula bate no corte quase imediatamente (capacidade
    ~0,06-0,09 Ah): é efeito de potência, não envelhecimento. Esses pontos ficam
    com `qc_ok=False`.
  - B0038-B0040 alternam 24 e 44 °C; use `temperature_C` por linha.
  - B0025-B0028 usam descarga em onda quadrada (segundo o README da NASA); B0049-B0052 têm poucos ciclos e
    capacidades erráticas; primeiros ciclos de B0033/34/36/39 têm valores
    espúrios.
  - Tensão de corte difere por célula (2,7 / 2,5 / 2,2 V etc.): veja `cutoff_V`.
- Faltando: nada dos 34 arquivos; o dataset oficial não traz mais células.

## Oxford Battery Degradation Dataset 1 (Birkl, 2017)

- O `.mat` original (`Oxford_Battery_Degradation_Dataset_1.mat`, 266 164 290
  bytes, sha256 `a8f0b928f4ea77d7ba98b97194b78cc77336f2338fee8b57573d043f0cf26781`)
  só está no ORA e em repositórios GitHub via Git LFS, ambos inacessíveis daqui.
- Usamos duas extrações públicas feitas desse `.mat` (as duas citam o sha256
  acima) e conferimos uma contra a outra (diferença máxima 0,0005 mAh em 518
  pontos comuns):
  - `oxford_rpt_capacity.csv` de <https://github.com/giaminhh041223/Project_3>,
    commit `85086492d670b1a3e68c6a15caa544c53b250951`
    (`research/bess_evidence_validation/v3/data/`), sha256
    `0640fa1dcfea49e9fef30e280807f944e06f7d940559cd58d36499a55429aebb`.
  - `oxford_capacity_checkups.csv` de
    <https://github.com/Simhaatt/sparse-checkup-capacity-forecasting>, commit
    `1bb891a9217065843db8c144a3e5d31ea3fcf713` (`data/processed/oxford/`),
    sha256 `e30a5fe3fccd5930ae331899ae5751aabcdcb4fe19a0487d82c5bb39716ffaf9`.
- Leitor: `degrada.io.load_oxford`. Capacidade = descarga de caracterização 1C
  (C1dc), a cada 100 ciclos. Extras: `cell_temp_min_C`, `cell_temp_max_C`.
- Peculiaridades:
  - `ah_throughput` é **estimado** (integral trapezoidal da capacidade medida
    sobre o número de ciclos, supondo que cada ciclo Artemis descarrega a
    capacidade disponível). Não há corrente por ciclo nas extrações.
  - Cell1 ciclo 7100 é cópia exata de outra caracterização: `time_s` NaN e
    `qc_ok=False`.
  - 34 pequenos aumentos de capacidade entre caracterizações (ruído/relaxação).
  - Cell4, Cell5 e Cell6 param em ~5000 ciclos; as demais vão até ~8000.
- Faltando: curvas de tensão (1C e pseudo-OCV), dados de temperatura completos,
  resistência. Para isso seria preciso o `.mat` original.

## Severson et al. / Attia (Nature Energy 2019, "Data-driven prediction of battery cycle life")

- Espelho: <https://github.com/dsr-18/long-live-the-battery-dataset>, commit
  `b158885a6cd9d9a0031ccee548c5eeaaaefc4f5e`, pasta `tfrecords/`
  (124 TFRecords, um por célula, mais `scaling_factors.csv`). sha256 por
  arquivo: `MANIFEST` em `scripts/download_severson.py`.
- Gerado dos `.mat` originais pelo pipeline padrão de Severson/Attia (junção de
  b2c7/8/9/15/16 em b1c0-b1c4, remoção de b1c8/10/12/13/22 e de 5 canais
  ruidosos do lote 3) e dividido em train/test/secondary_test (41/43/40), a
  mesma divisão do artigo.
- Leitor: `degrada.io.load_severson` (tabela) e
  `degrada.io.load_severson_qdlin` (curvas). Lotes: `b1`=2017-05-12,
  `b2`=2017-06-30, `b3`=2018-04-12. Extras: `batch`, `split`, `cycle_life`,
  `discharge_time` (min), `tdlin_mean_C`.
- **Protocolo de carga de cada célula**: o espelho não traz. A tabela
  `degrada/io/severson_policies.csv` (no git, 124 linhas) vem de
  <https://github.com/Jayanthachar08/Capstone_Project>, commit
  `e2e4f3cc437bd8cc5afd31203a63dc4bb1494b6c`,
  `data/processed/cells_metadata.csv` (sha256
  `d7dbfb4debe8dfd58196929b66d237aae18d39f6e901cac5a460c6af453f152c`), lida
  dos `.mat` originais (campo `policy_readable`). Conferência: as 124 células
  daqui estão lá com a vida útil idêntica, e o protocolo bate em todas com
  outras quatro tabelas independentes no GitHub. Uma quinta tabela foi
  descartada: veio de outra versão do lote 2 e a vida não batia em 31 de 42
  células. Leitor: `degrada.io.severson_policies` (C1, ponto de troca, C2,
  `newstructure`).
- `data/processed/severson_qdlin.npz`: `qdlin_Ah` (124, 2, 1000) para os
  ciclos 10 e 100, `tdlin_C` igual, `voltage_V` (1000), `cell_id`, `batch`,
  `split`, `cycle_life`, `cycle_used`. Sanidade: log10 var(Q100 − Q10) tem
  correlação −0,91 com log10 da vida (o artigo reporta −0,93).
- Peculiaridades:
  - **Qdlin não é o original**: foi recalculado pelo dsr-18 a partir de Qd(V)
    bruto da descarga 4C, com remoção de outliers e filtro Savitzky-Golay, e
    interpolado de **3,5 V a 2,0 V** (o original vai de 3,6 a 2,0 V).
  - Só ciclos 1 até `cycle_life` (o fim de vida, 80 % de 1,1 Ah = 0,88 Ah);
    nada depois do fim de vida. 16 ciclos descartados no total (lacunas).
  - `time_s` é NaN (o espelho não tem tempo de teste).
  - b1c0-b1c4 são continuações entre lotes 1 e 2: pode haver degrau no ponto
    de junção (pausa entre lotes).
  - Valores em float32.
- Faltando: **política de carga por célula** (não está no espelho; uma tentativa
  de casar com tabelas de terceiros não deu correspondência confiável), curvas
  de carga, Qdlin dos ciclos fora de 1..cycle_life, os 16 ciclos descartados.

## CALCE CS2 (Center for Advanced Life Cycle Engineering, Univ. Maryland)

- Espelho: <https://github.com/XiuzeZhou/CALCE>, commit
  `391f69af06cc9ecbb6d59f764d001d5499fa0017`, pasta `dataset/`
  (106 `.xlsx` exportados pelo Arbin, como o CALCE distribui). sha256 por
  arquivo: `MANIFEST` em `scripts/download_calce.py`.
- Células CS2_35, CS2_36, CS2_37, CS2_38: carga CC-CV 0,5 C até 4,2 V,
  descarga 1 C (1,1 A) até 2,7 V.
- Leitor: `degrada.io.load_calce`. Capacidade = amplitude de
  `Discharge_Capacity(Ah)` na descarga de cada ciclo; resistência = mediana de
  `Internal_Resistance(Ohm)` > 0 no ciclo. Extras: `discharge_current_A`,
  `source_file`.
- Peculiaridades:
  - `temperature_C` = 25 °C **assumido**: o dataset não registra temperatura.
  - Os arquivos de uma célula são sessões separadas, com `Cycle_Index`
    reiniciando; ordenamos pelo primeiro `Date_Time` e renumeramos.
  - `CS2_35_2_4_11` e `CS2_35_2_10_11` (e o par equivalente de CS2_38) têm o
    mesmo conteúdo; entra só uma cópia.
  - Recuperações de capacidade depois de pausas entre sessões; quedas abruptas
    perto do fim de vida (capacidade final 0,17-0,30 Ah).
- Faltando: CS2_33/CS2_34 (descarga 0,5 C) e o conjunto CX2, que não estão no
  espelho.

## Não obtido

- `.mat` original de Oxford e os `.mat`/`.pkl` originais do Severson
  (bloqueados: Git LFS e data.matr.io).
