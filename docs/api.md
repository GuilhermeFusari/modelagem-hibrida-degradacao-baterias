# API

Rodar: `uvicorn api.main:app` (documentação interativa em `/docs`).

| rota | entrada | saída |
|---|---|---|
| `POST /predict` | CSV com `cycle` e `capacity_Ah` (opcionais: `temperature_C`, `time_s`, `ah_throughput`, `nominal_capacity_Ah`); parâmetros `nominal_capacity_Ah`, `temperature_C` | SOH atual, RUL em ciclos com faixa de 95%, curva prevista; o mecanismo dominante fica vazio sem curvas de tensão |
| `POST /simulate` | cenário: `temperature_C`, `charge_C`, `discharge_C`, `dod` | curva de SOH (célula LFP) com faixa, pelo surrogate |
| `POST /compare` | lista de 2 ou mais cenários | SOH no fim de cada um e a perda relativa ao primeiro |
| `GET /health` | nada | status, versões e se o surrogate está carregado |

Exemplo:

```bash
curl -F file=@examples/historico_exemplo.csv "localhost:8000/predict?nominal_capacity_Ah=2.0"
```
