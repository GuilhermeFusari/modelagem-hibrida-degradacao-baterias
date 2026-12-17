"""API do degrada (Fase 5). Rodar: uvicorn api.main:app --reload"""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from degrada import service

app = FastAPI(title="degrada", version="0.1.0",
              description="Saúde (SOH) e vida útil restante (RUL) de células de lítio")


class Scenario(BaseModel):
    temperature_C: float = Field(25, ge=-20, le=60)
    charge_C: float = Field(1.0, gt=0, le=6)
    discharge_C: float = Field(1.0, gt=0, le=6)
    dod: float = Field(1.0, gt=0, le=1)


@app.get("/health")
def health():
    return service.health()


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  nominal_capacity_Ah: float | None = Query(None, gt=0),
                  temperature_C: float = Query(25.0)):
    raw = await file.read()
    try:
        df = service.read_history(raw, nominal_capacity_Ah, temperature_C)
        r = service.predict_from_history(df)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    c = r["curva"]
    r["curva"] = c.astype(object).where(c.notna(), None).to_dict(orient="list")
    return r


@app.post("/simulate")
def simulate(sc: Scenario):
    return service.simulate_scenario(**sc.model_dump())


@app.post("/compare")
def compare(scenarios: list[Scenario]):
    if len(scenarios) < 2:
        raise HTTPException(422, "mande pelo menos dois cenários")
    return service.compare_scenarios([s.model_dump() for s in scenarios])
