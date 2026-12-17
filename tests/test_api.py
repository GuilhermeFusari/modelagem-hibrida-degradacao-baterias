import numpy as np
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def _csv():
    cyc = np.arange(0, 400, 10)
    cap = 2.0 * (1 - 0.00025 * cyc ** 0.9) + np.random.default_rng(0).normal(0, 0.002, len(cyc))
    return "cycle,capacity_Ah\n" + "\n".join(f"{c},{q:.5f}" for c, q in zip(cyc, cap))


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict():
    r = client.post("/predict", files={"file": ("h.csv", _csv(), "text/csv")},
                    params={"nominal_capacity_Ah": 2.0})
    assert r.status_code == 200, r.text
    j = r.json()
    assert 0.8 < j["soh_atual"] < 1.0
    assert j["rul_ciclos"]["mid"] is None or j["rul_ciclos"]["mid"] > 0


def test_predict_bad_csv():
    r = client.post("/predict", files={"file": ("h.csv", "a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422
