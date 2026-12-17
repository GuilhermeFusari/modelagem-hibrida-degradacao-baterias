from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from degrada.io import STANDARD_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "processed" / "severson.parquet"
QDLIN = ROOT / "data" / "processed" / "severson_qdlin.npz"


@pytest.fixture(scope="module")
def df():
    if not PARQUET.exists():
        pytest.skip("rode scripts/download_severson.py para gerar o parquet")
    return pd.read_parquet(PARQUET)


def test_columns(df):
    assert list(df.columns[: len(STANDARD_COLUMNS)]) == STANDARD_COLUMNS
    assert {"batch", "cycle_life", "split", "qc_ok"} <= set(df.columns)


def test_ranges(df):
    assert df["cell_id"].nunique() == 124
    assert set(df["batch"]) == {"2017-05-12", "2017-06-30", "2018-04-12"}
    assert (df["temperature_C"] == 30.0).all()
    ok = df[df["qc_ok"]]
    assert ok["capacity_Ah"].between(0.85, 1.12).all()
    assert df["resistance_ohm"].between(0.005, 0.05).mean() > 0.99
    life = df.groupby("cell_id")["cycle_life"].first()
    assert life.between(140, 2300).all()
    assert (df.groupby("cell_id")["cycle"].max() <= life).all()


def test_monotone(df):
    for _, g in df.groupby("cell_id"):
        assert g["cycle"].is_monotonic_increasing
        assert g["ah_throughput"].is_monotonic_increasing


def test_qdlin():
    if not QDLIN.exists():
        pytest.skip("rode scripts/download_severson.py para gerar o npz")
    z = np.load(QDLIN)
    q = z["qdlin_Ah"]
    assert q.shape == (124, 2, 1000)
    assert z["voltage_V"][0] == pytest.approx(3.5) and z["voltage_V"][-1] == pytest.approx(2.0)
    assert np.all(q[:, :, -1] > 0.8)
    # feature classica de Severson: log var(Q100 - Q10) correlaciona com log da vida
    v = np.log10(np.var(q[:, 1] - q[:, 0], axis=1))
    r = np.corrcoef(v, np.log10(z["cycle_life"]))[0, 1]
    assert r < -0.85
