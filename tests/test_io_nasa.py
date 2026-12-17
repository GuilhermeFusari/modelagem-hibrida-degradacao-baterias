from pathlib import Path

import pandas as pd
import pytest

from degrada.io import STANDARD_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "processed" / "nasa_pcoe.parquet"


@pytest.fixture(scope="module")
def df():
    if not PARQUET.exists():
        pytest.skip("rode scripts/download_nasa.py para gerar o parquet")
    return pd.read_parquet(PARQUET)


def test_columns(df):
    assert list(df.columns[: len(STANDARD_COLUMNS)]) == STANDARD_COLUMNS
    assert (df["dataset"] == "nasa_pcoe").all()


def test_ranges(df):
    assert df["cell_id"].nunique() >= 4
    assert {"B0005", "B0006", "B0007", "B0018"} <= set(df["cell_id"])
    assert set(df["temperature_C"].unique()) <= {4.0, 22.0, 24.0, 43.0, 44.0}
    assert (df["nominal_capacity_Ah"] == 2.0).all()
    assert df["capacity_Ah"].between(0, 3).all()
    ok = df[df["qc_ok"]]
    assert ok["capacity_Ah"].between(0.5, 2.2).all()
    r = df["resistance_ohm"].dropna()
    assert r.between(0, 1).all()


def test_monotone(df):
    for _, g in df.groupby("cell_id"):
        assert g["cycle"].is_monotonic_increasing
        assert g["ah_throughput"].is_monotonic_increasing
        assert g["time_s"].dropna().is_monotonic_increasing


def test_b0005_fade(df):
    g = df[df["cell_id"] == "B0005"]
    assert len(g) == 168
    assert g["capacity_Ah"].iloc[0] == pytest.approx(1.856, abs=1e-3)
    assert g["capacity_Ah"].iloc[-1] < 1.4
