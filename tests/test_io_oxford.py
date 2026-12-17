from pathlib import Path

import pandas as pd
import pytest

from degrada.io import STANDARD_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "processed" / "oxford.parquet"


@pytest.fixture(scope="module")
def df():
    if not PARQUET.exists():
        pytest.skip("rode scripts/download_oxford.py para gerar o parquet")
    return pd.read_parquet(PARQUET)


def test_columns(df):
    assert list(df.columns[: len(STANDARD_COLUMNS)]) == STANDARD_COLUMNS
    assert (df["dataset"] == "oxford").all()


def test_ranges(df):
    assert df["cell_id"].nunique() == 8
    assert (df["temperature_C"] == 40.0).all()
    assert df["nominal_capacity_Ah"].eq(0.74).all()
    assert df["capacity_Ah"].between(0.4, 0.76).all()
    assert (df["cycle"] % 100 == 0).all()
    assert df["resistance_ohm"].isna().all()


def test_monotone(df):
    for _, g in df.groupby("cell_id"):
        assert g["cycle"].is_monotonic_increasing
        assert g["ah_throughput"].is_monotonic_increasing
        assert g["time_s"].dropna().is_monotonic_increasing
        assert g["capacity_Ah"].iloc[-1] < 0.8 * g["capacity_Ah"].iloc[0] + 0.05
