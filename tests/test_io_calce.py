from pathlib import Path

import pandas as pd
import pytest

from degrada.io import STANDARD_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "processed" / "calce_cs2.parquet"


@pytest.fixture(scope="module")
def df():
    if not PARQUET.exists():
        pytest.skip("rode scripts/download_calce.py para gerar o parquet")
    return pd.read_parquet(PARQUET)


def test_columns(df):
    assert list(df.columns[: len(STANDARD_COLUMNS)]) == STANDARD_COLUMNS
    assert (df["dataset"] == "calce_cs2").all()


def test_ranges(df):
    assert set(df["cell_id"]) == {"CS2_35", "CS2_36", "CS2_37", "CS2_38"}
    assert (df["nominal_capacity_Ah"] == 1.1).all()
    assert df["capacity_Ah"].between(0.1, 1.2).all()
    assert df["resistance_ohm"].dropna().between(0.03, 0.3).all()
    assert df["qc_ok"].mean() > 0.95


def test_monotone(df):
    for _, g in df.groupby("cell_id"):
        assert len(g) > 800
        assert g["cycle"].is_monotonic_increasing
        assert g["ah_throughput"].is_monotonic_increasing
        assert g["time_s"].is_monotonic_increasing
        assert g["capacity_Ah"].iloc[-20:].mean() < 0.5 * g["capacity_Ah"].iloc[:20].mean()
