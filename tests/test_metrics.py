import numpy as np

from degrada.metrics import coverage, crossing_cycle, rmse, rul_abs_error


def test_rmse_zero():
    assert rmse([1, 2], [1, 2]) == 0


def test_coverage():
    assert coverage([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 2, 6]) == 0.5


def test_crossing_interpolates():
    c = crossing_cycle([0, 100, 200], [1.0, 0.9, 0.7])
    assert np.isclose(c, 150)


def test_crossing_never():
    assert np.isnan(crossing_cycle([0, 1], [1.0, 0.95]))


def test_rul_error():
    assert rul_abs_error(500, 450) == 50
