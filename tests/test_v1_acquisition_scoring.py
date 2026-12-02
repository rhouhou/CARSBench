import numpy as np
import pytest

from CARSBench.benchmark.v1_acquisition_scoring import (
    pearson_rows,
    reference_peaks,
    score_acquisition,
)


def test_constant_prediction_pearson_is_undefined():
    a = np.arange(10, dtype=np.float32)[None, :]
    assert np.isnan(pearson_rows(a, np.ones_like(a))[0])


def test_exact_reconstruction():
    axis = np.arange(21, dtype=np.float32)[None, :] * 3
    y = np.exp(-(((axis - 30) / 5) ** 2))
    refs = reference_peaks(axis, y)
    row = score_acquisition(axis, y, y, ["a"], "cnn", 11, 0.1, refs)[0]
    assert row["normalized_raman_mse"] == 0
    assert row["tp"] == 1 and row["fp"] == row["fn"] == 0
    assert row["f1"] == 1
    assert row["pearson"] == pytest.approx(1.0)


def test_physical_and_normalized_errors():
    axis = np.arange(21, dtype=np.float32)[None, :] * 3
    y = np.zeros_like(axis)
    row = score_acquisition(
        axis, y, y + 0.25, ["a"], "cnn", 11, 0.5, reference_peaks(axis, y)
    )[0]
    assert row["normalized_raman_mse"] == pytest.approx(0.25)
    assert row["physical_raman_rmse"] == pytest.approx(0.25)
    assert np.isnan(row["pearson"])
