import numpy as np
import pytest

from CARSBench.benchmark.v1_scoring import prepare_reference, score_predictions


def example():
    axis = np.tile(np.arange(32, dtype=np.float32) * 4, (2, 1))
    target = np.zeros_like(axis)
    target[0, [5, 15]] = [1, 0.8]
    target[1, 8] = 1
    return axis, target, ["a", "b"]


def test_exact_reconstruction():
    axis, target, ids = example()
    ref = prepare_reference(axis, target, ids, 0.5)
    frame, summary = score_predictions(ref, target, ids, "test", 11)
    assert summary["normalized_raman_mse"] == 0
    assert summary["mean_raman_pearson"] == pytest.approx(1)
    assert summary["micro_f1"] == 1
    assert summary["tp"] == 3
    assert [row["sample_id"] for row in frame] == ids


def test_scale_only_metrics():
    axis, target, ids = example()
    ref = prepare_reference(axis, target, ids, 0.5)
    frame, _ = score_predictions(ref, target * 2, ids, "test", 11)
    np.testing.assert_allclose(
        [row["normalized_raman_mse"] for row in frame],
        np.mean(target.astype(float) ** 2, axis=1) / 0.25,
    )
    np.testing.assert_allclose([row["raman_pearson"] for row in frame], 1)


def test_micro_not_mean_f1():
    axis, target, ids = example()
    pred = target.copy()
    pred[1, 8] = 0
    pred[1, 20] = 1
    frame, summary = score_predictions(
        prepare_reference(axis, target, ids, 1), pred, ids, "test", 11
    )
    assert summary["tp"] == 2
    assert summary["fp"] == summary["fn"] == 1
    assert summary["micro_f1"] == pytest.approx(2 / 3)
    assert np.mean([row["f1"] for row in frame]) == 0.5


def test_misalignment_rejected():
    axis, target, ids = example()
    ref = prepare_reference(axis, target, ids, 1)
    with pytest.raises(ValueError, match="alignment"):
        score_predictions(ref, target, ids[::-1], "test", 11)


def test_constant_prediction_rejected():
    axis, target, ids = example()
    ref = prepare_reference(axis, target, ids, 1)
    with pytest.raises(ValueError, match="Constant prediction"):
        score_predictions(ref, np.zeros_like(target), ids, "test", 11)
