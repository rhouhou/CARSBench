import numpy as np
import pytest

from CARSBench.benchmark.peak_metrics import (
    MATCH_TOLERANCE_CM,
    detect_peaks,
    match_peaks,
    peak_scores,
)


def test_frozen_peak_detection():
    signal = np.array([0.0, 1.0, 0.0, 0.8, 0.0])
    assert detect_peaks(signal, 0.5, 1).tolist() == [1, 3]


def test_frozen_peak_matching():
    axis = np.arange(10, dtype=float) * 4.0
    truth = np.array([2, 6])
    predicted = np.array([3, 6, 9])

    tp, fp, fn, distances = match_peaks(axis, truth, predicted)

    assert (tp, fp, fn) == (2, 1, 0)
    assert sorted(distances) == [0.0, 4.0]
    assert MATCH_TOLERANCE_CM == 8.0


def test_frozen_peak_scores():
    assert peak_scores(2, 1, 0) == pytest.approx((2 / 3, 1.0, 0.8))
    assert peak_scores(0, 0, 0) == (1.0, 1.0, 1.0)
    assert peak_scores(0, 1, 1) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "module_name, expected_mean, expected_std",
    [
        (
            "kk_carsnet_acquisition",
            1.000867663625782,
            0.045106746202851766,
        ),
        (
            "kk_carsnet_chemistry",
            1.0061562899788334,
            0.04925907297029841,
        ),
    ],
)
def test_frozen_kk_model(module_name, expected_mean, expected_std):
    import importlib

    torch = pytest.importorskip("torch")

    module = importlib.import_module(f"CARSBench.ml.{module_name}")

    assert module.INPUT_MEAN == expected_mean
    assert module.TARGET_STD == expected_std

    torch.manual_seed(11)

    model = module.KKCARSNet().eval()

    assert sum(p.numel() for p in model.parameters()) == 251619

    x = torch.ones(1, 1024)
    mask = torch.ones_like(x)
    mask[:, 500:] = 0

    altered = x.clone()
    altered[:, 500:] = 10

    with torch.no_grad():
        first = model(x, mask)
        second = model(altered, mask)

    assert set(first) == {"raman", "real", "clean", "cars", "envelope", "baseline"}

    for key in first:
        assert first[key].shape == (1, 1024)
        assert torch.isfinite(first[key]).all()
        torch.testing.assert_close(first[key], second[key])

    assert (first["raman"] >= 0).all()

    supervised, physics, prior = module.physics_informed_losses(
        first, x, first["raman"], mask
    )

    assert supervised.item() == 0.0
    assert physics.item() >= 0
    assert prior.item() >= 0
