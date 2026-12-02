import numpy as np
import pytest

from CARSBench.benchmark.v1_classical_references import (
    ClassicalReferences,
    locked_configuration,
    ratio_from_measured,
)


def fixture_reference():
    ref = ClassicalReferences.__new__(ClassicalReferences)
    ref._mem = lambda axis, ratio, **kwargs: {"im_chi3": np.zeros_like(axis)}
    return ref


def test_configuration_copy():
    conf = locked_configuration("A", "MEM")
    conf["base_order"] = 1
    assert locked_configuration("A", "MEM")["base_order"] == 128


def test_pure_nrb_preprocessing():
    ratio, n = ratio_from_measured(np.ones(1024))
    np.testing.assert_array_equal(ratio, np.ones(1024))
    assert n == 0


@pytest.mark.parametrize("track", ["A", "H"])
def test_calibration_distinct(track):
    ref = fixture_reference()
    axis = np.linspace(400, 3200, 1024)
    y = np.ones(1024)
    raw, _ = ref.predict(axis, y, y, track=track, method="MEM", calibrated=False)
    cal, _ = ref.predict(axis, y, y, track=track, method="MEM")
    np.testing.assert_array_equal(raw, np.zeros(1024))
    np.testing.assert_array_equal(
        cal, np.full(1024, locked_configuration(track, "MEM")["intercept"])
    )


def test_reject_partial_observation():
    ref = fixture_reference()
    axis = np.linspace(400, 3200, 1024)
    mask = np.ones(1024)
    mask[0] = 0
    with pytest.raises(ValueError, match="Partial-window"):
        ref.predict(axis, np.ones(1024), mask, track="A", method="MEM")


def test_reject_invalid_intensity():
    ref = fixture_reference()
    with pytest.raises(ValueError, match="No positive"):
        ref.predict(
            np.linspace(400, 3200, 1024),
            np.zeros(1024),
            np.ones(1024),
            track="A",
            method="MEM",
        )
