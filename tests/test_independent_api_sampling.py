import numpy as np
import pytest

import CARSBench as cb
from CARSBench._independent_generation import derive_seed
from CARSBench.api import (
    _generate_dataset_legacy,
    _generate_multi_domain_dataset_legacy,
)


def assert_batch_equal(a, b):
    assert a.sample_ids() == b.sample_ids()

    assert len(a) == len(b)

    for x, y in zip(a.samples, b.samples):
        np.testing.assert_array_equal(x.axis, y.axis)
        np.testing.assert_array_equal(x.spectrum, y.spectrum)
        np.testing.assert_array_equal(x.raman_target, y.raman_target)
        np.testing.assert_array_equal(x.observation_mask, y.observation_mask)
        assert x.metadata.to_dict() == y.metadata.to_dict()


@pytest.mark.parametrize(
    "left,right",
    [
        ("A_typical", "B_high_res"),
        ("A_typical", "C_low_res"),
        ("A_typical", "D_high_noise"),
        ("A_typical", "E_calibration_shift"),
        ("A_typical", "G_system_response_shift"),
        ("A_typical", "J_compound_acquisition"),
        ("I_biochemical_target", "K_joint_ood"),
    ],
)
def test_independent_domain_targets(left, right):
    a = cb.generate_dataset(50, left, 42)
    b = cb.generate_dataset(50, right, 42)

    ta = a.stack()["raman_target"]
    tb = b.stack()["raman_target"]

    # Test all cross-pairs, not just corresponding indices.
    assert not any(np.array_equal(x, y) for x in ta for y in tb)

    seeds_a = {s.metadata.seed for s in a.samples}
    seeds_b = {s.metadata.seed for s in b.samples}

    assert len(seeds_a) == len(seeds_b) == 50
    assert seeds_a.isdisjoint(seeds_b)


def test_same_domain_independent_splits():
    a = cb.generate_dataset(10, "A_typical", 42, split="train")
    b = cb.generate_dataset(10, "A_typical", 42, split="test")

    assert set(a.sample_ids()).isdisjoint(b.sample_ids())

    assert {s.metadata.seed for s in a.samples}.isdisjoint(
        {s.metadata.seed for s in b.samples}
    )

    assert not any(
        np.array_equal(x.raman_target, y.raman_target)
        for x in a.samples
        for y in b.samples
    )


def test_deterministic_repeat():
    a = cb.generate_dataset(5, "F_window_shift", 42, split="test")
    b = cb.generate_dataset(5, "F_window_shift", 42, split="test")
    assert_batch_equal(a, b)


def test_batch_offset_invariance():
    whole = cb.generate_dataset(8, "F_window_shift", 42, split="test")

    first = cb.generate_dataset(3, "F_window_shift", 42, split="test")

    second = cb.generate_dataset(5, "F_window_shift", 42, split="test", start_index=3)

    from CARSBench.datasets.schema import SampleBatch

    assert_batch_equal(
        whole,
        SampleBatch(first.samples + second.samples),
    )


def test_domain_order_invariance():
    names = ["A_typical", "F_window_shift"]

    a = cb.generate_multi_domain_dataset(names, 4, 42, split="test")
    b = cb.generate_multi_domain_dataset(names[::-1], 4, 42, split="test")

    from CARSBench.datasets.schema import SampleBatch

    for name in names:
        expected = cb.generate_dataset(4, name, 42, split="test")

        for batch in (a, b):
            actual = SampleBatch([s for s in batch.samples if s.domain_name == name])

            assert_batch_equal(expected, actual)


def test_legacy_single_domain_unchanged():
    expected = _generate_dataset_legacy(5, "A_typical", 42)
    actual = cb.generate_dataset(
        5,
        "A_typical",
        42,
        sampling_mode="legacy",
    )
    assert_batch_equal(expected, actual)


def test_legacy_multi_domain_unchanged():
    names = ["A_typical", "B_high_res"]

    expected = _generate_multi_domain_dataset_legacy(names, 5, 42)
    actual = cb.generate_multi_domain_dataset(
        names,
        5,
        42,
        sampling_mode="legacy",
    )
    assert_batch_equal(expected, actual)


def test_legacy_seed_reuse_is_explicit():
    a = cb.generate_dataset(5, "A_typical", 42, sampling_mode="legacy")
    b = cb.generate_dataset(5, "B_high_res", 42, sampling_mode="legacy")

    np.testing.assert_array_equal(
        a.stack()["raman_target"],
        b.stack()["raman_target"],
    )


def test_configuration_and_simulation_streams():
    seeds = {
        derive_seed(42, domain, split, i, stream)
        for domain in cb.list_domains()
        for split in ("train", "test")
        for i in range(1000)
        for stream in ("config", "simulation")
    }

    assert len(seeds) == 11 * 2 * 1000 * 2
    assert all(0 <= seed < 2**128 for seed in seeds)
    assert max(seeds) > 2**64


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling_mode": "unknown"},
        {"split": ""},
        {"start_index": -1},
        {"seed": -1},
        {"num_samples": -1},
        {"sampling_mode": "legacy", "split": "train"},
        {"sampling_mode": "legacy", "start_index": 1},
    ],
)
def test_invalid_sampling_arguments(kwargs):
    with pytest.raises(ValueError):
        cb.generate_dataset(**kwargs)


def test_duplicate_domains_rejected():
    with pytest.raises(ValueError):
        cb.generate_multi_domain_dataset(["A_typical", "A_typical"])
