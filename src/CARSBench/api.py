from __future__ import annotations

from typing import Sequence

from CARSBench.configs.defaults import get_base_defaults
from CARSBench.datasets.batch import BatchSimulator
from CARSBench.datasets.schema import SampleBatch
from CARSBench.datasets.simulate import SampleSimulator
from CARSBench.domains import (
    DomainSampler,
    build_default_registry,
)


def _generate_dataset_legacy(
    num_samples: int = 100,
    domain_name: str = "A_typical",
    seed: int = 42,
) -> SampleBatch:
    """
    Generate a dataset from a single benchmark domain.

    Stochastic domain parameters are resolved independently for each
    sample while domain-level axis constraints remain controlled.

    Parameters
    ----------
    num_samples:
        Number of spectra to generate.

    domain_name:
        Name of the benchmark domain.

    seed:
        Global random seed controlling reproducible generation.

    Returns
    -------
    SampleBatch
        Generated spectra and associated metadata.
    """
    registry = build_default_registry()

    if domain_name not in registry.names():
        raise ValueError(
            f"Unknown domain '{domain_name}'. " f"Available: {registry.names()}"
        )

    domain_cfg = registry.get(domain_name)

    domain_sampler = DomainSampler(
        base_defaults=get_base_defaults(),
        seed=seed,
    )

    simulator = SampleSimulator(seed=seed)

    batch_sim = BatchSimulator(simulator)

    batch = batch_sim.simulate_from_domain_resolved_per_sample(
        domain_cfg=domain_cfg,
        domain_sampler=domain_sampler,
        num_samples=num_samples,
    )

    return batch


def _generate_multi_domain_dataset_legacy(
    domain_names: Sequence[str],
    samples_per_domain: int = 100,
    seed: int = 42,
) -> SampleBatch:
    """
    Generate a dataset containing multiple benchmark domains.

    Each sample receives an independently resolved stochastic
    configuration while respecting the fixed constraints of its
    corresponding domain.
    """
    registry = build_default_registry()

    for name in domain_names:
        if name not in registry.names():
            raise ValueError(
                f"Unknown domain '{name}'. " f"Available: {registry.names()}"
            )

    domain_sampler = DomainSampler(
        base_defaults=get_base_defaults(),
        seed=seed,
    )

    simulator = SampleSimulator(seed=seed)

    batch_sim = BatchSimulator(simulator)

    all_samples = []

    for domain_name in domain_names:
        domain_cfg = registry.get(domain_name)

        batch = batch_sim.simulate_from_domain_resolved_per_sample(
            domain_cfg=domain_cfg,
            domain_sampler=domain_sampler,
            num_samples=samples_per_domain,
            id_prefix=domain_name,
        )

        all_samples.extend(batch.samples)

    return SampleBatch(all_samples)


def list_domains() -> list[str]:
    """
    List available benchmark domains.
    """
    registry = build_default_registry()

    return registry.names()


def generate_dataset(
    num_samples: int = 100,
    domain_name: str = "A_typical",
    seed: int = 42,
    *,
    split: str = "default",
    start_index: int = 0,
    sampling_mode: str = "independent",
) -> SampleBatch:
    """Generate a reproducible dataset.

    Independent mode separates random streams by domain,
    split, sample index and random-stream identifier.

    Repeated calls with identical arguments reproduce the
    same samples. Use distinct split names or disjoint
    sample indices when creating separate datasets.

    Legacy mode retains the original public API behavior.
    It is not suitable for independent train/test sampling.
    """

    if sampling_mode == "legacy":
        if split != "default" or start_index != 0:
            raise ValueError("Legacy mode does not support split or start_index.")

        return _generate_dataset_legacy(num_samples, domain_name, seed)

    if sampling_mode != "independent":
        raise ValueError("Unknown sampling_mode.")

    from CARSBench._independent_generation import (
        generate_independent,
    )

    return generate_independent(
        num_samples,
        domain_name,
        seed,
        split,
        start_index,
    )


def generate_multi_domain_dataset(
    domain_names: Sequence[str],
    samples_per_domain: int = 100,
    seed: int = 42,
    *,
    split: str = "default",
    start_index: int = 0,
    sampling_mode: str = "independent",
) -> SampleBatch:
    """Generate multiple domains using explicit sampling semantics."""

    if sampling_mode == "legacy":
        if split != "default" or start_index != 0:
            raise ValueError("Legacy mode does not support split or start_index.")

        return _generate_multi_domain_dataset_legacy(
            domain_names,
            samples_per_domain,
            seed,
        )

    if sampling_mode != "independent":
        raise ValueError("Unknown sampling_mode.")

    names = list(domain_names)

    if len(set(names)) != len(names):
        raise ValueError("Duplicate domain names are not allowed.")

    samples = []

    for name in names:
        batch = generate_dataset(
            num_samples=samples_per_domain,
            domain_name=name,
            seed=seed,
            split=split,
            start_index=start_index,
            sampling_mode="independent",
        )

        samples.extend(batch.samples)

    return SampleBatch(samples)
