"""Versioned independent sampling for the public API.

The frozen official V1 generator is not modified here.
"""

import hashlib
import json
import operator
import re

from CARSBench.configs.defaults import get_base_defaults
from CARSBench.datasets.schema import SampleBatch
from CARSBench.datasets.simulate import SampleSimulator
from CARSBench.domains import DomainSampler, build_default_registry

SEED_POLICY = "carsbench_api_independent_v1"


def nonnegative_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer.")

    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer.") from exc

    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")

    return value


def derive_seed(master_seed, domain, split, index, stream):
    """Derive a deterministic 128-bit seed without 32-bit reduction."""

    payload = json.dumps(
        [
            SEED_POLICY,
            int(master_seed),
            domain,
            split,
            int(index),
            stream,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")

    return int.from_bytes(
        hashlib.blake2b(
            payload,
            digest_size=16,
        ).digest(),
        byteorder="little",
    )


def generate_independent(
    num_samples,
    domain_name,
    seed,
    split,
    start_index,
):
    num_samples = nonnegative_integer(num_samples, "num_samples")
    seed = nonnegative_integer(seed, "seed")
    start_index = nonnegative_integer(start_index, "start_index")

    if not isinstance(split, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", split
    ):
        raise ValueError("Invalid split identifier.")

    registry = build_default_registry()

    if domain_name not in registry.names():
        raise ValueError(
            f"Unknown domain {domain_name!r}. " f"Available: {registry.names()}"
        )

    domain = registry.get(domain_name)

    sampler = DomainSampler(
        base_defaults=get_base_defaults(),
        seed=derive_seed(seed, domain_name, split, 0, "sampler"),
    )

    simulator = SampleSimulator(
        seed=derive_seed(seed, domain_name, split, 0, "simulator")
    )

    # Keep one physical axis per domain and master seed,
    # independent of the requested split and sample offset.
    template = sampler.resolve(
        domain=domain,
        seed=derive_seed(seed, domain_name, "", 0, "axis_template"),
    )

    axis_override = {"axis": template.resolved.get("axis", {})}

    samples = []

    for index in range(start_index, start_index + num_samples):
        config_seed = derive_seed(seed, domain_name, split, index, "config")

        simulation_seed = derive_seed(seed, domain_name, split, index, "simulation")

        spec = sampler.resolve_with_overrides(
            domain=domain,
            section_overrides=axis_override,
            seed=config_seed,
        )

        prefix = domain_name if split == "default" else f"{domain_name}_{split}"

        sample = simulator.simulate_sample(
            domain_spec=spec,
            sample_id=f"{prefix}_{index:06d}",
            seed=simulation_seed,
            generator="frequency",
            include_latents=True,
        )

        sample.metadata.parameters["api_random_streams"] = {
            "policy": SEED_POLICY,
            "master_seed": seed,
            "split": split,
            "sample_index": index,
            "config_seed_hex": f"{config_seed:032x}",
            "simulation_seed_hex": f"{simulation_seed:032x}",
        }

        samples.append(sample)

    return SampleBatch(samples)
