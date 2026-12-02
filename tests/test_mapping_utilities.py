from CARSBench.utils.mappings import merge_nested_dicts
from CARSBench.configs.resolver import (
    merge_nested_dicts as resolver_merge,
)
from CARSBench.domains.samplers import (
    merge_nested_dicts as sampler_merge,
)
from CARSBench.domains import (
    merge_nested_dicts as domain_merge,
)


def test_backward_compatible_imports():

    assert resolver_merge is merge_nested_dicts
    assert sampler_merge is merge_nested_dicts
    assert domain_merge is merge_nested_dicts


def test_recursive_nested_merge():

    base = {
        "instrument": {
            "noise": 0.1,
            "resolution": 4,
        },
        "seed": 11,
    }

    updates = {
        "instrument": {
            "noise": 0.2,
        },
        "seed": 22,
    }

    result = merge_nested_dicts(base, updates)

    assert result == {
        "instrument": {
            "noise": 0.2,
            "resolution": 4,
        },
        "seed": 22,
    }


def test_input_objects_are_not_modified():

    base = {"a": {"values": [1, 2]}}
    updates = {"b": {"values": [3, 4]}}

    result = merge_nested_dicts(base, updates)

    result["a"]["values"].append(5)
    result["b"]["values"].append(6)

    assert base == {"a": {"values": [1, 2]}}
    assert updates == {"b": {"values": [3, 4]}}


def test_scalar_and_mapping_replacement():

    assert merge_nested_dicts(
        {"a": {"b": 1}},
        {"a": 2},
    ) == {"a": 2}

    assert merge_nested_dicts(
        {"a": 1},
        {"a": {"b": 2}},
    ) == {"a": {"b": 2}}


def test_empty_mappings():

    assert merge_nested_dicts({}, {}) == {}
    assert merge_nested_dicts({"a": 1}, {}) == {"a": 1}
    assert merge_nested_dicts({}, {"a": 1}) == {"a": 1}
