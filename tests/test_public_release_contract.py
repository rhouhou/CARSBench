from pathlib import Path

import CARSBench as cb


def test_readme_domain_identifiers():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()

    domains = cb.list_domains()

    assert len(domains) == 11

    for name in domains:
        assert f"`{name}`" in readme


def test_public_api_example():
    train = cb.generate_dataset(
        num_samples=3,
        domain_name="A_typical",
        seed=42,
        split="train",
    )

    test = cb.generate_dataset(
        num_samples=3,
        domain_name="B_high_res",
        seed=42,
        split="test",
    )

    assert len(train) == len(test) == 3

    assert {s.metadata.seed for s in train.samples}.isdisjoint(
        {s.metadata.seed for s in test.samples}
    )


def test_release_version():
    assert cb.__version__ == "0.2.0"
