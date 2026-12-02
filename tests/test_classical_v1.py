import pytest

from CARSBench.benchmark.classical_v1 import (
    verified_method_paths,
)


def test_missing_historical_checkout(tmp_path):
    with pytest.raises(FileNotFoundError):
        verified_method_paths(tmp_path)


def test_tampered_historical_source(tmp_path):
    methods = tmp_path / "prcars" / "methods"
    methods.mkdir(parents=True)

    (methods / "kk.py").write_text("modified implementation")

    with pytest.raises(ValueError, match="checksum mismatch"):
        verified_method_paths(tmp_path)
