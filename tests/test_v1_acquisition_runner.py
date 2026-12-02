from pathlib import Path

import pytest

from CARSBench.ml.v1_acquisition_runner import (
    MODEL_RUNNER_VERSION,
    RUNNER_HASHES,
    fresh_output_path,
    verify_file,
)


def test_exact_runner_sources():
    root = Path(__file__).resolve().parents[1]
    directory = root / "experiments/v1/acquisition/historical"
    for version, expected in RUNNER_HASHES.items():
        verify_file(
            directory / f"a_acquisition_training_runner_v{version}.py.txt", expected
        )


def test_runner_assignments():
    assert MODEL_RUNNER_VERSION == {
        "cnn": 2,
        "bilstm": 2,
        "unet": 2,
        "vector8": 3,
        "kk_supervised": 3,
        "kk_physics": 3,
    }


def test_reject_modified_runner(tmp_path):
    path = tmp_path / "runner.py"
    path.write_text("modified")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_file(path, RUNNER_HASHES[2])


def test_output_protection(tmp_path):
    root = tmp_path / "frozen"
    root.mkdir()
    for path in (root, root / "output", tmp_path):
        with pytest.raises(ValueError, match="separate"):
            fresh_output_path(root, path)
    sibling = tmp_path / "existing"
    sibling.mkdir()
    with pytest.raises(FileExistsError):
        fresh_output_path(root, sibling)
    assert fresh_output_path(root, tmp_path / "fresh") == tmp_path / "fresh"
