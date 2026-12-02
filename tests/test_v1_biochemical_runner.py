from pathlib import Path

import pytest

from CARSBench.ml.v1_biochemical_runner import (
    MODEL_TRAINERS,
    SOURCE_HASHES,
    reviewed_helpers,
    trainer_source,
)

SOURCE_DIR = (
    Path(__file__).resolve().parents[1] / "experiments/v1/biochemistry/historical"
)


@pytest.mark.parametrize("name", list(SOURCE_HASHES))
def test_exact_training_sources(name):
    assert trainer_source(SOURCE_DIR, name)
    assert reviewed_helpers(SOURCE_DIR, name)


def test_six_training_configurations():
    assert len(MODEL_TRAINERS) == 6
    assert MODEL_TRAINERS["cnn"] == MODEL_TRAINERS["bilstm"]
    assert MODEL_TRAINERS["kk_supervised"] == MODEL_TRAINERS["kk_physics"]


def test_modified_source_rejected(tmp_path):
    (tmp_path / "training_engine_v1.py.txt").write_text(
        "raise RuntimeError('must not execute')"
    )
    with pytest.raises(ValueError, match="checksum"):
        reviewed_helpers(tmp_path, "training_engine_v1.py")
