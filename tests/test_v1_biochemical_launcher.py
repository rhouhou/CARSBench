import ast

import pytest

from CARSBench.ml.v1_biochemical_launcher import check_output, replace_assignments


def test_configuration_only():
    source = "ROOT = Path('old')\nSEEDS = (11,)\ndef f(x):\n    return x * 2\n"
    result = replace_assignments(source, {"ROOT": "Path('new')", "SEEDS": "(22,)"})
    old, new = ast.parse(source), ast.parse(result)
    assert ast.dump(old.body[2]) == ast.dump(new.body[2])
    assert ast.literal_eval(new.body[1].value) == (22,)


def test_missing_assignment():
    with pytest.raises(ValueError, match="Missing"):
        replace_assignments("ROOT = 1", {"SEEDS": "(11,)"})


def test_duplicate_assignment():
    with pytest.raises(ValueError, match="Repeated"):
        replace_assignments("ROOT = 1\nROOT = 2", {"ROOT": "3"})


def test_output_protection(tmp_path):
    root = tmp_path / "frozen"
    root.mkdir()
    for path in (root, root / "new", tmp_path):
        with pytest.raises(ValueError, match="outside"):
            check_output(root, path)
    assert check_output(root, tmp_path / "new") == tmp_path / "new"
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        check_output(root, existing)
