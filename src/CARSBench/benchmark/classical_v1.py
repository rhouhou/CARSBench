"""Pinned historical prCARS phase-retrieval interface."""

import hashlib
import importlib.util
from pathlib import Path

PRCARS_COMMIT = "1c2a7cee8d2f445a5de3fc55e48c08050e114b52"

SOURCE_HASHES = {
    "kk.py": ("69755870bcce2bd4e412452af4d3f0" "f275fc9fadd8b34416e41047e4c4995643"),
    "mem.py": ("2cf8b957eef5b6e733fb51face4c7b18" "249c8ff37d6c1e77f844a2d8d54da853"),
}


def verified_method_paths(prcars_root):
    root = Path(prcars_root)
    paths = {}

    for name, expected in SOURCE_HASHES.items():
        path = root / "prcars" / "methods" / name

        if not path.is_file():
            raise FileNotFoundError(path)

        actual = hashlib.sha256(path.read_bytes()).hexdigest()

        if actual != expected:
            raise ValueError(f"Historical prCARS checksum mismatch: {path}")

        paths[name] = path

    return paths


def _load_class(path, name, class_name):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return getattr(module, class_name)


def load_classical_retrieval(prcars_root):
    """Load exact historical implementations from an explicit checkout."""

    paths = verified_method_paths(prcars_root)

    kk = _load_class(
        paths["kk.py"],
        "carsbench_historical_kk",
        "KramersKronig",
    )

    mem = _load_class(
        paths["mem.py"],
        "carsbench_historical_mem",
        "MaximumEntropy",
    )

    return kk, mem
