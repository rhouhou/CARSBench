"""Prepare isolated H training jobs using the checksum-verified V1 trainers."""

import argparse
import ast
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

MODEL_PATHS = {
    "cnn": "source_recovery/cnn1d.py",
    "bilstm": (
        "benchmark_results/v1/multimodel_benchmark/" "training_interface_v1/bilstm1d.py"
    ),
    "unet": (
        "benchmark_results/v1/multimodel_benchmark/" "training_interface_v1/unet1d.py"
    ),
    "vector8": "vector_source/CAE.py",
    "kk": (
        "benchmark_results/v1/physics_informed/"
        "kk_carsnet_architecture_smoke_v1/kk_carsnet_model_v1.py"
    ),
}
DATA = Path("carsbench_v1_official/chemistry")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def replace_assignments(source, replacements):
    """Change only explicitly named top-level configuration assignments."""
    tree = ast.parse(source)
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = node.targets[0]
            if isinstance(name, ast.Name) and name.id in replacements:
                if name.id in seen:
                    raise ValueError(f"Repeated assignment: {name.id}")
                seen.add(name.id)
                node.value = ast.parse(replacements[name.id], mode="eval").body
    if seen != set(replacements):
        raise ValueError(f"Missing assignments: {set(replacements) - seen}")
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree) + "\n"
    compile(result, "isolated_trainer.py", "exec")
    return result


def check_output(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Output must be outside the frozen project tree")
    if output.exists():
        raise FileExistsError(output)
    return output


def prepare(project_root, source_dir, recovery_archive, output, model, seed, device):
    """Stage verified sources and input links without training."""
    from CARSBench.ml.v1_biochemical_runner import (
        MODEL_SOURCES,
        MODEL_TRAINERS,
        RECOVERY_SHA,
        trainer_source,
        verify_bytes,
    )

    root = Path(project_root).resolve(strict=True)
    output = check_output(root, output)
    if model not in MODEL_TRAINERS or seed not in (11, 22, 33):
        raise ValueError("Unknown model or seed")
    if device != "cuda":
        raise ValueError("Full historical jobs require CUDA in this launcher")
    if digest(recovery_archive) != RECOVERY_SHA:
        raise ValueError("Recovery archive checksum mismatch")
    name = MODEL_TRAINERS[model]
    original = trainer_source(source_dir, name)
    key = "kk" if model.startswith("kk_") else model
    # The conventional root locator requires cnn1d.py even for other models.
    source_keys = {"cnn", key}
    model_bytes = {}
    with zipfile.ZipFile(recovery_archive) as archive:
        for k in sorted(source_keys):
            rel, expected = MODEL_SOURCES[k]
            model_bytes[k] = verify_bytes(
                archive.read("standalone_sources/" + rel), expected
            )
    inputs = {}
    for split, expected in (("source_train", 100), ("source_validation", 10)):
        rel = DATA / split / "H_biochemical_source/batches"
        actual = (root / rel).resolve(strict=True)
        batches = sorted(actual.glob("batch_*.npz"))
        if len(batches) != expected or not actual.is_relative_to(root):
            raise ValueError(f"Unexpected source dataset: {split}")
        inputs[str(rel)] = {"path": str(actual), "batches": len(batches)}
    output.mkdir(parents=True, exist_ok=False)
    work = Path(tempfile.mkdtemp(prefix="carsbench_h_job_"))
    (output / "benchmark_results").mkdir()
    (work / "benchmark_results").symlink_to(
        output / "benchmark_results", target_is_directory=True
    )
    for rel, item in inputs.items():
        dest = work / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(item["path"], target_is_directory=True)
    for k, data in model_bytes.items():
        dest = work / MODEL_PATHS[k]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (output / "historical_trainer.py.txt").write_bytes(original)
    runner = work / "isolated_trainer.py"
    replacements = {}
    args = []
    if key == "vector8":
        replacements = {
            "ROOT": f"Path({str(work)!r})",
            "MODEL_SOURCE": f"Path({str(work / MODEL_PATHS[key])!r})",
            "SEEDS": repr((seed,)),
        }
        snapshot = work / "benchmark_results/v1/multimodel_benchmark"
        snapshot = snapshot / "vector8_training_v1/training_cell_source.py"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(original)
    elif key == "kk":
        replacements = {
            "ROOT": f"Path({str(work)!r})",
            "MODE": repr(model.removeprefix("kk_")),
            "SEED": repr(seed),
            "STOP_EPOCH": "20",
        }
        snapshot = work / "benchmark_results/v1/physics_informed"
        snapshot = snapshot / "kk_carsnet_training_v1/train_kk_carsnet_v1.py"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(original)
    else:
        args = [
            "--mode",
            "train",
            "--model",
            model,
            "--seed",
            str(seed),
            "--device",
            device,
            "--epochs",
            "20",
            "--batch-size",
            "64",
        ]
    text = (
        replace_assignments(original, replacements)
        if replacements
        else original.decode()
    )
    compile(text, str(runner), "exec")
    runner.write_text(text)
    (output / "isolated_trainer.py.txt").write_text(text)
    command = [sys.executable, str(runner), *args]
    plan = {
        "model": model,
        "seed": seed,
        "device": device,
        "work": str(work),
        "output": str(output),
        "command": command,
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "adapted_sha256": digest(runner),
        "input_links": inputs,
        "changed_assignments": sorted(replacements),
        "training_executed": False,
        "input_batch_hashes_verified": False,
    }
    (output / "launch_plan.json").write_text(json.dumps(plan, indent=2))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project-root", "source-dir", "recovery-archive", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    plan = prepare(
        args.project_root,
        args.source_dir,
        args.recovery_archive,
        args.output,
        args.model,
        args.seed,
        "cuda",
    )
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == "__main__":
    main()
