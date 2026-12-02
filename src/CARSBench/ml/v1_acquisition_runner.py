"""Portable entry point for the exact frozen acquisition training runners.

This wrapper leaves the historical runner bytes and protocol unchanged.
"""

import argparse
import hashlib
import importlib.util
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from CARSBench.ml.v1_preprocessing import prepare_v1_batch

MODEL_RUNNER_VERSION = {
    "cnn": 2,
    "bilstm": 2,
    "unet": 2,
    "vector8": 3,
    "kk_supervised": 3,
    "kk_physics": 3,
}
RUNNER_HASHES = {
    2: "a99781a2c8728ffd5ec7a9201c4fd7d0e4c0e85e732d1c39a2af891fcc9449cb",
    3: "f10539e8ba17ae812441290e8effacec7c9cf3b7e6bd9194329d77c676ab01f4",
}
PROTOCOL_SHA = "64eb2a38edf1d75785d3596a07f425edb00cd3012af5a802d8967a0c12b61056"


def verify_file(path, expected):
    path = Path(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def fresh_output_path(project_root, output_dir):
    root = Path(project_root).resolve()
    output = Path(output_dir).resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError(
            "Training output must be separate from the frozen project tree."
        )
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    return output


@contextmanager
def frozen_runner(project_root, source_dir, model):
    """Load a verified historical runner and redirect its data paths.

    Its original main block is not executed. The temporary source file and
    companion manifest preserve its internal source-identity check.
    """
    if not __debug__:
        raise RuntimeError("Historical checks require assertions to be enabled.")
    version = MODEL_RUNNER_VERSION[model]
    root = Path(project_root).resolve()
    base = root / "benchmark_results/v1/physics_informed"
    protocol_dir = base / "a_acquisition_protocol_freeze_v1"
    protocol_path = verify_file(protocol_dir / "locked_protocol.json", PROTOCOL_SHA)
    filename = f"a_acquisition_training_runner_v{version}.py"
    source = verify_file(Path(source_dir) / (filename + ".txt"), RUNNER_HASHES[version])
    manifest_path = (
        base
        / f"a_acquisition_training_runner_freeze_v{version}"
        / "runner_freeze_manifest.json"
    )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["runner_sha256"] != RUNNER_HASHES[version]:
        raise ValueError("Historical runner manifest mismatch.")
    if manifest["protocol_sha256"] != PROTOCOL_SHA:
        raise ValueError("Historical protocol manifest mismatch.")

    with tempfile.TemporaryDirectory(prefix="carsbench_frozen_runner_") as tmp:
        tmp = Path(tmp)
        runner_file = tmp / filename
        runner_file.write_bytes(source.read_bytes())
        (tmp / manifest_path.name).write_bytes(manifest_bytes)
        spec = importlib.util.spec_from_file_location(
            f"carsbench_frozen_acquisition_v{version}", runner_file
        )
        if spec is None or spec.loader is None:
            raise ImportError(runner_file)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        runner.ROOT = root
        runner.BASE = base
        runner.PROT_DIR = protocol_dir
        runner.PROT_PATH = protocol_path
        # No default writable historical destination.
        runner.RUN_DIR = None
        protocol = runner.config()
        yield runner, protocol


def packaged_model(name):
    if name == "cnn":
        from CARSBench.ml.cnn1d import CARSBenchCNN1D

        return CARSBenchCNN1D()
    if name == "bilstm":
        from CARSBench.ml.bilstm1d import CARSBenchBiLSTM

        return CARSBenchBiLSTM(hidden_size=32, num_layers=2)
    if name == "unet":
        from CARSBench.ml.unet1d import CARSBenchUNet1D

        return CARSBenchUNet1D(base_channels=8)
    if name == "vector8":
        from CARSBench.ml.vector8_v1 import create_vector8

        return create_vector8()
    from CARSBench.ml.kk_carsnet_acquisition import KKCARSNet

    return KKCARSNet(channels=48, knots=16)


def compare_contract(project_root, source_dir, model):
    """Read two source-training spectra, compare forward/loss, do not train."""
    device = torch.device("cpu")
    with frozen_runner(project_root, source_dir, model) as (runner, p):
        runner.seed_everything(11)
        x, y, mask = runner.load_batch(p, "source_train", 0)
        x, y, mask = x[:2], y[:2], mask[:2]
        old = runner.build_model(model, p).to(device).eval()
        new = packaged_model(model).to(device).eval()
        new.load_state_dict(old.state_dict(), strict=True)
        prepared = prepare_v1_batch(
            x, mask, target=y, model_name=model, source_domain="A_typical"
        )
        for field in ("input_mean", "input_std", "target_std"):
            if getattr(prepared.normalization, field) != p["normalization"][field]:
                raise ValueError(f"Historical normalization mismatch: {field}")
        args = tuple(torch.from_numpy(a) for a in prepared.model_args)
        target = torch.from_numpy(prepared.target)
        with torch.no_grad():
            old_loss, old_metric = runner.loss_and_metric(
                old, model, p, x, y, mask, device
            )
            if model.startswith("kk_"):
                from CARSBench.ml.kk_carsnet_acquisition import physics_informed_losses

                raw = tuple(
                    torch.from_numpy(np.ascontiguousarray(a)) for a in (x, mask)
                )
                a = old(*raw)
                b = new(*args)
                assert set(a) == set(b)
                for key in a:
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                metric, physics, prior = physics_informed_losses(
                    b, args[0], target, args[1], noise_scale=0.0272
                )
                loss = (
                    metric
                    if model == "kk_supervised"
                    else metric + 0.01 * physics + 0.001 * prior
                )
                max_diff = max(float((a[k] - b[k]).abs().max()) for k in a)
            else:
                norm = p["normalization"]
                xx = (
                    (x - np.float32(norm["input_mean"])) / np.float32(norm["input_std"])
                ).astype(np.float32)
                yy = (y / np.float32(norm["target_std"])).astype(np.float32)
                if model != "vector8":
                    xx = xx[:, None, :]
                np.testing.assert_array_equal(prepared.model_args[0], xx)
                np.testing.assert_array_equal(prepared.target, yy)
                a = old(torch.from_numpy(np.ascontiguousarray(xx))).reshape(2, 1024)
                b = new(*args).reshape(2, 1024)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                loss = metric = F.mse_loss(b, target)
                max_diff = float((a - b).abs().max())
            assert all(
                torch.isfinite(v).item() for v in (old_loss, old_metric, loss, metric)
            )
            torch.testing.assert_close(old_loss, loss, rtol=1e-6, atol=1e-8)
            torch.testing.assert_close(old_metric, metric, rtol=1e-6, atol=1e-8)
        return {
            "model": model,
            "runner_version": MODEL_RUNNER_VERSION[model],
            "samples": 2,
            "strict_state_dict_compatible": True,
            "maximum_output_difference": max_diff,
            "historical_objective": float(old_loss),
            "packaged_objective": float(loss),
            "historical_normalized_mse": float(old_metric),
            "packaged_normalized_mse": float(metric),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--runner-dir", required=True, type=Path)
    parser.add_argument("--model", choices=tuple(MODEL_RUNNER_VERSION), required=True)
    parser.add_argument("--seed", type=int, choices=(11, 22, 33), default=11)
    parser.add_argument(
        "--train", action="store_true", help="Explicitly start a fresh training run."
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.train:
        if args.output_dir is not None:
            parser.error("--output-dir requires --train")
        torch.set_num_threads(1)
        result = compare_contract(args.project_root, args.runner_dir, args.model)
        print(json.dumps(result, indent=2))
        return
    if args.output_dir is None:
        parser.error("--train requires a fresh --output-dir")
    output = fresh_output_path(args.project_root, args.output_dir)
    with frozen_runner(args.project_root, args.runner_dir, args.model) as (runner, p):
        # Verify model source before allocating a new output directory.
        runner.build_model(args.model, p)
        output.mkdir(parents=True, exist_ok=False)
        runner.RUN_DIR = output
        runner.run_training(args.model, args.seed)


if __name__ == "__main__":
    main()
