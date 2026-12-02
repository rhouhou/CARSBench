"""Exact historical H training sources and source-only compatibility probes.

Do not import or execute the archived notebook cells directly. The safe probe
loads only reviewed definitions; full training execution is not provided by this module.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from CARSBench.ml.v1_preprocessing import get_normalization, prepare_v1_batch

SOURCE_HASHES = {
    "training_engine_v1.py": (
        "6a8968f59e85670de47916baacca5d80" "c2206af211f2cc18c515010b0c5a468b"
    ),
    "training_engine_v2.py": (
        "1e934f2c068e7baa24cb9561212c419e" "cc71982de3a8f990d602cba21ea05b82"
    ),
    "training_cell_source.py": (
        "faa8fec74cb20a47a7d566242d92adf0" "9d1faf9156b0f2df9c0405cb64e61140"
    ),
    "kk_original_trainer.py": (
        "d42c2f907e38f3c5ba2f89e3b9521e58" "85d7eb0fb4a88d1ef5c228f79680c4f2"
    ),
}
MODEL_SOURCES = {
    "cnn": (
        "S03/cnn_model.py",
        "f9e601c2c2ba6abaea2a7265a2603d6dcc970577781f71ab82f062939a77c874",
    ),
    "bilstm": (
        "S02/bilstm_model.py",
        "cf03fb73e444cb41c3ffdfbbf8abe0d272b4a3431b863d7f613258b209d97589",
    ),
    "unet": (
        "S06/unet_model.py",
        "71e55fa547cd937c09e16bd9a802bdaacc684be658983f89771b37eba9e58fb1",
    ),
    "vector8": (
        "S07/official_CAE_source.py",
        "8973093a87b17e26a084b5e48e5dfbcd05f52e14a11ddc657be48456cbbc41fa",
    ),
    "kk": (
        "S10/kk_original_model.py",
        "3932fe916f6752cfa3174d47f45ea7b8c937f49d694351eda2290cb7281a8228",
    ),
}
RECOVERY_SHA = "b0b7b01fe329aa2dd199dc99c3c95d65618be6fbf7ebd0b4dd16fe40d6bfa5de"
MODEL_TRAINERS = {
    "cnn": "training_engine_v1.py",
    "bilstm": "training_engine_v1.py",
    "unet": "training_engine_v2.py",
    "vector8": "training_cell_source.py",
    "kk_supervised": "kk_original_trainer.py",
    "kk_physics": "kk_original_trainer.py",
}


def verify_bytes(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Historical source checksum mismatch")
    return data


def trainer_source(source_dir, name):
    return verify_bytes(
        (Path(source_dir) / (name + ".txt")).read_bytes(), SOURCE_HASHES[name]
    )


def reviewed_helpers(source_dir, name):
    """Compile selected definitions only, never notebook top-level statements."""
    tree = ast.parse(trainer_source(source_dir, name))
    wanted = (
        {"load_xy"}
        if name.startswith("training_engine")
        else (
            {"load_batch_file", "create_model"}
            if name == "training_cell_source.py"
            else {"load_arrays"}
        )
    )
    definitions = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    if {n.name for n in definitions} != wanted:
        raise ValueError("Historical helper set differs")
    constants = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            key = node.targets[0].id
            if key in {"INPUT_MEAN", "INPUT_STD", "TARGET_STD"}:
                constants[key] = ast.literal_eval(node.value)
    ns = {
        "np": np,
        "torch": torch,
        "nn": nn,
        "device": torch.device("cpu"),
        **constants,
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), name, "exec"), ns)
    return ns


def load_model_source(path, model):
    spec = importlib.util.spec_from_file_location("historical_h_" + model, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packaged_model(name):
    if name.startswith("kk_"):
        from CARSBench.ml.kk_carsnet_chemistry import KKCARSNet

        return KKCARSNet(channels=48, knots=16)
    from CARSBench.ml.v1_acquisition_runner import packaged_model as construct

    return construct(name)


def compare_contracts(project_root, source_dir, recovery_archive):
    """Compare H source loader, architecture, outputs and loss on two spectra."""
    verify_bytes(Path(recovery_archive).read_bytes(), RECOVERY_SHA)
    batch = (
        Path(project_root)
        / "carsbench_v1_official/chemistry/source_train"
        / "H_biochemical_source/batches/batch_000.npz"
    )
    with np.load(batch, allow_pickle=False) as z:
        x, y, mask = (
            np.asarray(z[k][:2], dtype=np.float32)
            for k in ("spectrum", "raman_target", "observation_mask")
        )
    result = []
    with (
        tempfile.TemporaryDirectory(prefix="carsbench_h_sources_") as tmp,
        zipfile.ZipFile(recovery_archive) as z,
    ):
        for name, trainer in MODEL_TRAINERS.items():
            ns = reviewed_helpers(source_dir, trainer)
            key = "kk" if name.startswith("kk_") else name
            relative, digest = MODEL_SOURCES[key]
            source = verify_bytes(z.read("standalone_sources/" + relative), digest)
            path = Path(tmp) / (key + ".py")
            path.write_bytes(source)
            module = load_model_source(path, key)
            torch.manual_seed(11)
            p = prepare_v1_batch(
                x, mask, target=y, model_name=name, source_domain="H_biochemical_source"
            )
            if key == "kk":
                raw = ns["load_arrays"](batch)
                for a, b in zip(raw, (x, y, mask)):
                    np.testing.assert_array_equal(a[:2], b)
                old = module.KKCARSNet(channels=48, knots=16).eval()
            else:
                norm = get_normalization("H_biochemical_source")
                for field in ("INPUT_MEAN", "INPUT_STD", "TARGET_STD"):
                    assert ns[field] == getattr(norm, field.lower())
                if key == "vector8":
                    ns["module"] = module
                    old = ns["create_model"]().eval()
                    ox, oy = ns["load_batch_file"](batch)
                else:
                    old = {
                        "cnn": lambda module=module: module.CARSBenchCNN1D(),
                        "bilstm": lambda module=module: module.CARSBenchBiLSTM(
                            hidden_size=32, num_layers=2
                        ),
                        "unet": lambda module=module: module.CARSBenchUNet1D(
                            base_channels=8
                        ),
                    }[key]().eval()
                    ox, oy = ns["load_xy"](batch)
                old_input = ox[:2] if key == "vector8" else ox[:2, None, :]
                np.testing.assert_array_equal(old_input, p.model_args[0])
                np.testing.assert_array_equal(oy[:2], p.target)
            new = packaged_model(name).eval()
            new.load_state_dict(old.state_dict(), strict=True)
            args = tuple(torch.from_numpy(a) for a in p.model_args)
            target = torch.from_numpy(p.target)
            with torch.no_grad():
                a, b = old(*args), new(*args)
                if key == "kk":
                    from CARSBench.ml.kk_carsnet_chemistry import (
                        physics_informed_losses,
                    )

                    assert set(a) == set(b)
                    for k in a:
                        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
                    la = module.physics_informed_losses(
                        a, args[0], target, args[1], noise_scale=0.0272
                    )
                    lb = physics_informed_losses(
                        b, args[0], target, args[1], noise_scale=0.0272
                    )
                    for u, v in zip(la, lb):
                        torch.testing.assert_close(u, v, rtol=0, atol=0)
                    ma, mb = la[0], lb[0]
                    oa, ob = (
                        (ma, mb)
                        if name == "kk_supervised"
                        else (
                            ma + 0.01 * la[1] + 0.001 * la[2],
                            mb + 0.01 * lb[1] + 0.001 * lb[2],
                        )
                    )
                    diff = max(float((a[k] - b[k]).abs().max()) for k in a)
                else:
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    historical_target = torch.from_numpy(
                        np.ascontiguousarray(
                            oy[:2] if key == "vector8" else oy[:2, None, :]
                        )
                    )
                    assert a.shape == historical_target.shape
                    ma = oa = (
                        nn.functional.mse_loss(a, historical_target)
                        if key == "vector8"
                        else ((a - historical_target) ** 2).mean()
                    )
                    mb = ob = nn.functional.mse_loss(b.reshape(2, 1024), target)
                    torch.testing.assert_close(oa, ob, rtol=1e-6, atol=1e-7)
                    diff = float((a - b).abs().max())
                assert torch.isfinite(oa) and torch.isfinite(ob)
            result.append(
                {
                    "model": name,
                    "historical_trainer": trainer,
                    "samples": 2,
                    "loader_equivalent": True,
                    "strict_state_dict_compatible": True,
                    "maximum_output_difference": diff,
                    "historical_objective": float(oa),
                    "packaged_objective": float(ob),
                    "historical_normalized_mse": float(ma),
                    "packaged_normalized_mse": float(mb),
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--recovery-archive", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        "R3C_RESULTS_JSON="
        + json.dumps(
            compare_contracts(args.project_root, args.source_dir, args.recovery_archive)
        )
    )


if __name__ == "__main__":
    main()
