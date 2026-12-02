"""Locked R5c full-window classical references, separate from historical V1."""

import hashlib
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HISTORICAL_PIN = "1c2a7cee8d2f445a5de3fc55e48c08050e114b52"
CORRECTED_PIN = "f2abc60d118f8e0a36a2432be285ee5f9f13a4a4"
LOCK_SHA256 = "b73651a860cc0492f4d78849a721f103bf5d07027a45de0bd3e2fd1793e17d9e"
_LEGACY_MEM_SHA = "2cf8b957eef5b6e733fb51face4c7b18249c8ff37d6c1e77f844a2d8d54da853"
_KK_SHA = "69755870bcce2bd4e412452af4d3f0f275fc9fadd8b34416e41047e4c4995643"
_MEM_MOMENTS_SHA = "0061df7da00163c8bd542c172919df6c3b7facee5eb3f72872940c991ba53c2d"
SOURCE_HASHES = {
    "prcars/methods/mem.py": _LEGACY_MEM_SHA,
    "prcars/methods/kk.py": _KK_SHA,
    "prcars/methods/mem_moments.py": _MEM_MOMENTS_SHA,
}
_CONFIG = {
    "A": {
        "MEM": {
            "track": "A",
            "method": "MEM",
            "base_order": 128,
            "pad": 0,
            "regularisation": 0.0,
            "sigma": 0,
            "calibration": "affine",
            "slope": 1.0066645842141995,
            "intercept": 0.018614314781852454,
            "selection_mean_rmse": 0.017156274715768742,
        },
        "KK": {
            "track": "A",
            "method": "KK",
            "base_order": 0,
            "pad": 0,
            "regularisation": 0.0,
            "sigma": 4,
            "calibration": "affine",
            "slope": 1.099062144490777,
            "intercept": 0.017965242113464498,
            "selection_mean_rmse": 0.018240188941321078,
        },
    },
    "H": {
        "MEM": {
            "track": "H",
            "method": "MEM",
            "base_order": 128,
            "pad": 0,
            "regularisation": 0.0,
            "sigma": 0,
            "calibration": "affine",
            "slope": 1.0023371247009856,
            "intercept": 0.02357431005291259,
            "selection_mean_rmse": 0.017915605079393,
        },
        "KK": {
            "track": "H",
            "method": "KK",
            "base_order": 0,
            "pad": 0,
            "regularisation": 0.0,
            "sigma": 4,
            "calibration": "affine",
            "slope": 1.077106289787207,
            "intercept": 0.022918152549300262,
            "selection_mean_rmse": 0.01970759187718344,
        },
    },
}


def measured_envelope_cheb2(intensity):

    intensity = np.asarray(intensity, dtype=np.float64)

    positive = intensity[intensity > 0]

    if len(positive) == 0:
        raise ValueError("No positive measured values")

    floor = max(1e-10, 1e-5 * float(np.median(positive)))

    log_intensity = np.log(np.maximum(intensity, floor))

    x = np.linspace(-1.0, 1.0, len(intensity))

    coefficients = np.polynomial.chebyshev.chebfit(x, log_intensity, deg=2)

    log_envelope = np.polynomial.chebyshev.chebval(x, coefficients)

    log_envelope -= np.mean(log_envelope)

    envelope = np.exp(np.clip(log_envelope, -5, 5))

    assert np.isfinite(envelope).all()
    assert np.all(envelope > 0)

    return envelope


def ratio_from_measured(y):
    # Identical envelope and positivity policy for both methods. No oracle.
    raw = y / measured_envelope_cheb2(y)
    floor = 1e-6 * max(float(raw.max()), 1e-30)
    return np.maximum(raw, floor), int(np.sum(raw < floor))


def locked_configuration(track, method):
    """Return a defensive copy; no target-domain fitting."""
    return dict(_CONFIG[track][method])


def _load_verified(checkout, relative, module_name):
    path = checkout / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[relative]:
        raise ValueError(f"Pinned source mismatch: {relative}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ClassicalReferences:
    """Use a local checkout of the exact corrected prCARS revision.

    No downloads, fitting, phase correction, or missing-window completion.
    Raw output omits the affine calibration but retains locked smoothing.
    """

    def __init__(self, checkout):
        checkout = Path(checkout).resolve()
        head = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != CORRECTED_PIN:
            raise ValueError("Wrong prCARS revision")
        for relative, expected in SOURCE_HASHES.items():
            if (
                hashlib.sha256((checkout / relative).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError(f"Pinned source mismatch: {relative}")
        self._mem = _load_verified(
            checkout, "prcars/methods/mem_moments.py", "_carsbench_mem_moments"
        ).retrieve_mem
        self._kk = _load_verified(
            checkout, "prcars/methods/kk.py", "_carsbench_pinned_kk"
        ).KramersKronig()

    def predict(
        self, axis, intensity, observation_mask, *, track, method, calibrated=True
    ):
        c = locked_configuration(track, method)
        axis = np.asarray(axis, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        mask = np.asarray(observation_mask)
        if (
            axis.shape != (1024,)
            or intensity.shape != axis.shape
            or mask.shape != axis.shape
        ):
            raise ValueError("Expected aligned 1024-bin arrays")
        if not np.all(mask == 1):
            raise ValueError("Partial-window retrieval is not supported")
        if not np.isfinite(axis).all() or not np.isfinite(intensity).all():
            raise ValueError("Nonfinite measured data")
        step = np.diff(axis)
        if np.any(step <= 0) or not np.allclose(
            step, step.mean(), rtol=1e-3, atol=1e-10
        ):
            raise ValueError("Expected uniform increasing axis")
        ratio, clipped = ratio_from_measured(intensity)
        # Reproduce the exact axis reconstruction in R5c raw_predict.
        uniform_axis = axis[0] + ((axis[-1] - axis[0]) / (len(axis) - 1)) * np.arange(
            len(axis)
        )
        if method == "MEM":
            result = self._mem(
                uniform_axis,
                ratio,
                order=c["base_order"],
                regularise=c["regularisation"],
            )["im_chi3"]
        else:
            result = -self._kk.retrieve(uniform_axis, ratio)["im_chi3"]
        if c["sigma"]:
            result = gaussian_filter1d(result, c["sigma"], axis=-1, mode="reflect")
        if calibrated:
            result = c["slope"] * result + c["intercept"]
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite reconstruction")
        return result, clipped
