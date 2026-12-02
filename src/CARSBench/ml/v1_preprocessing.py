"""Model-specific preprocessing for the frozen V1 experiments.

This module does not replace legacy preprocessing functions.
It reproduces the input and target transformations used by
the historical acquisition and biochemical training runners.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class V1Normalization:
    input_mean: float
    input_std: float
    target_std: float


ACQUISITION_NORMALIZATION = V1Normalization(
    input_mean=1.000867663625782,
    input_std=0.14898341368923718,
    target_std=0.045106746202851766,
)

BIOCHEMICAL_NORMALIZATION = V1Normalization(
    input_mean=1.0061562899788334,
    input_std=0.1560744426471149,
    target_std=0.04925907297029841,
)

CONVENTIONAL_MODELS = (
    "cnn",
    "bilstm",
    "unet",
    "vector8",
)

KK_MODELS = (
    "kk_supervised",
    "kk_physics",
)

MODEL_NAMES = CONVENTIONAL_MODELS + KK_MODELS

MODEL_IDENTIFIERS = {
    "cnn": "residual_cnn_v1",
    "bilstm": "bilstm_v1",
    "unet": "unet1d_v1",
    "vector8": "vector8_v1",
    "kk_supervised": "kk_carsnet_supervised_v1",
    "kk_physics": "kk_carsnet_physics_v1",
}

SPECTRAL_POINTS = 1024


def get_normalization(source_domain):
    """Use training-source statistics, never test-domain statistics."""
    if source_domain == "A_typical":
        return ACQUISITION_NORMALIZATION

    if source_domain == "H_biochemical_source":
        return BIOCHEMICAL_NORMALIZATION

    raise ValueError("Expected training source A_typical or " "H_biochemical_source.")


def _as_spectra(value, name):
    array = np.asarray(value, dtype=np.float32)

    if array.ndim != 2 or array.shape[1] != SPECTRAL_POINTS or array.shape[0] == 0:
        raise ValueError(f"{name} must have shape (batch, 1024).")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values.")

    return array


@dataclass(frozen=True)
class PreparedV1Batch:
    model_args: tuple
    target: np.ndarray | None
    observation_mask: np.ndarray
    normalization: V1Normalization
    model_name: str
    source_domain: str
    prediction_units: str


def prepare_v1_batch(
    spectrum,
    observation_mask,
    *,
    model_name,
    source_domain,
    target=None,
):
    """Prepare inputs in exactly the historical model-native units.

    Conventional models receive a standardized spectrum, without
    an explicit observation mask. KK models receive the raw spectrum
    and mask separately and normalize internally.

    Targets, when supplied, must be in original V1 Raman units.
    """

    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown V1 model: {model_name}")

    norm = get_normalization(source_domain)

    x = _as_spectra(spectrum, "spectrum")
    mask = _as_spectra(observation_mask, "observation_mask")

    if x.shape != mask.shape:
        raise ValueError("Spectrum and mask shapes differ.")

    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Observation mask must be binary.")

    y = None

    if target is not None:

        y = _as_spectra(target, "target")

        if y.shape != x.shape:
            raise ValueError("Spectrum and target shapes differ.")

        if np.any(y < 0):
            raise ValueError(
                "Frozen V1 Raman targets must be nonnegative. "
                "Do not pass mean-centered targets."
            )

    if model_name in KK_MODELS:

        args = (
            np.ascontiguousarray(x),
            np.ascontiguousarray(mask),
        )

        prediction_units = "physical"

    else:

        x = ((x - np.float32(norm.input_mean)) / np.float32(norm.input_std)).astype(
            np.float32
        )

        if model_name != "vector8":
            x = x[:, None, :]

        args = (np.ascontiguousarray(x),)

        if y is not None:
            y = (y / np.float32(norm.target_std)).astype(np.float32)

        prediction_units = "scaled"

    return PreparedV1Batch(
        model_args=args,
        target=None if y is None else np.ascontiguousarray(y),
        observation_mask=np.ascontiguousarray(mask),
        normalization=norm,
        model_name=model_name,
        source_domain=source_domain,
        prediction_units=prediction_units,
    )


def prediction_to_physical(prediction, batch):
    """Return original Raman units without clipping predictions."""

    array = np.asarray(prediction, dtype=np.float32)

    if array.ndim == 3 and array.shape[1] == 1:
        array = array[:, 0, :]

    array = _as_spectra(array, "prediction")

    if array.shape != batch.observation_mask.shape:
        raise ValueError("Prediction and input shapes differ.")

    if batch.prediction_units == "scaled":
        array = array * np.float32(batch.normalization.target_std)

    return array
