"""Locked internal H/I/K Raman and peak metrics (frozen V1)."""

import math
from dataclasses import dataclass

import numpy as np

from CARSBench.benchmark.peak_metrics import (
    MIN_SEPARATION_CM,
    PROMINENCE_FRACTION,
    detect_peaks,
    match_peaks,
    peak_scores,
)


@dataclass(frozen=True)
class Reference:
    axis: np.ndarray
    target: np.ndarray
    centered: np.ndarray
    power: np.ndarray
    peaks: tuple
    thresholds: np.ndarray
    distances: np.ndarray
    sample_ids: tuple
    target_std: float


def prepare_reference(axis, target, sample_ids, target_std):
    """Use targets only to define locked evaluation quantities, not inference."""
    axis = np.asarray(axis, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    ids = tuple(str(i) for i in sample_ids)
    if (
        axis.ndim != 2
        or axis.shape != target.shape
        or len(axis) == 0
        or axis.shape[1] < 2
        or len(ids) != len(axis)
        or len(set(ids)) != len(ids)
        or not np.isfinite(axis).all()
        or not np.isfinite(target).all()
        or not np.all(np.diff(axis, axis=1) > 0)
        or not np.isfinite(target_std)
        or target_std <= 0
    ):
        raise ValueError("Invalid reference arrays, sample IDs or target scale")
    peaks = []
    thresholds = np.empty(len(axis), dtype=np.float64)
    distances = np.empty(len(axis), dtype=np.int32)
    for i, (a, y) in enumerate(zip(axis, target)):
        step = float(np.median(np.diff(a)))
        distance = max(1, int(math.ceil(MIN_SEPARATION_CM / step)))
        threshold = max(
            0.0,
            PROMINENCE_FRACTION * (np.percentile(y, 95) - np.percentile(y, 5)),
        )
        thresholds[i] = threshold
        distances[i] = distance
        peaks.append(detect_peaks(y, threshold, distance))
    y64 = target.astype(np.float64)
    centered = y64 - y64.mean(axis=1, keepdims=True)
    power = np.sum(centered**2, axis=1)
    if not np.all(power > 0):
        raise ValueError("Constant reference spectrum requires review")
    return Reference(
        axis,
        y64,
        centered,
        power,
        tuple(peaks),
        thresholds,
        distances,
        ids,
        float(target_std),
    )


def score_predictions(reference, prediction, sample_ids, model, seed):
    """Return samplewise metrics and seed-level micro-aggregated metrics."""
    p = np.asarray(prediction, dtype=np.float32)
    ids = tuple(str(i) for i in sample_ids)
    if (
        p.shape != reference.target.shape
        or ids != reference.sample_ids
        or not np.isfinite(p).all()
    ):
        raise ValueError("Prediction shape, alignment or finiteness mismatch")
    p64 = p.astype(np.float64)
    error = p64 - reference.target
    mse = np.mean(error**2, axis=1) / reference.target_std**2
    rmse = np.sqrt(np.mean(error**2, axis=1))
    centered = p64 - p64.mean(axis=1, keepdims=True)
    denominator = np.sqrt(reference.power * np.sum(centered**2, axis=1))
    if not np.all(denominator > 0):
        raise ValueError("Constant prediction requires review")
    pearson = np.clip(
        np.sum(reference.centered * centered, axis=1) / denominator, -1.0, 1.0
    )
    rows = []
    total_position_error = 0.0
    for i, y in enumerate(p):
        predicted = detect_peaks(
            y, float(reference.thresholds[i]), int(reference.distances[i])
        )
        truth = reference.peaks[i]
        tp, fp, fn, matched = match_peaks(reference.axis[i], truth, predicted)
        if tp + fn != len(truth):
            raise RuntimeError("Invalid peak matching")
        precision, recall, f1 = peak_scores(tp, fp, fn)
        position_error = float(sum(matched))
        total_position_error += position_error
        rows.append(
            {
                "sample_id": ids[i],
                "model": model,
                "seed": int(seed),
                "normalized_raman_mse": float(mse[i]),
                "physical_raman_rmse": float(rmse[i]),
                "raman_pearson": float(pearson[i]),
                "n_true_peaks": len(truth),
                "n_predicted_peaks": len(predicted),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "matched_position_error_sum_cm1": position_error,
            }
        )
    tp, fp, fn = (sum(int(row[k]) for row in rows) for k in ("tp", "fp", "fn"))
    precision, recall, f1 = peak_scores(tp, fp, fn)
    summary = {
        "model": model,
        "seed": int(seed),
        "normalized_raman_mse": float(np.mean(mse)),
        "mean_physical_raman_rmse": float(np.mean(rmse)),
        "mean_raman_pearson": float(np.mean(pearson)),
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(f1),
        "mean_matched_peak_position_error_cm1": (
            total_position_error / tp if tp > 0 else None
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "reference_peaks": tp + fn,
        "predicted_peaks": tp + fp,
        "samples": len(rows),
    }
    return rows, summary
