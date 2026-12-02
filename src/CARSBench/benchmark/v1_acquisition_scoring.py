"""Historical acquisition metrics: full-axis scoring, including Domain F."""

import math

import numpy as np

from CARSBench.benchmark.peak_metrics import detect_peaks, match_peaks, peak_scores


def reference_peaks(axis, targets):
    """Freeze reference-dependent prominence and separation for each spectrum."""
    axis = np.asarray(axis, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if axis.shape != targets.shape or axis.ndim != 2 or axis.shape[1] < 2:
        raise ValueError("Invalid reference shape")
    if not np.isfinite(targets).all() or not np.isfinite(axis).all():
        raise ValueError("Nonfinite reference")
    if not np.all(np.diff(axis, axis=1) > 0):
        raise ValueError("Axis must increase")
    result = []
    for a, y in zip(axis, targets):
        distance = max(1, int(math.ceil(10.0 / float(np.median(np.diff(a))))))
        threshold = max(0.0, 0.15 * (np.percentile(y, 95) - np.percentile(y, 5)))
        result.append((detect_peaks(y, threshold, distance), threshold, distance))
    return result


def pearson_rows(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    numerator = (a * b).sum(axis=1)
    denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(a), np.nan),
        where=denominator > 1e-12,
    )


def score_acquisition(axis, target, pred, ids, model, seed, target_std, refs):
    """Return the original acquisition samplewise metric schema."""
    axis = np.asarray(axis, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    if not (axis.shape == target.shape == pred.shape):
        raise ValueError("Shape mismatch")
    if len(ids) != len(pred) or len(refs) != len(pred):
        raise ValueError("Reference or ID length mismatch")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs")
    if not np.isfinite(pred).all() or not np.isfinite(target_std) or target_std <= 0:
        raise ValueError("Invalid prediction or normalization")
    error = pred.astype(np.float64) - target.astype(np.float64)
    mse = np.mean((error / target_std) ** 2, axis=1)
    rmse = np.sqrt(np.mean(error**2, axis=1))
    pearson = pearson_rows(target, pred)
    rows = []
    for i, (truth, threshold, distance) in enumerate(refs):
        peaks = detect_peaks(pred[i], float(threshold), int(distance))
        tp, fp, fn, matched = match_peaks(axis[i], truth, peaks)
        precision, recall, f1 = peak_scores(tp, fp, fn)
        rows.append(
            {
                "sample_id": str(ids[i]),
                "model": model,
                "seed": int(seed),
                "normalized_raman_mse": float(mse[i]),
                "physical_raman_rmse": float(rmse[i]),
                "pearson": float(pearson[i]),
                "n_true_peaks": len(truth),
                "n_predicted_peaks": len(peaks),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "matched_position_error_sum_cm1": float(sum(matched)),
            }
        )
    return rows
