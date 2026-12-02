"""Frozen CARSBench V1 peak-scoring primitives."""

from scipy.signal import find_peaks

PROMINENCE_FRACTION = 0.15

MIN_SEPARATION_CM = 10.0

MATCH_TOLERANCE_CM = 8.0


def detect_peaks(signal, threshold, distance_bins):
    indices, _ = find_peaks(signal, prominence=threshold, distance=distance_bins)
    return indices


def match_peaks(axis, truth, predicted):
    """
    Greedy closest-distance, one-to-one matching.
    Only pairs separated by <=8 cm^-1 are eligible.
    """
    candidates = []

    for ti, true_index in enumerate(truth):
        for pi, predicted_index in enumerate(predicted):
            distance = abs(float(axis[true_index]) - float(axis[predicted_index]))

            if distance <= MATCH_TOLERANCE_CM:
                candidates.append((distance, ti, pi))

    candidates.sort()

    used_true = set()
    used_predicted = set()
    matched_distances = []

    for distance, ti, pi in candidates:
        if ti in used_true or pi in used_predicted:
            continue

        used_true.add(ti)
        used_predicted.add(pi)
        matched_distances.append(distance)

    tp = len(matched_distances)
    fp = len(predicted) - tp
    fn = len(truth) - tp

    return tp, fp, fn, matched_distances


def peak_scores(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if tp == fp == fn == 0:
        return 1.0, 1.0, 1.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1
