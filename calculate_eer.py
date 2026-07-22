import numpy as np


def compute_eer(target_scores, nontarget_scores):
    target_scores = np.asarray(target_scores, dtype=np.float64).reshape(-1)
    nontarget_scores = np.asarray(nontarget_scores, dtype=np.float64).reshape(-1)

    if target_scores.size == 0:
        raise ValueError("target_scores must contain at least one value")
    if nontarget_scores.size == 0:
        raise ValueError("nontarget_scores must contain at least one value")
    if not np.isfinite(target_scores).all():
        raise ValueError("target_scores contain NaN or Inf")
    if not np.isfinite(nontarget_scores).all():
        raise ValueError("nontarget_scores contain NaN or Inf")

    thresholds = np.unique(np.concatenate([target_scores, nontarget_scores]))
    thresholds = np.concatenate(
        [[thresholds[0] - 1.0], thresholds, [thresholds[-1] + 1.0]]
    )

    best_eer = None
    best_threshold = None
    best_gap = None

    for threshold in thresholds:
        false_reject_rate = np.mean(target_scores < threshold)
        false_accept_rate = np.mean(nontarget_scores >= threshold)
        gap = abs(false_reject_rate - false_accept_rate)
        eer = (false_reject_rate + false_accept_rate) / 2.0

        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_eer = eer
            best_threshold = threshold

    return float(best_eer), float(best_threshold)
