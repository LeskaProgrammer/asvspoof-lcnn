import numpy as np

from calculate_eer import compute_eer


def compute_eer_percent(scores, labels):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)

    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must be one-dimensional")
    if scores.shape[0] != labels.shape[0]:
        raise ValueError(
            f"scores and labels length mismatch: {scores.shape[0]} vs {labels.shape[0]}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or Inf")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must contain only 0 for spoof and 1 for bonafide")

    bonafide_scores = scores[labels == 1]
    spoof_scores = scores[labels == 0]
    if bonafide_scores.size == 0 or spoof_scores.size == 0:
        raise ValueError("EER requires both bonafide and spoof samples")
    if np.unique(scores).size <= 2:
        raise ValueError("EER requires continuous scores, not hard labels")

    eer, threshold = compute_eer(bonafide_scores, spoof_scores)

    return {
        "eer": float(eer * 100.0),
        "threshold": float(threshold),
    }
