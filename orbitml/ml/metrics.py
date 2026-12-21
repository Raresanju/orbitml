"""Evaluation metric of the ESA Collision Avoidance Challenge (Uriot et al., 2021).

Events are high-risk when the final log10 risk is >= -6. The score is

    L = MSE_HR / F2

where F2 is the F-beta score (beta = 2, recall weighted over precision) of the high-risk
classification implied by the predicted risk, and MSE_HR is the mean squared error over the
truly high-risk events, with predictions below -6 clipped to -6.001. Lower is better. The
naive "latest CDM" baseline scores 0.694 on the official test set.
"""

from __future__ import annotations

import numpy as np

from orbitml.ml.features import HIGH_RISK


def challenge_score(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    t = y_true >= HIGH_RISK
    p = y_pred >= HIGH_RISK
    tp, fp, fn = np.sum(t & p), np.sum(~t & p), np.sum(t & ~p)
    denom = 5 * tp + 4 * fn + fp
    f2 = float(5 * tp / denom) if denom else 0.0
    mse_hr = float(np.mean((y_true[t] - np.maximum(y_pred[t], HIGH_RISK - 0.001)) ** 2)) if t.any() else 0.0
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return {
        "score": mse_hr / f2 if f2 > 0 else float("inf"),
        "mse_hr": mse_hr,
        "f2": f2,
        "precision": precision,
        "recall": recall,
        "mse_all": float(np.mean((y_true - y_pred) ** 2)),
        "n_events": int(len(y_true)),
        "n_high_risk": int(t.sum()),
    }


def bootstrap_score(y_true, y_pred, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the challenge score, resampling events with replacement."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        s = challenge_score(y_true[idx], y_pred[idx])["score"]
        if np.isfinite(s):
            scores.append(s)
    if not scores:
        return float("inf"), float("inf")
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap(y_true, pred_a, pred_b, n: int = 1000, seed: int = 0) -> float:
    """Fraction of resamples in which model A scores better (lower) than model B."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = (np.asarray(x, float) for x in (y_true, pred_a, pred_b))
    wins = total = 0
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        a = challenge_score(y_true[idx], pred_a[idx])["score"]
        b = challenge_score(y_true[idx], pred_b[idx])["score"]
        if np.isfinite(a) and np.isfinite(b):
            total += 1
            wins += a < b
    return wins / total if total else float("nan")
