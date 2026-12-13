from __future__ import annotations

import numpy as np


def _to_1d_float(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


def wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error: sum(|y_true - y_pred|) / sum(|y_true|)."""
    actual = _to_1d_float(y_true, "y_true")
    pred = _to_1d_float(y_pred, "y_pred")
    if actual.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    denom = float(np.sum(np.abs(actual)))
    if denom == 0.0:
        raise ValueError("Cannot compute WAPE when total actual volume is zero.")

    return float(np.sum(np.abs(actual - pred)) / denom)


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error: mean(|y_true - y_pred|)."""
    actual = _to_1d_float(y_true, "y_true")
    pred = _to_1d_float(y_pred, "y_pred")
    if actual.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    return float(np.mean(np.abs(actual - pred)))


def bias(y_true, y_pred) -> float:
    """Mean forecast bias: mean(y_pred - y_true)."""
    actual = _to_1d_float(y_true, "y_true")
    pred = _to_1d_float(y_pred, "y_pred")
    if actual.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    return float(np.mean(pred - actual))


def zero_week_fraction(values, threshold: float = 0.0) -> float:
    """Fraction of entries at or below `threshold` (default 0.0)."""
    arr = _to_1d_float(values, "values")
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative.")

    return float(np.mean(arr <= threshold))


def concordance_index(
    durations,
    predicted_risk_or_lifespan,
    events,
    higher_is_longer_lifespan: bool = True,
) -> float:
    """Harrell's C-index for right-censored survival / lifecycle data."""
    t = _to_1d_float(durations, "durations")
    score = _to_1d_float(predicted_risk_or_lifespan, "predicted_risk_or_lifespan")
    ev = np.asarray(events, dtype=bool).reshape(-1)

    if not (t.shape == score.shape == ev.shape):
        raise ValueError("durations, scores, and events must have the same shape.")

    concordant = 0.0
    tied = 0.0
    comparable = 0.0

    n = t.size
    for i in range(n):
        if not ev[i]:
            continue
        for j in range(n):
            if i == j or t[i] >= t[j]:
                continue

            comparable += 1.0
            if higher_is_longer_lifespan:
                # Longer actual duration t[j] > t[i] should have higher predicted lifespan score[j] > score[i].
                if score[j] > score[i]:
                    concordant += 1.0
                elif score[j] == score[i]:
                    tied += 0.5
            else:
                # Lower risk score means longer lifespan, so score[j] < score[i] is concordant.
                if score[j] < score[i]:
                    concordant += 1.0
                elif score[j] == score[i]:
                    tied += 0.5

    if comparable == 0.0:
        raise ValueError("No comparable event pairs found to compute C-index.")

    return float((concordant + tied) / comparable)


def evaluate_forecast(y_true, y_pred, zero_threshold: float = 0.0) -> dict[str, float]:
    """Compute standard forecast evaluation metrics together."""
    return {
        "wape": wape(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "pred_zero_week_fraction": zero_week_fraction(y_pred, threshold=zero_threshold),
        "actual_zero_week_fraction": zero_week_fraction(y_true, threshold=zero_threshold),
    }
