"""Discrete-time survival analysis utilities (Nnet-Survival / Logistic Hazard).

Designed for H&M product lifecycle durations (1..~104 weeks) with right-censoring.
Outputs are directly compatible with D2's Harrell C-index (`higher_is_longer_lifespan=True`)
and provide survival curves / median lifespan estimates for D5's application.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# 20 progressive weekly intervals covering ages 1..105 weeks:
# finer resolution early (weeks 1-12) where fast-fashion deaths concentrate,
# coarser bins in the right tail.
DEFAULT_SURVIVAL_BIN_EDGES: tuple[float, ...] = (
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    15.0,
    18.0,
    22.0,
    26.0,
    31.0,
    37.0,
    44.0,
    52.0,
    62.0,
    74.0,
    88.0,
    106.0,
)


def encode_survival_targets(
    durations: np.ndarray,
    events: np.ndarray,
    bin_edges: np.ndarray | tuple[float, ...] = DEFAULT_SURVIVAL_BIN_EDGES,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode (duration, event) pairs into discrete-time hazard targets and masks.

    Parameters
    ----------
    durations:
        1D array of positive lifecycle durations in weeks.
    events:
        1D boolean array (`True` = death observed, `False` = right-censored).
    bin_edges:
        Monotonically increasing bin boundaries of length `K + 1`, defining `K` bins
        `[e_j, e_{j+1})`.

    Returns
    -------
    targets:
        Float32 array of shape `(N, K)`. Value is `1.0` only at the death bin when
        `event=True`, and `0.0` at all prior survived bins (and censored bins).
    masks:
        Float32 array of shape `(N, K)`. Value is `1.0` for all observed bins `j <= bin_idx`
        and `0.0` for unobserved bins `j > bin_idx`.
    """
    edges = np.asarray(bin_edges, dtype=np.float32)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be a 1D strictly increasing array with >= 2 values.")

    dur = np.asarray(durations, dtype=np.float32).reshape(-1)
    ev = np.asarray(events, dtype=bool).reshape(-1)
    if dur.shape != ev.shape:
        raise ValueError("durations and events must have the same shape.")
    if np.any(dur <= 0):
        raise ValueError("durations must be strictly positive.")

    n = dur.size
    num_bins = edges.size - 1
    # Place duration in bin [edges[b], edges[b+1]), clamped to [0, K-1]
    bin_idx = np.clip(np.searchsorted(edges, dur, side="right") - 1, 0, num_bins - 1)

    col_idx = np.arange(num_bins)[None, :]
    masks = (col_idx <= bin_idx[:, None]).astype(np.float32)
    targets = np.zeros((n, num_bins), dtype=np.float32)
    event_rows = np.nonzero(ev)[0]
    targets[event_rows, bin_idx[event_rows]] = 1.0
    return targets, masks


def discrete_survival_nll(
    hazard_logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
) -> torch.Tensor:
    """Right-censored negative log-likelihood for discrete-time hazard logits.

    Computes the mean per-product trajectory NLL using numerically stable BCE with logits.
    """
    bce = F.binary_cross_entropy_with_logits(hazard_logits, targets, reduction="none")
    per_sample_nll = (bce * masks).sum(dim=1)
    return per_sample_nll.mean()


def hazards_to_survival_curve(hazard_logits: torch.Tensor) -> torch.Tensor:
    """Convert hazard logits `(B, K)` to survival probabilities `S(e_{j+1})` of shape `(B, K)`."""
    hazards = torch.sigmoid(hazard_logits).clamp(min=1e-6, max=1.0 - 1e-6)
    return torch.cumprod(1.0 - hazards, dim=1)


def survival_curve_to_expected_weeks(
    survival_probs: torch.Tensor,
    bin_edges: torch.Tensor,
) -> torch.Tensor:
    """Compute restricted mean survival time (expected lifespan in weeks) via trapezoidal rule.

    Higher expected lifespan means lower risk / longer selling duration, directly matching
    `concordance_index(..., higher_is_longer_lifespan=True)`.
    """
    edges = bin_edges.to(device=survival_probs.device, dtype=survival_probs.dtype)
    widths = edges[1:] - edges[:-1]
    ones = torch.ones((survival_probs.shape[0], 1), device=survival_probs.device, dtype=survival_probs.dtype)
    surv_left = torch.cat([ones, survival_probs[:, :-1]], dim=1)
    area = 0.5 * (surv_left + survival_probs) * widths.unsqueeze(0)
    return edges[0] + area.sum(dim=1)


def survival_curve_to_median_weeks(
    survival_probs: np.ndarray,
    bin_edges: np.ndarray | tuple[float, ...] = DEFAULT_SURVIVAL_BIN_EDGES,
) -> np.ndarray:
    """Linearly interpolate the week where survival probability crosses 0.5.

    If survival never drops to 0.5 within the grid, returns the upper bin edge
    (matching D2's Kaplan-Meier median convention).
    """
    edges = np.asarray(bin_edges, dtype=np.float64)
    surv = np.asarray(survival_probs, dtype=np.float64)
    if surv.ndim == 1:
        surv = surv[None, :]

    medians = np.empty(surv.shape[0], dtype=np.float64)
    for row_idx, s in enumerate(surv):
        curve = np.concatenate([[1.0], s])
        below = np.nonzero(curve <= 0.5)[0]
        if below.size == 0:
            medians[row_idx] = edges[-1]
            continue
        idx = int(below[0])
        if idx == 0:
            medians[row_idx] = edges[0]
            continue
        s_hi, s_lo = curve[idx - 1], curve[idx]
        t_lo, t_hi = edges[idx - 1], edges[idx]
        if s_hi == s_lo:
            medians[row_idx] = t_hi
        else:
            frac = (s_hi - 0.5) / (s_hi - s_lo)
            medians[row_idx] = t_lo + frac * (t_hi - t_lo)
    return medians


def pairwise_ranking_loss(
    predicted_lifespan: torch.Tensor,
    durations: torch.Tensor,
    events: torch.Tensor,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Differentiable pairwise ranking loss (DeepHit-inspired) for right-censored data.

    For every comparable pair `(i, j)` where `event[i] == 1` and `duration[i] < duration[j]`,
    encourages `predicted_lifespan[j] > predicted_lifespan[i]`.
    """
    if predicted_lifespan.numel() < 2:
        return predicted_lifespan.new_tensor(0.0)

    ev_i = events.bool().unsqueeze(1)  # (B, 1)
    comparable = ev_i & (durations.unsqueeze(1) < durations.unsqueeze(0))  # (B, B)
    if not comparable.any():
        return predicted_lifespan.new_tensor(0.0)

    # diff[i, j] = pred[j] - pred[i]; want diff[i, j] > 0 when duration[j] > duration[i]
    diff = predicted_lifespan.unsqueeze(0) - predicted_lifespan.unsqueeze(1)
    losses = F.softplus(-diff / max(float(sigma), 1e-4))
    return losses[comparable].mean()
