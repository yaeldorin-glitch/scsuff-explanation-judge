"""SCSuff score (re-implementation of src/outputs.py of the paper's repo) on any subset/weighting.

Paper (Nguyen, Ravfogel, Ranganath, ICML 2026), Eq. 13/16 as implemented in their code:
    lme_k   = log( sum_j w_j * F(k | x'_j) )                  (w_j = 1/m in the paper)
    pi_k    = F(k | x) / max_k F(k | x)                       (weights over answer options)
    L_x     = - sum_k pi_k log F(k | x)  / sum_k pi_k
    L_x'    = - sum_k pi_k lme_k         / sum_k pi_k
    SCSuff  = 1 - clip((L_x' - L_x) / (L_x' + L_x), 0, 1)
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _logsumexp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def scs_score(base_lp: Sequence[float], alt_lps: Sequence[Sequence[float]],
              weights: Optional[Sequence[float]] = None,
              normalization: str = "scsuff") -> tuple[float, float, float]:
    """Return (score, base_nll, alt_nll). Empty alt set -> NaNs.

    weights: optional non-negative weight per alternative (self-normalised). None = uniform,
    which reproduces the paper exactly.
    normalization: "scsuff" = 1 - (L' - L)/(L' + L)          (SCSuff paper, src/outputs.py)
                   "cae"    = 1 - (L' - L)/(L' - L + log K)   (Code-as-Explanations, src/sufficiency.py)
    """
    base_lp = np.asarray(base_lp, dtype=float)
    alt_lps = np.asarray(alt_lps, dtype=float).reshape(-1, base_lp.shape[0])
    if alt_lps.shape[0] == 0:
        return np.nan, np.nan, np.nan
    if weights is None:
        logw = np.full(alt_lps.shape[0], -np.log(alt_lps.shape[0]))
    else:
        w = np.asarray(weights, dtype=float)
        if w.sum() <= 0:
            return np.nan, np.nan, np.nan
        with np.errstate(divide="ignore"):
            logw = np.log(w / w.sum())
    alt_lme = _logsumexp(alt_lps + logw[:, None], axis=0)
    pi = np.exp(base_lp - base_lp.max())
    base_nll = float(-np.sum(pi * base_lp) / np.sum(pi))
    alt_nll = float(-np.sum(pi * alt_lme) / np.sum(pi))
    if alt_nll + base_nll == 0:
        return 1.0, base_nll, alt_nll
    if normalization == "cae":
        denom = alt_nll - base_nll + np.log(base_lp.shape[0])
    else:
        denom = alt_nll + base_nll
    score = 1 - np.clip((alt_nll - base_nll) / denom, 0, 1)
    return float(score), base_nll, alt_nll


def sample_scores(run, keep=None, weight=None) -> np.ndarray:
    """Per-sample SCSuff for a run.

    keep(sample, alt) -> bool selects alternatives (default: valid ones, as in the paper).
    weight(sample, alt) -> float gives soft weights (applied after `keep`).
    """
    out = []
    for s in run.samples:
        alts = [a for a in s.alternatives if a.valid and (keep is None or keep(s, a))]
        w = None if weight is None else [weight(s, a) for a in alts]
        out.append(scs_score(s.log_probs, [a.log_probs for a in alts], w,
                             normalization=getattr(run, "normalization", "scsuff"))[0])
    return np.asarray(out, dtype=float)


def effective_sample_size(weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        return 0.0
    w = w / w.sum()
    return float(1.0 / np.sum(w ** 2))
