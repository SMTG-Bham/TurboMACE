"""Correlation-aware averages of time series (#59, #61).

The statistical inefficiency ``g = 1 + 2 sum_t (1 - t/N) C(t)`` of a stationary series (``C`` the normalised
autocorrelation) is the number of correlated samples worth one independent sample; the standard error of the mean
is ``sqrt(g var / N)``. The sum stops at the first non-positive ``C(t)`` (Chodera, Swope, Pitera, Seok and Dill,
J. Chem. Theory Comput. 3, 26 (2007), section 2.4; Janke, NIC Series 10, 423 (2002)).
"""

from __future__ import annotations

import numpy as np

__all__ = ["effective_sample_fraction", "mean_and_error", "reweighted_mean", "statistical_inefficiency", "subsample"]


def _weighted_autocorrelation(x):
    """Lag sums divided by the zero-lag sum, including the finite-series weight (1 - t/N)."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


def statistical_inefficiency(x, mintime: int = 3) -> float:
    """``g >= 1`` of the series ``x`` (1 for a constant or very short series)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2 or np.var(x) == 0:
        return 1.0
    c = _weighted_autocorrelation(x)
    g = 1.0
    for t in range(1, n):
        if c[t] <= 0 and t > mintime:
            break
        g += 2.0 * c[t]
    return max(1.0, g)


def mean_and_error(x, skip: int = 0):
    """``(mean, standard error, g)`` of ``x[skip:]`` with the error widened by the statistical inefficiency.

    ``skip`` counts samples (array entries); the drivers' ``discard`` is an equilibration time in fs."""
    x = np.asarray(x, dtype=np.float64)[skip:]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    g = statistical_inefficiency(x)
    err = float(np.sqrt(g * np.var(x, ddof=1) / len(x))) if len(x) > 1 else float("nan")
    return float(np.mean(x)), err, g


def reweighted_mean(x, log_weights, skip: int = 0, *, offset=None):
    """``(mean, standard error, g)`` of ``x[skip:]`` with weights ``exp(log_weights[skip:])`` (#136).

    The mean is the ratio ``sum w x / sum w``. Its error follows from the delta method: the correlation-aware
    standard error (:func:`mean_and_error`) of ``z = w (x - mean) / mean(w)``, whose statistical inefficiency is
    ``g``. Uneven weights lower the effective number of samples (:func:`effective_sample_fraction`), and the error
    grows with them. An optional per-row unweighted ``offset`` adds its ordinary mean to the
    ratio. Both terms enter the same influence series so their covariance contributes to the error."""
    x = np.asarray(x, dtype=np.float64)[skip:]
    lw = np.asarray(log_weights, dtype=np.float64)[skip:]
    if len(x) != len(lw):
        raise ValueError(f"{len(x)} values and {len(lw)} weights")
    if offset is not None:
        offset = np.asarray(offset, dtype=np.float64)[skip:]
        if offset.shape != x.shape:
            raise ValueError("offset must have one value per sample")
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    w = np.exp(lw - lw.max())
    mean = float(np.sum(w * x) / np.sum(w))
    influence = w * (x - mean) / np.mean(w)
    if offset is not None:
        mean += float(np.mean(offset))
        influence += offset - np.mean(offset)
    _, err, g = mean_and_error(influence)
    return mean, err, g


def effective_sample_fraction(log_weights, skip: int = 0) -> float:
    """Kish's effective sample size over the number of samples, ``(sum w)^2 / (n sum w^2)`` in ``(0, 1]``, of the
    weights ``exp(log_weights[skip:])``: 1 for equal weights, small when a few samples dominate (#136)."""
    lw = np.asarray(log_weights, dtype=np.float64)[skip:]
    if len(lw) == 0:
        return float("nan")
    w = np.exp(lw - lw.max())
    return float(np.sum(w) ** 2 / (len(w) * np.sum(w * w)))


def subsample(x, g=None):
    """Indices of roughly uncorrelated samples of ``x``: every ``ceil(g)``-th (``g`` estimated if not given)."""
    n = len(x)
    g = statistical_inefficiency(x) if g is None else g
    stride = max(1, int(np.ceil(g)))
    return np.arange(0, n, stride)


def replica_mean(results, name: str, discard: float = 0.0):
    """``(mean, standard error)`` of log field ``name`` over independent replica walkers (#102): the average of
    the walkers' means (:meth:`~turbomace.pimd.PIMDResult.mean`, rows at times of at least ``discard`` fs), with
    their correlation-aware errors added in quadrature. Replicas must sample the same ensemble."""
    stats = [r.mean(name, discard) for r in results]
    if not stats:
        raise ValueError("no results")
    return _pooled(stats)


def _pooled(stats):
    """``(mean, standard error)`` of independent replicas from their ``(mean, error, ...)`` tuples: the average of
    the means, with the errors added in quadrature over the number of replicas."""
    R = len(stats)
    return float(np.mean([s[0] for s in stats])), float(np.sqrt(np.sum([s[1] * s[1] for s in stats])) / R)

