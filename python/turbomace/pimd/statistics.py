"""Correlation-aware averages of time series.

The statistical inefficiency ``g = 1 + 2 sum_t (1 - t/N) C(t)`` of a stationary series (``C`` the normalised
autocorrelation) is the number of correlated samples worth one independent sample; the standard error of the mean
is ``sqrt(g var / N)``. Use the larger estimate from stopping at the first non-positive ``C(t)`` after a short
minimum lag (Chodera et al., J. Chem. Theory Comput. 3, 26 (2007), section 2.4) and a self-consistent window
of five integrated correlation times (Sokal, DOI 10.1007/978-1-4899-0319-8_6). A vibration's energy can remain
correlated for many periods even when the first minimum touches zero.

That error is too small for a series of only a few correlation times. Independent replicas show it, since their means
then scatter more than their errors allow: :func:`pooled_mean` returns the larger of the two.
"""

from __future__ import annotations

import warnings

import numpy as np

from .._warn import TurboMACEWarning

__all__ = ["effective_sample_fraction", "mean_and_error", "pooled_mean", "replica_mean", "reweighted_mean",
           "statistical_inefficiency", "subsample"]


def _weighted_autocorrelation(x):
    """Lag sums divided by the zero-lag sum, including the finite-series weight (1 - t/N)."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    return acf / acf[0] if acf[0] > 0 else np.zeros(n)


def statistical_inefficiency(x, mintime: int = 3) -> float:
    """``g >= 1`` of the series ``x`` (1 for a constant or a single sample).

    Keep the larger sum from the first non-positive lag after ``mintime`` and Sokal's window.
    Both sums include the finite-length weight once.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2 or np.var(x) == 0:
        return 1.0
    c = _weighted_autocorrelation(x)
    # The first sum excludes the lag at the crossing. Keep it for slowly decaying positive correlations.
    first = max(1, int(mintime) + 1)
    stop = n
    if first < n:
        crossed = c[first:] <= 0
        if crossed.any():
            stop = first + int(crossed.argmax())
    # The same partial sums give both estimates. At lag t, tau_int(t) = g(t) / 2 in sample units.
    c[1:] *= 2
    g = np.cumsum(c, out=c)
    reached = np.arange(n) >= 2.5 * np.maximum(1.0, g)
    window = g[reached.argmax()] if reached.any() else g.max()
    return float(max(1.0, g[stop - 1], window))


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
    """``(mean, standard error, g)`` of ``x[skip:]`` with weights ``exp(log_weights[skip:])``.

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
    weights ``exp(log_weights[skip:])``: 1 for equal weights, small when a few samples dominate."""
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
    """``(mean, standard error)`` of log field ``name`` over independent replica walkers: :func:`pooled_mean` of the
    walkers' means (:meth:`~turbomace.pimd.PIMDResult.mean`, rows at times of at least ``discard`` fs). Replicas must
    sample the same ensemble."""
    stats = [r.mean(name, discard) for r in results]
    if not stats:
        raise ValueError("no results")
    return pooled_mean(stats, name)


def pooled_mean(stats, name: str = "the average"):
    """Average of independent replicas, with the larger of two estimates of its standard error.

    The first adds the replicas' own errors in quadrature. These come from the correlations inside each replica
    and are too small when it is only a few correlation times long. The second is the scatter of the replicas' means,
    ``std / sqrt(R)``. It is right however long the correlations are, but uncertain for few replicas.

    A scatter that the replicas' own errors do not explain gives a :class:`~turbomace.TurboMACEWarning`, because the
    runs are then too short. That is a ratio above 2, or for up to six replicas above what one average in a thousand
    reaches by chance (3.3 for two). Replicas that still remember a common starting structure scatter too little, and
    nothing shows that.

    Parameters
    ----------
    stats : sequence of tuple
        ``(mean, error, ...)`` of each replica, as :func:`mean_and_error` returns.
    name : str
        What is averaged, for the warning.

    Returns
    -------
    tuple of float
        The mean of the replicas' means and its standard error. One replica keeps its own error.
    """
    R = len(stats)
    if not R:
        raise ValueError("no replicas")
    means = np.array([s[0] for s in stats], dtype=np.float64)
    mean, own = float(np.mean(means)), float(np.sqrt(np.sum([s[1] * s[1] for s in stats])) / R)
    if R < 2:
        return mean, own
    from scipy.special import gammainccinv

    scatter = float(np.std(means, ddof=1) / np.sqrt(R))
    # (R - 1) (scatter / own)^2 follows a chi-square distribution with R - 1 degrees of freedom
    if scatter > max(2.0, np.sqrt(2.0 * gammainccinv(0.5 * (R - 1), 1e-3) / (R - 1))) * own:
        ratio = scatter / own if own else np.inf
        warnings.warn(f"{name}: the means of {R} replicas scatter {ratio:.1f} times more than their own errors "
                      "explain. The runs are too short for its correlations or not equilibrated. The error comes from "
                      "the scatter", TurboMACEWarning, stacklevel=2)
    return mean, float(np.fmax(own, scatter))  # a replica of one sample has no error of its own

