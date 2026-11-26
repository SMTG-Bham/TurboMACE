"""Reading PLUMED output of path-integral runs (#60) and free-energy analysis of umbrella windows (#61).

:func:`free_energy_profile` turns CV samples of biased windows into a free-energy profile with MBAR (Shirts and
Chodera 2008) or histogram WHAM (Kumar et al. 1992). Samples are first thinned by each window's statistical
inefficiency, the uncertainty is a bootstrap over those roughly independent samples, and the MBAR overlap matrix
shows whether neighbouring windows overlap enough. The bias of window ``k`` is the physical one at the physical
temperature: the reduced bias is ``beta B_k``, with no factor of the bead count. A profile along a CV of
ring-polymer centroids is a centroid PMF.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["PMF", "free_energy_profile", "harmonic_bias", "mbar", "overlap_matrix", "read_colvar", "wham"]


def read_colvar(path, exclude_bootstrap: bool = True) -> np.ndarray:
    """A PLUMED ``PRINT`` file as a structured array with the ``#! FIELDS`` names.

    Records written by a restart's bootstrap (the non-propagating update at the checkpoint step, listed in
    ``<path>.continuation.json`` by :class:`~turbomace.pimd.plumed.PlumedBias`) are dropped unless
    ``exclude_bootstrap`` is false, so a restarted run reads like an uninterrupted one."""
    path = Path(path)
    data = path.read_bytes()
    skip = []
    meta = Path(str(path) + ".continuation.json")
    if exclude_bootstrap and meta.exists():
        skip = [(b["start"], b["end"]) for b in json.loads(meta.read_text())["bootstrap"]]
    fields, rows, pos = None, [], 0
    for raw in data.split(b"\n"):
        start, pos = pos, pos + len(raw) + 1
        line = raw.decode()
        if line.startswith("#! FIELDS"):
            names = line.split()[2:]
            if fields is not None and names != fields:
                raise ValueError(f"{path}: the FIELDS line changes")
            fields = names
            continue
        if not line.strip() or line.startswith("#"):
            continue
        if any(a <= start < b for a, b in skip):
            continue
        rows.append(tuple(float(x) for x in line.split()))
    if fields is None:
        raise ValueError(f"{path} has no '#! FIELDS' line")
    return np.array(rows, dtype=[(f, "f8") for f in fields])


# ------------------------------------------------------------------------------------------------ PMF analysis
def _logsumexp(a, axis=None, b=None):
    a = np.asarray(a, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(a - m) if b is None else b * np.exp(a - m)
    out = np.log(np.sum(e, axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis) if axis is not None else float(out.squeeze())


def harmonic_bias(centres, kappas):
    """``u(k, x) = kappa_k (x - centre_k)^2 / 2`` for every window ``k`` (energy units of ``kappas``)."""
    c = np.asarray(centres, dtype=np.float64)
    kap = np.broadcast_to(np.asarray(kappas, dtype=np.float64), c.shape)

    def bias(x):
        x = np.asarray(x, dtype=np.float64)
        return 0.5 * kap[:, None] * (x[None, :] - c[:, None]) ** 2

    return bias


def mbar(u_kn, N_k, tol: float = 1e-10, max_iter: int = 200):
    """Reduced free energies ``f_k`` (``f_0 = 0``) of the MBAR equations (Shirts and Chodera, J. Chem. Phys. 129,
    124105 (2008), eq. 11) and the log weights ``log w_n`` of every sample in the unbiased state.

    ``u_kn[k, n]``: reduced bias of sample ``n`` (pooled over windows) in window ``k``; ``N_k``: samples per window.
    Solved by Newton's method on the convex objective ``sum_n ln sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k``
    (its gradient vanishes exactly at the MBAR equations), with a backtracking line search, starting from a few
    self-consistent iterations."""
    u = np.asarray(u_kn, dtype=np.float64)
    N = np.asarray(N_k, dtype=np.float64)
    keep = np.nonzero(N > 0)[0]
    uk, Nk = u[keep], N[keep]
    logN = np.log(Nk)

    def parts(f):
        a = (logN + f)[:, None] - uk
        logd = _logsumexp(a, axis=0)
        return np.exp(a - logd[None, :]), logd

    def objective(f):
        return np.sum(_logsumexp((logN + f)[:, None] - uk, axis=0)) - np.dot(Nk, f)

    if len(keep) == 1:
        # One sampled window fixes its own gauge; the remaining states only need reweighting.
        logd = logN[0] - uk[0]
        return -_logsumexp(-u - logd, axis=1), -logd
    f = np.zeros(len(keep))
    for _ in range(10):  # self-consistent warm start
        _, logd = parts(f)
        f = -_logsumexp(-uk - logd[None, :], axis=1)
        f -= f[0]
    for _ in range(max_iter):
        w, _ = parts(f)
        grad = w.sum(1) - Nk
        if np.max(np.abs(grad[1:] / Nk[1:])) < tol:
            break
        H = np.diag(w.sum(1)) - w @ w.T
        step = np.zeros_like(f)
        try:
            step[1:] = -np.linalg.solve(H[1:, 1:], grad[1:])
        except np.linalg.LinAlgError:  # windows that share no samples' weight: the least-squares step
            step[1:] = -np.linalg.lstsq(H[1:, 1:], grad[1:], rcond=None)[0]
        if not np.isfinite(step).all():
            break
        a0, t = objective(f), 1.0
        while objective(f + t * step) > a0 + 1e-4 * t * np.dot(grad, step) and t > 1e-8:
            t *= 0.5
        f = f + t * step
    out = np.zeros(u.shape[0])
    out[keep] = f
    others = np.setdiff1d(np.arange(u.shape[0]), keep)
    _, logd = parts(f)
    if len(others):  # states without samples: f_k from the pooled weights
        out[others] = -_logsumexp(-u[others] - logd[None, :], axis=1)
    return out, -logd


def overlap_matrix(u_kn, N_k, f_k):
    """MBAR overlap matrix ``O_ij = sum_n W_ni W_nj N_j`` (rows sum to one); small off-diagonal elements between
    neighbouring windows (below about 0.03) mean too little overlap for a reliable profile."""
    u = np.asarray(u_kn, dtype=np.float64)
    N = np.asarray(N_k, dtype=np.float64)
    keep = N > 0
    logN = np.log(np.where(keep, N, 1.0))
    denom = _logsumexp((logN + f_k)[keep][:, None] - u[keep], axis=0)
    W = np.exp(f_k[:, None] - u - denom[None, :])  # [K, N]
    return W @ (W.T * N[None, :])


def wham(x_k, bias, temperature: float, bins, g_k=None, tol: float = 1e-12, max_iter: int = 100000):
    """Histogram WHAM (Kumar et al., J. Comput. Chem. 13, 1011 (1992)): ``(bin centres, F(x) (eV, min 0, NaN where
    empty), f_k)``.

    ``x_k``: CV samples per window; ``bias(x)`` the bias energies ``[K, len(x)]`` (eV); ``temperature`` in K, as
    in :func:`free_energy_profile`; ``g_k`` statistical inefficiencies (counts are divided by them)."""
    from .. import units

    kT = units.kB * float(temperature)
    edges = np.asarray(bins, dtype=np.float64)
    centres = 0.5 * (edges[1:] + edges[:-1])
    K = len(x_k)
    g = np.ones(K) if g_k is None else np.asarray(g_k, dtype=np.float64)
    n_kb = np.array([np.histogram(x, edges)[0] for x in x_k], dtype=np.float64) / g[:, None]
    N_k = n_kb.sum(1)
    u_kb = bias(centres) / kT
    num = n_kb.sum(0)
    f = np.zeros(K)
    logN = np.log(np.where(N_k > 0, N_k, 1.0))
    for _ in range(max_iter):
        logp = np.where(num > 0, np.log(np.where(num > 0, num, 1.0)), -np.inf) - \
            _logsumexp((logN + f)[N_k > 0][:, None] - u_kb[N_k > 0], axis=0)
        f_new = -_logsumexp(logp[None, :] - u_kb, axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    F = -kT * logp
    F = np.where(np.isfinite(F), F - np.nanmin(np.where(np.isfinite(F), F, np.nan)), np.nan)
    return centres, F, f


@dataclass
class PMF:
    """A free-energy profile from umbrella windows.

    Attributes
    ----------
    grid : numpy.ndarray
        Bin centres of the CV.
    free_energy, error : numpy.ndarray
        Free energy (eV, minimum 0; NaN in empty bins) and its bootstrap standard error.
    overlap : numpy.ndarray
        MBAR overlap matrix of the windows.
    window_free_energies : numpy.ndarray
        Reduced free energies ``f_k`` of the biased windows (``f_0 = 0``).
    statistical_inefficiency, samples : numpy.ndarray
        ``g`` of each window's CV series and the samples used per window.
    method, label : str
        ``"mbar"`` or ``"wham"``; what the profile is (e.g. ``"centroid PMF of pt"``).
    temperature : float
        K.
    """

    grid: np.ndarray
    free_energy: np.ndarray
    error: np.ndarray
    overlap: np.ndarray
    window_free_energies: np.ndarray
    statistical_inefficiency: np.ndarray
    samples: np.ndarray
    method: str
    label: str
    temperature: float


def _mbar_profile(x_k, bias, kT, edges):
    x = np.concatenate(x_k)
    N_k = np.array([len(v) for v in x_k])
    u = bias(x) / kT
    f, logw = mbar(u, N_k)
    idx = np.digitize(x, edges) - 1
    nb = len(edges) - 1
    logp = np.full(nb, -np.inf)
    for b in range(nb):
        sel = idx == b
        if sel.any():
            logp[b] = _logsumexp(logw[sel])
    logp -= np.log(np.diff(edges))
    F = -kT * logp
    F = np.where(np.isfinite(F), F - np.min(F[np.isfinite(F)]), np.nan)
    return F, f, u, N_k


def _overlap_groups(O, tol: float = 1e-8):
    """Windows grouped by overlap (connected components of ``O_ij > tol``), each group a sorted list."""
    K = len(O)
    seen, groups = set(), []
    for k in range(K):
        if k in seen:
            continue
        stack, group = [k], []
        seen.add(k)
        while stack:
            i = stack.pop()
            group.append(i)
            for j in np.nonzero((O[i] > tol) | (O[:, i] > tol))[0]:
                if int(j) not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
        groups.append(sorted(group))
    return groups


def free_energy_profile(x_k, bias, temperature: float, bins=50, method: str = "mbar", n_bootstrap: int = 100,
                        seed: int = 0, label: str = "PMF", decorrelate: bool = True) -> PMF:
    """Free-energy profile of samples ``x_k`` (one series per window) biased by ``bias(x) -> [K, len(x)]`` (eV).

    Each window's series is subsampled to roughly independent samples (stride = its statistical inefficiency) when
    ``decorrelate`` is true; the error is the standard deviation over ``n_bootstrap`` resamplings of those samples
    (aligned at the bin of the profile's minimum). ``ValueError`` if a window has no samples or the windows fall
    into groups that do not overlap at all (their relative free energies are then undetermined); weak overlap is
    left to the caller to judge from ``PMF.overlap``."""
    from .statistics import statistical_inefficiency
    from .. import units

    if method not in ("mbar", "wham"):
        raise ValueError(f"method must be 'mbar' or 'wham', got {method!r}")
    kT = units.kB * float(temperature)
    x_k = [np.asarray(x, dtype=np.float64) for x in x_k]
    g = np.array([statistical_inefficiency(x) for x in x_k])
    if decorrelate:
        x_k = [x[::max(1, int(np.ceil(gi)))] for x, gi in zip(x_k, g)]
    allx = np.concatenate(x_k)
    edges = np.linspace(allx.min(), allx.max() + 1e-12, bins + 1) if np.isscalar(bins) else np.asarray(bins)

    def profile(xs):
        if method == "mbar":
            return _mbar_profile(xs, bias, kT, edges)
        _, F, f = wham(xs, bias, temperature, edges)
        return F, f, None, None

    N_k = np.array([len(v) for v in x_k])
    if (N_k == 0).any():
        raise ValueError(f"window(s) {np.nonzero(N_k == 0)[0].tolist()} have no samples (after discarding the "
                         "equilibration); run longer or discard less")
    u = bias(np.concatenate(x_k)) / kT
    O = overlap_matrix(u, N_k, mbar(u, N_k)[0])
    groups = _overlap_groups(O)
    if len(groups) > 1:
        raise ValueError("the windows fall into groups that do not overlap, so their relative free energies are "
                         f"undetermined: {groups}; run longer, add windows between the groups or soften kappa")
    F, f, _, _ = profile(x_k)
    rng = np.random.default_rng(seed)
    ref = int(np.nanargmin(F))
    reps = []
    for _ in range(int(n_bootstrap)):
        xs = [x[rng.integers(0, len(x), len(x))] for x in x_k]
        Fb = profile(xs)[0]
        if np.isfinite(Fb[ref]):
            reps.append(Fb - Fb[ref])
    err = np.nanstd(np.array(reps), axis=0, ddof=1) if len(reps) > 1 else np.full_like(F, np.nan)
    centres = 0.5 * (edges[1:] + edges[:-1])
    return PMF(grid=centres, free_energy=F, error=err, overlap=O, window_free_energies=f,
               statistical_inefficiency=g, samples=np.array([len(x) for x in x_k]), method=method, label=label,
               temperature=float(temperature))
