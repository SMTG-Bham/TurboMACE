"""GPMin, the Gaussian-process minimiser of E. Garijo del Rio, J. J. Mortensen and K. W. Jacobsen, Phys. Rev. B 100,
104103 (2019) (arXiv:1808.08588), batched per system.

Every evaluated point ``x_i`` of a system (its rows flattened, ``D = 3 n`` numbers) gives an observation of the
objective and its gradient, ``(E_i, g_i = -f_i)``. They are modelled as a Gaussian process with a constant prior
``(E_p, 0)`` and the squared-exponential kernel (their eqs. 3-4)::

    k(x, x') = sigma_f^2 exp(-|x - x'|^2 / (2 l^2))

whose derivatives give the covariances between energies and gradients (eqs. 5-8): with ``d = x - x'`` and
``e = k(x, x')``, ``cov(E, E') = e``, ``cov(E, g') = e d / l^2``, ``cov(g, E') = -e d / l^2`` and
``cov(g, g') = e (I / l^2 - d d^T / l^4)``. The surrogate is the posterior mean (eq. 11)::

    E_bar(x) = E_p + K(x, X) (K(X, X) + Sigma_n)^-1 (Y - U_p(X))

with the noise ``Sigma_n`` diagonal: ``sigma_n^2`` for gradient components and ``(sigma_n l)^2`` for energies. Before
each surrogate is built the prior energy ``E_p`` is set to the largest energy observed so far (the paper's update),
so that the surrogate rises back to the highest data point away from the data and its minimum stays near them.

Each step minimises the surrogate, starting from the point just evaluated, with a batched L-BFGS on the analytic
surrogate gradient (a fixed number of inner iterations, so nothing synchronises with the host; each inner step
takes the longest of the step lengths ``1, 1/2, ..., 1/512`` that meets the Armijo condition); the driver then
evaluates the model at that minimum, adds it to the data and repeats. With one data point the surrogate's
minimum is ``x_1 + l f_1/|f_1|`` (eq. 14).

By default the hyperparameters are fixed (the paper's GPMin with fixed parameters). With ``update_hyperparams=True``
each system's length scale ``l`` is chosen every ``update_every`` observations by maximising the log marginal
likelihood of its data (the paper's eq. 15)::

    log p(y | X, l, sigma_f) = -1/2 y^T (K + Sigma_n)^-1 y - 1/2 log det(K + Sigma_n) - N/2 log 2 pi

with ``y`` the observations less the prior and ``N`` their number. The noise is kept in proportion to ``sigma_f``
(the ratio ``noise / weight``), so ``K + Sigma_n = sigma_f^2 C(l)`` and the maximum over ``sigma_f`` is in closed form,
``sigma_f^2 = y^T C^-1 y / N``; what is left to maximise is ``-N/2 log(y^T C^-1 y / N) - 1/2 log det C(l)``. The
posterior mean does not depend on ``sigma_f`` at a fixed ratio, so only ``l`` changes the surrogate. ``l`` is searched
on the device on a fixed grid, nine log-spaced values over ``[scale_min, scale_max]`` and then nine between the
best one's neighbours (18 kernel factorisations, about 1.15x apart at the default range), with no host
synchronisation in the search; deciding whether any system is due costs one host read per step. Only the system's
own rows count: the padding rows of a batch form a block that is independent of the rest, and its log determinant
is taken out exactly, so the choice is the same alone and in a batch (up to the rounding of the batched factorisation).

Cost: the kernel matrix of a system is ``(M (D + 1))^2`` for ``M`` stored observations, solved every step, so
GPMin is for small systems (tens of atoms), as in the paper; the oldest observation is dropped after ``memory``.
"""

from __future__ import annotations

import torch

from .._graphed import graphed
from .optimizers import Optimizer, _positive, cap_rows

__all__ = ["GPMin"]

GPMIN_BUDGET = 1 << 30  # bytes of kernel matrices per step

_CHUNK = 10  # L-BFGS iterations on the surrogate per CUDA graph


def _surrogate(sf2, x, X, prior, aE, aG, scale):
    """Posterior mean and its gradient at points ``x`` ``[S, P, D]`` (prior variance ``sf2``, length scales ``[S]``)."""
    l2 = (scale ** 2)[:, None, None]
    d = x[:, :, None, :] - X[:, None, :, :]                  # [S, P, M, D]
    e = sf2 * torch.exp(-(d * d).sum(-1) / (2 * l2))         # [S, P, M]
    t = aE[:, None, :] + (d * aG[:, None]).sum(-1) / l2       # [S, P, M]
    val = prior[:, None] + (e * t).sum(-1)
    grad = ((e * t)[..., None] * (-d / l2[..., None]) + e[..., None] * aG[:, None] / l2[..., None]).sum(2)
    return val, grad


@graphed(max_entries=8)
def _minimise_steps(steps, sf2, x, fx, gx, hs, hy, hrho, gam, X, prior, aE, aG, lsc):
    """``steps`` L-BFGS iterations of :meth:`GPMin._minimise` on the state ``(x, fx, gx, hs, hy, hrho, gam)``. About 110
    kernels each, so they are replayed as one CUDA graph (:mod:`turbomace._graphed`; the same bits)."""
    ts = 0.5 ** torch.arange(10, dtype=x.dtype, device=x.device)
    sysi = torch.arange(x.shape[0], device=x.device)
    for _ in range(steps):
        q = gx.clone()
        alphas = []
        for i in reversed(range(hs.shape[0])):
            alphas.append(hrho[i] * (hs[i] * q).sum(-1))
            q = q - alphas[-1][:, None] * hy[i]
        # before the first pair: a step of length l along -g
        first = lsc / torch.linalg.vector_norm(q, dim=-1).clamp_min(1e-300)
        r = torch.where(gam > 0, gam, first)[:, None] * q
        for i in range(hs.shape[0]):
            b = hrho[i] * (hy[i] * r).sum(-1)
            r = r + (alphas.pop() - b)[:, None] * hs[i]
        p = -r
        gp = (gx * p).sum(-1)
        bad = ~(gp < 0)
        p = torch.where(bad[:, None], -gx * (lsc / torch.linalg.vector_norm(gx, dim=-1).clamp_min(1e-300))[:, None], p)
        gp = (gx * p).sum(-1)
        trial = x[:, None] + ts[None, :, None] * p[:, None]  # [S, T, D]
        ft, gt = _surrogate(sf2, trial, X, prior, aE, aG, lsc)
        ok = ft <= fx[:, None] + 1e-4 * ts[None] * gp[:, None]
        pick = torch.where(ok.any(1), ok.to(torch.int64).argmax(1), torch.full_like(fx, -1, dtype=torch.int64))
        move = pick >= 0
        idx = pick.clamp_min(0)
        xn, fn, gn = trial[sysi, idx], ft[sysi, idx], gt[sysi, idx]
        s_new = torch.where(move[:, None], xn - x, torch.zeros_like(x))
        y_new = torch.where(move[:, None], gn - gx, torch.zeros_like(x))
        sy, yy = (s_new * y_new).sum(-1), (y_new * y_new).sum(-1)
        use = move & (sy > 1e-12)
        x = torch.where(move[:, None], xn, x)
        fx = torch.where(move, fn, fx)
        gx = torch.where(move[:, None], gn, gx)
        hs = torch.cat([hs[1:], torch.where(use[:, None], s_new, torch.zeros_like(s_new))[None]])
        hy = torch.cat([hy[1:], torch.where(use[:, None], y_new, torch.zeros_like(y_new))[None]])
        hrho = torch.cat([hrho[1:], torch.where(use, 1 / sy.clamp_min(1e-300), torch.zeros_like(sy))[None]])
        gam = torch.where(use, sy / yy.clamp_min(1e-300), gam)
    return x, fx, gx, hs, hy, hrho, gam


class GPMin(Optimizer):
    """Gaussian-process minimiser (Garijo del Rio, Mortensen and Jacobsen 2019; see :mod:`turbomace.relax.gpmin`).

    Parameters
    ----------
    scale : float
        Kernel length scale ``l`` (Angstrom; default 0.4, the paper's fixed value).
    weight : float
        Prior standard deviation ``sigma_f`` (eV; default 1, the paper's fixed value).
    noise : float
        Noise ``sigma_n`` of the gradient observations (eV/Angstrom; default 0.005); energies get ``sigma_n l``.
        Only the ratio ``noise / weight`` matters.
    memory : int
        Observations kept per system (default 50); the oldest is dropped beyond it.
    maxstep : float
        Longest row displacement per step (Angstrom, default 0.5).
    inner_steps : int
        L-BFGS iterations on the surrogate per step (default 50).
    update_hyperparams : bool
        Choose each system's length scale by maximum marginal likelihood (eq. 15) every ``update_every``
        observations, starting from ``scale`` (default False: ``scale`` is used throughout).
    update_every : int
        Observations between length-scale updates (default 5; the first update is at the ``update_every``-th
        observation, and at least two are needed).
    scale_min, scale_max : float or None
        Range searched for the length scale (Angstrom; default ``scale / 10`` and ``10 * scale``).
    """

    needs_energy = True
    tags = {"X": "hist_row", "G": "hist_row", "E": "hist_sys", "valid": "hist_sys", "head": "sys", "scale": "sys",
            "nobs": "sys"}
    params = ("scale", "weight", "noise", "memory", "maxstep", "inner_steps", "update_hyperparams", "update_every",
              "scale_min", "scale_max")

    def __init__(self, scale=0.4, weight=1.0, noise=0.005, memory=50, maxstep=0.5, inner_steps=50,
                 update_hyperparams=False, update_every=5, scale_min=None, scale_max=None):
        super().__init__(maxstep)
        self.scale = _positive("scale", scale)
        self.weight = _positive("weight", weight)
        self.noise = _positive("noise", noise)
        self.memory = _positive("memory", memory, integer=True, minimum=1)
        self.inner_steps = _positive("inner_steps", inner_steps, integer=True, minimum=1)
        if not isinstance(update_hyperparams, bool):
            raise ValueError(f"update_hyperparams must be True or False, got {update_hyperparams!r}")
        self.update_hyperparams = update_hyperparams
        self.update_every = _positive("update_every", update_every, integer=True, minimum=1)
        self.scale_min = None if scale_min is None else _positive("scale_min", scale_min)
        self.scale_max = None if scale_max is None else _positive("scale_max", scale_max)
        lo, hi = self._scale_range()
        if not lo < hi:
            raise ValueError(f"scale_min must be below scale_max, got {lo!r} and {hi!r}")

    def _scale_range(self):
        lo = self.scale / 10 if self.scale_min is None else self.scale_min
        hi = self.scale * 10 if self.scale_max is None else self.scale_max
        return lo, hi

    def new_state(self, n_rows, n_sys, max_rows, like):
        m, z = self.memory, like.new_zeros
        return {"X": z((m, n_rows, 3)), "G": z((m, n_rows, 3)), "E": z((m, n_sys)),
                "valid": torch.zeros((m, n_sys), dtype=torch.bool, device=like.device),
                "head": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "scale": like.new_full((n_sys,), self.scale),
                "nobs": torch.zeros(n_sys, dtype=torch.int64, device=like.device)}

    # ---- the Gaussian process

    def _dense_hist(self, lay, h):
        """``[M, R, 3]`` history rows -> ``[S, M, D]``."""
        out = h.new_zeros((h.shape[0], lay.n_sys, lay.max_rows, 3))
        out[:, lay.row_sys, lay.row_local] = h
        return out.view(h.shape[0], lay.n_sys, -1).transpose(0, 1)

    def _scales(self, X, scale):
        """Per-system length scales ``[S]`` (``scale``: None for the constructor's value, a float or a tensor)."""
        if scale is None:
            scale = self.scale
        if not torch.is_tensor(scale):
            return X.new_full((X.shape[0],), float(scale))
        return scale.to(X.dtype)

    @staticmethod
    def _prior(E, valid):
        prior = torch.where(valid, E, torch.full_like(E, -torch.inf)).amax(1)
        return torch.where(torch.isfinite(prior), prior, torch.zeros_like(prior))

    def _kernel(self, X, valid, l, sf2, sn):
        """``K(X, X) + Sigma_n`` ``[S, M (D + 1), M (D + 1)]`` for length scales ``l`` ``[S]``, prior variance ``sf2``
        and gradient noise ``sn`` (energies: ``sn l``); invalid observations get a unit diagonal and no coupling."""
        S, M, D = X.shape
        l2 = (l * l)[:, None, None]
        diff = X[:, :, None, :] - X[:, None, :, :]               # [S, M, M, D] X_i - X_j
        k = sf2 * torch.exp(-(diff * diff).sum(-1) / (2 * l2))  # [S, M, M]
        vm = valid[:, :, None] & valid[:, None, :]
        k = k * vm
        n = D + 1
        l2d = l2[..., None]
        K = X.new_zeros((S, M, n, M, n))
        K[:, :, 0, :, 0] = k
        K[:, :, 0, :, 1:] = (k[..., None] * diff / l2d)            # cov(E_i, g_j)
        K[:, :, 1:, :, 0] = (-k[..., None] * diff / l2d).transpose(2, 3)  # cov(g_i, E_j): [S, i, D, j]
        eye = torch.eye(D, dtype=X.dtype, device=X.device)
        l2e = l2[..., None, None]
        K[:, :, 1:, :, 1:] = (k[..., None, None] * (eye / l2e - diff[..., :, None] * diff[..., None, :] / l2e ** 2)
                              ).permute(0, 1, 3, 2, 4)
        K = K.reshape(S, M * n, M * n)
        noise = X.new_full((S, n), sn ** 2)
        noise[:, 0] = (sn * l) ** 2
        diag = torch.where(valid[:, :, None], noise[:, None, :].expand(S, M, n), torch.ones((), dtype=X.dtype, device=X.device))
        return K + torch.diag_embed(diag.reshape(S, M * n))

    def _fit(self, X, G, E, valid, scale=None):
        """Weights ``(prior, aE [S, M], aG [S, M, D])`` of the posterior mean for data ``X``, ``G`` ``[S, M, D]``,
        ``E`` ``[S, M]``, ``valid`` ``[S, M]`` and per-system length scales ``scale`` (default: the constructor's)."""
        S, M, D = X.shape
        n = D + 1
        prior = self._prior(E, valid)
        K = self._kernel(X, valid, self._scales(X, scale), self.weight ** 2, self.noise)
        y = torch.cat([(E - prior[:, None])[..., None], G], -1) * valid[..., None]
        L, _ = torch.linalg.cholesky_ex(K)
        a = torch.cholesky_solve(y.reshape(S, M * n, 1), L).view(S, M, n) * valid[..., None]
        return prior, a[..., 0], a[..., 1:]

    def _log_likelihood(self, X, G, E, valid, l, dims):
        """Log marginal likelihood ``[S]`` (constants dropped, ``sigma_f`` at its maximum for the ratio ``noise /
        weight``) of each system's data at length scales ``l`` ``[S]``, counting only its own ``dims`` ``[S]``
        coordinates: a padding coordinate is zero in every observation, so its gradient components form a block
        independent of the rest (``k / l^2 + r^2 I`` over the valid observations, observed values 0), whose log
        determinant is subtracted once per padding coordinate. A system whose factorisation fails (or whose value is
        not finite) gets ``-inf``, so the search never picks that length scale."""
        S, M, D = X.shape
        n = D + 1
        r = self.noise / self.weight
        prior = self._prior(E, valid)
        y = (torch.cat([(E - prior[:, None])[..., None], G], -1) * valid[..., None]).reshape(S, M * n, 1)
        L, info = torch.linalg.cholesky_ex(self._kernel(X, valid, l, 1.0, r))
        quad = (y * torch.cholesky_solve(y, L)).sum((1, 2))
        logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
        diff = X[:, :, None, :] - X[:, None, :, :]
        k = torch.exp(-(diff * diff).sum(-1) / (2 * (l * l)[:, None, None]))
        vm = valid[:, :, None] & valid[:, None, :]
        A = k * vm / (l * l)[:, None, None] + torch.diag_embed(torch.where(valid, X.new_full((), r * r),
                                                                           X.new_ones(())))
        La, info_a = torch.linalg.cholesky_ex(A)
        logdet = logdet - (D - dims) * 2 * torch.log(torch.diagonal(La, dim1=1, dim2=2)).sum(1)
        N = valid.sum(1) * (dims + 1)
        ll = -0.5 * N * torch.log(quad.clamp_min(1e-300) / N.clamp_min(1)) - 0.5 * logdet
        ok = (info == 0) & (info_a == 0) & torch.isfinite(ll)
        return torch.where(ok, ll, torch.full_like(ll, -torch.inf))  # argmax would pick a NaN

    def _best_scale(self, X, G, E, valid, dims):
        """Length scale ``[S]`` of largest likelihood: nine log-spaced values over ``[scale_min, scale_max]``, then
        nine from the best one's lower to its upper neighbour. NaN for a system with no usable value (every
        factorisation failed); the caller then keeps its current length scale."""
        lo, hi = self._scale_range()
        t = torch.linspace(0, 1, 9, dtype=X.dtype, device=X.device)
        coarse = lo * (hi / lo) ** t                                  # [9]
        S = X.shape[0]
        ll = torch.stack([self._log_likelihood(X, G, E, valid, coarse[i].expand(S), dims) for i in range(9)], 1)
        i = ll.argmax(1)
        a, b = coarse[(i - 1).clamp_min(0)], coarse[(i + 1).clamp_max(8)]
        fine = a[:, None] * (b / a)[:, None] ** t[None, :]           # [S, 9]
        ll = torch.stack([self._log_likelihood(X, G, E, valid, fine[:, j], dims) for j in range(9)], 1)
        top, j = ll.max(1)
        best = fine[torch.arange(S, device=X.device), j]
        return torch.where(torch.isfinite(top), best, torch.full_like(best, torch.nan))

    def _surrogate(self, x, X, prior, aE, aG, scale=None):
        """Posterior mean and its gradient at points ``x`` ``[S, P, D]``."""
        return _surrogate(self.weight ** 2, x, X, prior, aE, aG, self._scales(X, scale))

    def _minimise(self, x0, X, prior, aE, aG, mem=10, scale=None):
        """Batched L-BFGS (Nocedal and Wright, Algorithm 7.4) on the surrogate from ``x0`` ``[S, D]``."""
        S, D = x0.shape
        sf2, lsc = self.weight ** 2, self._scales(X, scale)
        fx, gx = _surrogate(sf2, x0[:, None], X, prior, aE, aG, lsc)
        # the pairs, oldest first (a pair a system did not use is zero and contributes nothing), 1 / s.y of each, and
        # s.y / y.y of the newest used pair (0 before the first)
        state = (x0, fx[:, 0], gx[:, 0], x0.new_zeros((mem, S, D)), x0.new_zeros((mem, S, D)), x0.new_zeros((mem, S)),
                 x0.new_zeros(S))
        for done in range(0, self.inner_steps, _CHUNK):
            state = _minimise_steps(min(_CHUNK, self.inner_steps - done), sf2, *state, X, prior, aE, aG, lsc)
        return state[0]

    # ---- the step

    def step(self, st, lay, x, f, live, energy=None):
        if energy is None:
            raise ValueError("GPMin needs the energy of every system (needs_energy)")
        m = self.memory
        n_dense = (m * (3 * lay.max_rows + 1)) ** 2 * 8 * lay.n_sys
        if n_dense > GPMIN_BUDGET:
            raise ValueError(f"GPMin: kernel matrices of {lay.n_sys} systems of up to {lay.max_rows} rows with memory "
                             f"{m} need {n_dense / 2 ** 30:.1f} GiB per step (budget {GPMIN_BUDGET >> 30} GiB): use "
                             "smaller batches (max_systems), a smaller memory, or L-BFGS for large systems")
        k = st["head"]
        rows = torch.arange(x.shape[0], device=x.device)
        sysi = torch.arange(lay.n_sys, device=x.device)
        kr, lr = k[lay.row_sys], lay.rows(live)
        st["X"][kr, rows] = torch.where(lr, x, st["X"][kr, rows])
        st["G"][kr, rows] = torch.where(lr, -f, st["G"][kr, rows])
        st["E"][k, sysi] = torch.where(live, energy.to(x.dtype), st["E"][k, sysi])
        st["valid"][k, sysi] = st["valid"][k, sysi] | live
        st["head"] = torch.where(live, (k + 1) % m, k)
        st["nobs"] = st["nobs"] + live.to(torch.int64)
        X, G = self._dense_hist(lay, st["X"]), self._dense_hist(lay, st["G"])
        E, valid = st["E"].T, st["valid"].T
        if self.update_hyperparams:
            n = st["nobs"]
            due = live & (n >= 2) & (n % self.update_every == 0)
            if bool(due.any()):  # the step's one extra host read
                dims = 3 * torch.bincount(lay.row_sys, minlength=lay.n_sys).to(x.dtype)
                best = self._best_scale(X, G, E, valid, dims)
                st["scale"] = torch.where(due & torch.isfinite(best), best, st["scale"])
        scale = st["scale"]
        prior, aE, aG = self._fit(X, G, E, valid, scale)
        xd = self._dense_hist(lay, x[None])[:, 0]
        xs = self._minimise(xd, X, prior, aE, aG, scale=scale)
        step = (xs - xd).view(lay.n_sys, lay.max_rows, 3)[lay.row_sys, lay.row_local]
        return cap_rows(lay, step, self.maxstep) * lr
