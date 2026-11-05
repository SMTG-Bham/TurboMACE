"""GPMin, the Gaussian-process minimiser of E. Garijo del Rio, J. J. Mortensen and K. W. Jacobsen, Phys. Rev. B 100,
104103 (2019) (arXiv:1808.08588), batched per system (#45).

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
minimum is ``x_1 + l f_1/|f_1|`` (eq. 14). The kernel's hyperparameters are fixed (the paper's GPMin with fixed
parameters; its marginal-likelihood update, eq. 15, is not implemented).

Cost: the kernel matrix of a system is ``(M (D + 1))^2`` for ``M`` stored observations, solved every step, so
GPMin is for small systems (tens of atoms), as in the paper; the oldest observation is dropped after ``memory``.
"""

from __future__ import annotations

import torch

from .optimizers import Optimizer, _positive, cap_rows

__all__ = ["GPMin"]

GPMIN_BUDGET = 1 << 30  # bytes of kernel matrices per step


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
    """

    needs_energy = True
    tags = {"X": "hist_row", "G": "hist_row", "E": "hist_sys", "valid": "hist_sys", "head": "sys"}
    params = ("scale", "weight", "noise", "memory", "maxstep", "inner_steps")

    def __init__(self, scale=0.4, weight=1.0, noise=0.005, memory=50, maxstep=0.5, inner_steps=50):
        super().__init__(maxstep)
        self.scale = _positive("scale", scale)
        self.weight = _positive("weight", weight)
        self.noise = _positive("noise", noise)
        self.memory = _positive("memory", memory, integer=True, minimum=1)
        self.inner_steps = _positive("inner_steps", inner_steps, integer=True, minimum=1)

    def new_state(self, n_rows, n_sys, max_rows, like):
        m, z = self.memory, like.new_zeros
        return {"X": z((m, n_rows, 3)), "G": z((m, n_rows, 3)), "E": z((m, n_sys)),
                "valid": torch.zeros((m, n_sys), dtype=torch.bool, device=like.device),
                "head": torch.zeros(n_sys, dtype=torch.int64, device=like.device)}

    # ---- the Gaussian process

    def _dense_hist(self, lay, h):
        """``[M, R, 3]`` history rows -> ``[S, M, D]``."""
        out = h.new_zeros((h.shape[0], lay.n_sys, lay.max_rows, 3))
        out[:, lay.row_sys, lay.row_local] = h
        return out.view(h.shape[0], lay.n_sys, -1).transpose(0, 1)

    def _fit(self, X, G, E, valid):
        """Weights ``(prior, aE [S, M], aG [S, M, D])`` of the posterior mean for data ``X``, ``G`` ``[S, M, D]``,
        ``E`` ``[S, M]``, ``valid`` ``[S, M]``."""
        S, M, D = X.shape
        l2, sf2 = self.scale ** 2, self.weight ** 2
        prior = torch.where(valid, E, torch.full_like(E, -torch.inf)).amax(1)
        prior = torch.where(torch.isfinite(prior), prior, torch.zeros_like(prior))
        diff = X[:, :, None, :] - X[:, None, :, :]               # [S, M, M, D] X_i - X_j
        k = sf2 * torch.exp(-(diff * diff).sum(-1) / (2 * l2))  # [S, M, M]
        vm = valid[:, :, None] & valid[:, None, :]
        k = k * vm
        n = D + 1
        K = X.new_zeros((S, M, n, M, n))
        K[:, :, 0, :, 0] = k
        K[:, :, 0, :, 1:] = (k[..., None] * diff / l2)            # cov(E_i, g_j)
        K[:, :, 1:, :, 0] = (-k[..., None] * diff / l2).transpose(2, 3)  # cov(g_i, E_j): [S, i, D, j]
        eye = torch.eye(D, dtype=X.dtype, device=X.device)
        K[:, :, 1:, :, 1:] = (k[..., None, None] * (eye / l2 - diff[..., :, None] * diff[..., None, :] / l2 ** 2)
                              ).permute(0, 1, 3, 2, 4)
        K = K.reshape(S, M * n, M * n)
        noise = torch.full((n,), self.noise ** 2, dtype=X.dtype, device=X.device)
        noise[0] = (self.noise * self.scale) ** 2
        diag = torch.where(valid[:, :, None], noise.expand(S, M, n), torch.ones((), dtype=X.dtype, device=X.device))
        K = K + torch.diag_embed(diag.reshape(S, M * n))
        y = torch.cat([(E - prior[:, None])[..., None], G], -1) * valid[..., None]
        L, _ = torch.linalg.cholesky_ex(K)
        a = torch.cholesky_solve(y.reshape(S, M * n, 1), L).view(S, M, n) * valid[..., None]
        return prior, a[..., 0], a[..., 1:]

    def _surrogate(self, x, X, prior, aE, aG):
        """Posterior mean and its gradient at points ``x`` ``[S, P, D]``."""
        l2, sf2 = self.scale ** 2, self.weight ** 2
        d = x[:, :, None, :] - X[:, None, :, :]                  # [S, P, M, D]
        e = sf2 * torch.exp(-(d * d).sum(-1) / (2 * l2))         # [S, P, M]
        t = aE[:, None, :] + (d * aG[:, None]).sum(-1) / l2       # [S, P, M]
        val = prior[:, None] + (e * t).sum(-1)
        grad = ((e * t)[..., None] * (-d / l2) + e[..., None] * aG[:, None] / l2).sum(2)
        return val, grad

    def _minimise(self, x0, X, prior, aE, aG, mem=10):
        """Batched L-BFGS (Nocedal and Wright, Algorithm 7.4) on the surrogate from ``x0`` ``[S, D]``."""
        S = x0.shape[0]
        ts = 0.5 ** torch.arange(10, dtype=x0.dtype, device=x0.device)
        x = x0.clone()
        fx, gx = self._surrogate(x[:, None], X, prior, aE, aG)
        fx, gx = fx[:, 0], gx[:, 0]
        hs, hy = [], []  # pairs; a pair a system did not use is zero there and contributes nothing
        gam = torch.zeros_like(fx)  # s.y / y.y of the newest used pair; 0 before the first
        for _ in range(self.inner_steps):
            q = gx.clone()
            alphas = []
            for s_, y_ in reversed(list(zip(hs, hy))):
                sy = (s_ * y_).sum(-1)
                rho = torch.where(sy > 0, 1 / sy.clamp_min(1e-300), torch.zeros_like(sy))
                a_ = rho * (s_ * q).sum(-1)
                q = q - a_[:, None] * y_
                alphas.append((a_, rho))
            # before the first pair: a step of length l along -g
            first = self.scale / torch.linalg.vector_norm(q, dim=-1).clamp_min(1e-300)
            r = torch.where(gam > 0, gam, first)[:, None] * q
            for (s_, y_), (a_, rho) in zip(zip(hs, hy), reversed(alphas)):
                b_ = rho * (y_ * r).sum(-1)
                r = r + (a_ - b_)[:, None] * s_
            p = -r
            gp = (gx * p).sum(-1)
            bad = ~(gp < 0)
            p = torch.where(bad[:, None], -gx * (self.scale / torch.linalg.vector_norm(gx, dim=-1).clamp_min(1e-300))
                            [:, None], p)
            gp = (gx * p).sum(-1)
            trial = x[:, None] + ts[None, :, None] * p[:, None]  # [S, T, D]
            ft, gt = self._surrogate(trial, X, prior, aE, aG)
            ok = ft <= fx[:, None] + 1e-4 * ts[None] * gp[:, None]
            pick = torch.where(ok.any(1), ok.to(torch.int64).argmax(1), torch.full_like(fx, -1, dtype=torch.int64))
            move = pick >= 0
            idx = pick.clamp_min(0)
            xn = trial[torch.arange(S), idx]
            fn, gn = ft[torch.arange(S), idx], gt[torch.arange(S), idx]
            s_new = torch.where(move[:, None], xn - x, torch.zeros_like(x))
            y_new = torch.where(move[:, None], gn - gx, torch.zeros_like(x))
            use = move & ((s_new * y_new).sum(-1) > 1e-12)
            x = torch.where(move[:, None], xn, x)
            fx = torch.where(move, fn, fx)
            gx = torch.where(move[:, None], gn, gx)
            hs.append(torch.where(use[:, None], s_new, torch.zeros_like(s_new)))
            hy.append(torch.where(use[:, None], y_new, torch.zeros_like(y_new)))
            sy_n, yy_n = (s_new * y_new).sum(-1), (y_new * y_new).sum(-1)
            gam = torch.where(use, sy_n / yy_n.clamp_min(1e-300), gam)
            if len(hs) > mem:
                hs.pop(0)
                hy.pop(0)
        return x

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
        X, G = self._dense_hist(lay, st["X"]), self._dense_hist(lay, st["G"])
        E, valid = st["E"].T, st["valid"].T
        prior, aE, aG = self._fit(X, G, E, valid)
        xd = self._dense_hist(lay, x[None])[:, 0]
        xs = self._minimise(xd, X, prior, aE, aG)
        step = (xs - xd).view(lay.n_sys, lay.max_rows, 3)[lay.row_sys, lay.row_local]
        return cap_rows(lay, step, self.maxstep) * lr
