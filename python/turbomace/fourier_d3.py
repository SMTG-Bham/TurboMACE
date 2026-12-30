"""Reciprocal-space DFT-D3(BJ) for fully periodic cells: FourierD3.

Implements the method of V. Valeeva, C. H. Ho, M. Geiger, F. Pellegrini, G. Csanyi, E. Kucukbenli and C. Ortner,
"A fast summation method for the DFT-D3 dispersion correction", arXiv:2607.15103 (2026), from the paper:

* the C6 reference tensor is decomposed once into a low-rank sum, ``C6_ref(X, p; Y, q) = sum_l lam_l v_l,X(p) v_l,Y(q)``
  (eigendecomposition of the symmetric block matrix of the reference tensor, truncated at a relative tolerance), which
  makes the coefficient of a pair a sum of products of atom-centred factors
  ``C_l,i = sum_p v_l,Zi(p) L_ip / sum_p L_ip`` (``L_ip = exp(-4 (theta_i - theta_p)^2)``);
* the dispersion sum of each rank and element pair is a lattice sum of the BJ-damped potential
  ``phi_XY(r) = s6 / (r^6 + R^6) + s8 kappa / (r^8 + R^8)`` (``R = a1 sqrt(kappa) + a2``, ``kappa = 3 Q_X Q_Y``) without
  a real-space cutoff: ``E = V_self - 1 / (2 Omega) sum_l lam_l sum_XY sum_k phi^_XY(|k|) S_X^l(k) S_Y^l(-k)`` with
  ``V_self = 1/2 sum_l sum_i lam_l C_l,i^2 phi_ZiZi(0)``; ``phi^`` is the analytic Fourier transform (residues,
  :func:`fourier_potential`);
* the structure factors come from smooth particle mesh Ewald (cardinal B-spline spreading and the Euler-spline
  correction, Essmann et al. 1995; ``summation="mesh"``) or from the explicit reciprocal vectors up to ``k_cut``
  (``summation="direct"``, the paper's Ewald reference);
* the only real-space cutoff is that of the coordination numbers, which use the paper's modified counting function
  (its Eq. 18): the standard one with the steepness ``16`` replaced beyond ``R_mid = (R_cov + R_cut) / 2`` by
  ``16 + ((r - R_mid) / (R_cut - r))^2``, so that it vanishes smoothly at ``R_cut`` (6 Angstrom by default).

It is a modified model: it does not reproduce the finite-cutoff D3 numbers of :class:`turbomace.Dispersion` (the
counting function differs and the dispersion sum is not truncated), and has no three-body term. Energies, forces and
the strain derivative come from autograd (torch, CPU or CUDA, float64).
"""

from __future__ import annotations

import math
import operator
from functools import lru_cache

import numpy as np
import torch

from ._batching import _structure_list
from ._stress import stress_volume
from .dispersion import Dispersion, _host_module
from .neighbors import SkinGraphBuilder, build_graph, check_skin, resolve_skin

__all__ = ["FourierD3", "fourier_potential"]

_BOHR = 0.5291772105638411
_HARTREE = 27.211386024367243
_MESH_BY_ATOMS = ((200, 16), (2000, 32), (20000, 64))  # the paper's Table 1; larger systems 128
_MESH_SPACING = 0.8  # Angstrom: the table fits compact cells, a longer axis gets more points (fd3_setup.cpp too)


# ---------------------------------------------------------------------------------------------- Fourier transform
def fourier_potential(k, radius, power):
    """Three-dimensional Fourier transform of ``1 / (r^power + radius^power)`` at wave numbers ``k`` (inverse length).

    ``4 pi / k * int_0^inf r sin(k r) / (r^n + R^n) dr``, evaluated by residues: with the poles
    ``z_m = R exp(i pi (2 m + 1) / n)`` of the upper half plane (``m < n / 2``),
    ``phi^(k) = 4 pi^2 / k * Re sum_m z_m^(2 - n) exp(i k z_m) / n``. At ``k = 0`` the limit is
    ``4 pi^2 R^(3 - n) / (n sin(3 pi / n))``. ``radius`` is a number or a tensor (broadcast against ``k``).
    """
    n = power
    k = torch.as_tensor(k)
    radius = torch.as_tensor(radius, dtype=k.dtype, device=k.device)
    zero = k < 1e-12
    ks = torch.where(zero, torch.ones_like(k), k)
    total = torch.zeros_like(ks)
    for m in range(n // 2):
        angle = math.pi * (2 * m + 1) / n
        phase = ks * radius * math.cos(angle) + (2 - n) * angle
        total = total + radius ** (2 - n) * torch.exp(-ks * radius * math.sin(angle)) * torch.cos(phase) / n
    value = 4 * math.pi ** 2 * total / ks
    limit = 4 * math.pi ** 2 * radius ** (3 - n) / (n * math.sin(3 * math.pi / n))
    return torch.where(zero, limit.expand_as(value), value)


# ---------------------------------------------------------------------------------------------- decomposition
@lru_cache(maxsize=16)
def _decompose(numbers: tuple, tolerance: float, max_rank: int):
    """Low-rank factors of the C6 reference tensor of the elements ``numbers`` (ascending, unique).

    Returns ``(tables, lam, v, error)``: the reference tables, the eigenvalues ``lam[l]``, the eigenvector components
    ``v[X, p, l]`` (zero for missing references) and the maximum relative error over the nonzero reference
    coefficients of the truncated sum.
    """
    host = _host_module()
    if not hasattr(host, "_d3_reference_tables"):
        raise RuntimeError("turbomace was built without dispersion support (TURBOMACE_DISPERSION=OFF)")
    t = {k: np.asarray(v) for k, v in host._d3_reference_tables(np.asarray(numbers, dtype=np.int32)).items()}
    s = len(numbers)
    nref = t["nref"].astype(int)
    rows = [(x, p) for x in range(s) for p in range(nref[x])]
    m = np.zeros((len(rows), len(rows)))
    for i, (x, p) in enumerate(rows):
        for j, (y, q) in enumerate(rows):
            m[i, j] = t["c6"][x, y, p, q]
    if not np.allclose(m, m.T, rtol=0, atol=1e-12 * max(1.0, np.abs(m).max())):
        raise RuntimeError("the C6 reference tensor is not symmetric")
    w, vec = np.linalg.eigh(m)
    order = np.argsort(-np.abs(w))
    w, vec = w[order], vec[:, order]
    mask = m != 0.0
    limit = len(w) if max_rank <= 0 else min(max_rank, len(w))
    rank, error = limit, 0.0
    for r in range(1, limit + 1):
        approx = (vec[:, :r] * w[:r]) @ vec[:, :r].T
        error = float(np.abs(1.0 - approx[mask] / m[mask]).max()) if mask.any() else 0.0
        rank = r
        if error <= tolerance:
            break
    v = np.zeros((s, 7, rank))
    for i, (x, p) in enumerate(rows):
        v[x, p] = vec[i, :rank]
    return t, w[:rank].copy(), v, error


# ---------------------------------------------------------------------------------------------- B-splines
def _spline_weights(t, order):
    """Cardinal B-spline values ``M_order(t + k)``, ``k = 0..order-1``, for ``t`` in [0, 1): ``t.shape + (order,)``."""
    w = [torch.ones_like(t)]
    for n in range(2, order + 1):
        new = []
        for k in range(n):
            value = 0.0
            if k < n - 1:
                value = value + (t + k) * w[k]
            if k >= 1:
                value = value + (n - t - k) * w[k - 1]
            new.append(value / (n - 1))
        w = new
    return torch.stack(w, -1)


def _euler_moduli(mesh, order, dtype, device):
    """``B(m) = |b(m)|^2`` of the Euler exponential spline, as a ``(K0, K1, K2)`` product of the three axes."""
    at_integers = _spline_weights(torch.zeros((), dtype=torch.float64), order).numpy()  # M(k), k = 0..order-1
    out = None
    for axis, k in enumerate(mesh):
        m = np.fft.fftfreq(k, d=1.0 / k)
        phase = np.exp(2j * np.pi * np.outer(m / k, np.arange(order - 1)))
        denominator = (phase * at_integers[1:order][None, :]).sum(1)
        shape = [1, 1, 1]
        shape[axis] = k
        b = torch.as_tensor(1.0 / np.abs(denominator) ** 2, dtype=dtype, device=device).reshape(shape)
        out = b if out is None else out * b
    return out


def _fft_size(points):
    """The smallest even size of at least ``points`` with no prime factor above 5."""
    size = points + points % 2
    while True:
        rest = size
        for p in (2, 3, 5):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return size
        size += 2


class FourierD3:
    """Reciprocal-space D3(BJ) of fully periodic cells (the method of arXiv:2607.15103, see the module docstring).

    As a model correction, pass an instance as ``turbomace.load(..., dispersion=FourierD3(...))`` (or to any driver
    that takes ``dispersion=``): the model then adds the native FourierD3 of every fully periodic system instead of
    real-space D3. Real-space :class:`turbomace.Dispersion` stays the default; this is opt-in only. Native
    evaluation uses mesh summation and ignores ``device``, ``skin``, ``k_cut`` (the model's device decides) and
    supports B-spline orders up to 12 and at most 32 elements per system.

    Parameters
    ----------
    method : str, optional
        Functional name of the D3(BJ) tables (as :class:`turbomace.Dispersion`); gives ``s6, s8, a1, a2``.
    parameters : mapping, optional
        Explicit ``s6, s8, a1, a2`` (atomic units; ``a2`` in bohr) instead of ``method``. The damping radius
        ``a1 sqrt(3 Q_X Q_Y) + a2`` must be positive for every pair of elements in the structure.
    cn_cutoff : float, optional
        Real-space cutoff of the coordination numbers in Angstrom (default 6, the paper's value).
        It must exceed the sum of the D3-scaled covalent radii for each element pair in the structure.
    summation : {"mesh", "direct"}, optional
        Smooth particle mesh Ewald (default) or the explicit sum over the reciprocal vectors up to ``k_cut``.
    mesh : int or sequence of int, optional
        Mesh points per axis (an integer for all three). With neither mesh option, use the paper's Table 1 by atom count
        (16, 32, 64, 128 for up to 200, 2000, 20000 and more atoms), and more points along a lattice vector where
        that would space them by more than 0.8 Angstrom: the next even size with no prime factor above 5. An MD run,
        a relaxation and a LAMMPS run keep the mesh of their first cell, so that the energy has no jumps as the cell
        changes; a vector gets a quarter more points when they become more than 1 Angstrom apart. Separate
        calculations follow the cell. Set ``mesh`` to keep it fixed there.
    mesh_spacing : float, optional
        Maximum spacing in Angstrom along each lattice vector. Mesh summation uses at least four points per axis
        and rounds up each vector length divided by the spacing. Mutually exclusive with an explicit ``mesh``.
    skin : float or "auto", optional
        Verlet skin in Angstrom for the coordination list. Zero (default) builds a fresh graph.
    order : int, optional
        B-spline order of the mesh (even, default 6).
    k_cut : float, optional
        Reciprocal cutoff in inverse Angstrom of ``summation="direct"`` (default 9, the paper's converged
        reference).
    rank_tol : float, optional
        Largest relative error of the reference C6 of the low-rank decomposition (default 1e-4, the paper's);
        ``max_rank`` caps the rank (0: none).
    device : str, optional
        ``"cpu"`` or ``"cuda"``; the computation is float64 torch (FFTs from ``torch.fft``).
    backend : {"torch", "native"}, optional
        What :meth:`compute` runs: the torch autograd reference (default) or the native kernels (host OpenMP or
        CUDA, mesh summation only), which match it to float64 rounding.

    Attributes
    ----------
    info : dict
        Diagnostics of the last call: ``mesh`` (or ``None``), ``order``, ``rank``, ``rank_error``, ``cn_edges``,
        ``k_vectors``. ``cn_edges`` includes skin neighbours and ``cn_rebuilt`` indicates a fresh list.

    Raises
    ------
    ValueError
        For structures that are not fully periodic with a nonsingular cell (there is no silent fallback to real
        space), damping radii that are not positive, unknown methods and invalid options.
    """

    # the dispersion-configuration interface of turbomace.Dispersion that the model and drivers read
    model = "fourier_d3"
    atm = False
    charge = None
    ewald = "upstream"

    def __init__(self, method=None, *, parameters=None, cn_cutoff=6.0, summation="mesh", mesh=None, mesh_spacing=None,
                 order=6, k_cut=9.0, rank_tol=1e-4, max_rank=0, device="cpu", skin=0., backend="torch"):
        if backend not in ("torch", "native"):
            raise ValueError("backend must be 'torch' or 'native'")
        self.backend = backend
        self.method = method
        self._contexts = {}
        if parameters is not None:
            if method is not None or set(parameters) != {"s6", "s8", "a1", "a2"}:
                raise ValueError("pass either a method or parameters with exactly s6, s8, a1 and a2")
            values = {k: float(parameters[k]) for k in ("s6", "s8", "a1", "a2")}
        else:
            if not isinstance(method, str) or not method:
                raise ValueError("FourierD3 requires a method name or explicit parameters")
            resolved = Dispersion(model="d3", method=method, atm=False).resolved_parameters
            values = {k: resolved[k] for k in ("s6", "s8", "a1", "a2")}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("parameters must be finite")
        self.parameters = values
        self.cn_cutoff = float(cn_cutoff)
        self.skin = check_skin(skin)
        self._cn_graph = None
        if not (math.isfinite(self.cn_cutoff) and self.cn_cutoff > 0):
            raise ValueError("cn_cutoff must be finite and positive")
        if summation not in ("mesh", "direct"):
            raise ValueError("summation must be 'mesh' or 'direct'")
        self.summation = summation
        if mesh is not None:
            mesh = (operator.index(mesh),) * 3 if np.isscalar(mesh) else tuple(operator.index(n) for n in mesh)
            if len(mesh) != 3 or min(mesh) < 4:
                raise ValueError("mesh needs three dimensions of at least four points")
        self.mesh = mesh
        self.mesh_spacing = None if mesh_spacing is None else float(mesh_spacing)
        if self.mesh_spacing is not None:
            if mesh is not None or summation != "mesh":
                raise ValueError("mesh_spacing requires mesh summation and is mutually exclusive with an explicit mesh")
            if not (math.isfinite(self.mesh_spacing) and self.mesh_spacing > 0):
                raise ValueError("mesh_spacing must be finite and positive")
        self.order = operator.index(order)
        if self.order < 4 or self.order % 2:
            raise ValueError("order must be an even integer of at least 4")
        self.k_cut = float(k_cut)
        if not (math.isfinite(self.k_cut) and self.k_cut > 0):
            raise ValueError("k_cut must be finite and positive")
        self.rank_tol = float(rank_tol)
        if not (math.isfinite(self.rank_tol) and self.rank_tol >= 0):
            raise ValueError("rank_tol must be finite and nonnegative")
        self.max_rank = operator.index(max_rank)
        dev = torch.device(device)
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        self.device = str(torch.device("cuda", torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None
                          else dev)
        self.info = {}

    # ------------------------------------------------------------------------------------------------------
    def _mesh_for(self, n_atoms, cell):
        if self.mesh is not None:
            return self.mesh
        if self.mesh_spacing is not None:
            return tuple(max(4, math.ceil(length / self.mesh_spacing)) for length in np.linalg.norm(cell, axis=1))
        size = next((size for limit, size in _MESH_BY_ATOMS if n_atoms <= limit), 128)
        return tuple(_fft_size(max(size, math.ceil(length / _MESH_SPACING))) for length in np.linalg.norm(cell, axis=1))

    # ------------------------------------------------------------------------------------------ native
    def _native_options(self):
        return dict(self.parameters, cn_cutoff=self.cn_cutoff, mesh=None if self.mesh is None else list(self.mesh),
                    mesh_spacing=self.mesh_spacing, order=self.order, rank_tol=self.rank_tol, max_rank=self.max_rank)

    def _check_native(self, device):
        """Raise unless the native kernels can evaluate this configuration on ``device`` (a model device string)."""
        if self.summation != "mesh":
            raise ValueError("native FourierD3 uses mesh summation; summation='direct' is the torch reference only")
        if self.order > 12:
            raise ValueError("native FourierD3 supports B-spline orders up to 12")
        dev = str(device)
        if dev.startswith("cuda"):
            from . import _core
            if not getattr(_core, "has_cuda_fourier_d3", False):
                raise RuntimeError("turbomace was built without the CUDA FourierD3 (TURBOMACE_DISPERSION=OFF or no CUDA)")
        elif dev == "cpu" or dev == "metal":
            from . import _core
            if not getattr(_core, "has_host_dispersion", False):
                raise RuntimeError("turbomace was built without dispersion support (TURBOMACE_DISPERSION=OFF)")
        else:
            raise ValueError(f"native FourierD3 runs on CPU, CUDA and Metal (host) models, not on {dev!r}")

    @property
    def resolved_parameters(self):
        """The native configuration (parameters in atomic units, cutoffs and spacings in Angstrom)."""
        return self._native_options()

    @property
    def cutoff(self):
        return None

    def total_charges(self, n_systems, supplied=None):  # D3 does not depend on the charge
        return np.zeros(n_systems)

    def charges_from_atoms(self, atoms_list):
        return None

    def create_context(self, numbers, device=0, *, charge=None, indices=None):
        """A native context of one system: ``device`` ``"cpu"`` (host, OpenMP float64) or a CUDA device index."""
        from . import _core
        numbers = np.ascontiguousarray(numbers, dtype=np.int32)
        if indices is not None:
            indices = np.ascontiguousarray(indices, dtype=np.int32)
        if isinstance(device, str):
            if device != "cpu":
                raise ValueError("device must be 'cpu' or a CUDA device index")
            return _host_module().HostFourierD3Context(numbers, self._native_options(), indices=indices)
        if not getattr(_core, "has_cuda_fourier_d3", False):
            raise RuntimeError("turbomace was built without the CUDA FourierD3")
        return _core.CudaFourierD3Context(numbers, self._native_options(), int(device), indices=indices)

    def _compute_native(self, structures, single, forces, stress):
        dev = torch.device(self.device)
        self._check_native(dev.type)
        energies, stresses, gradients = [], [], []
        for at in structures:
            self._check(at)
            key = tuple(int(z) for z in at.numbers)
            context = self._contexts.get(key)
            if context is None:
                self._contexts.clear()  # one cached context: MD and relaxations keep the composition
                context = self._contexts[key] = self.create_context(
                    at.numbers, "cpu" if dev.type == "cpu" else (dev.index or 0))
            n = len(at)
            cell = np.ascontiguousarray(at.cell.array, dtype=np.float64)
            pbc = [bool(v) for v in at.pbc]
            if dev.type == "cpu":
                e, f, w = np.zeros(1), np.zeros((n, 3)), np.zeros((3, 3))
                pos = np.ascontiguousarray(at.positions, dtype=np.float64)
                context.compute_ptr(pos.ctypes.data, cell, pbc, e.ctypes.data, f.ctypes.data if forces else 0,
                                    w.ctypes.data if stress else 0, 0, 0, 0, False)
            else:
                pos = torch.as_tensor(np.asarray(at.positions), dtype=torch.float64, device=dev)
                out = torch.zeros(1 + 3 * n + 9, dtype=torch.float64, device=dev)
                base = out.data_ptr()
                context.compute_ptr(pos.data_ptr(), cell, pbc, base, base + 8 if forces else 0,
                                    base + 8 * (1 + 3 * n) if stress else 0, 0, 0,
                                    torch.cuda.current_stream(dev).cuda_stream, False)
                host = out.cpu().numpy()
                e, f, w = host[:1], host[1:1 + 3 * n].reshape(n, 3), host[1 + 3 * n:].reshape(3, 3)
            energies.append(float(e[0]))
            if forces:
                gradients.append(f.copy())
            if stress:
                stresses.append(w / stress_volume(at.cell.array, at.pbc))
            info = context.info
            self.info.update(mesh=tuple(int(info[f"mesh{a}"]) for a in range(3)), order=self.order,
                             rank=int(info["rank"]), rank_error=info["rank_error"], k_vectors=None,
                             cn_edges=int(info.get("cn_edges", -1)), cn_rebuilt=True, native=info)
        out = {"energy": energies[0] if single else np.asarray(energies)}
        if forces:
            out["forces"] = np.concatenate(gradients) if gradients else np.empty((0, 3))
        if stress:
            out["stress"] = stresses[0] if single else np.asarray(stresses).reshape(-1, 3, 3)
        return out

    @staticmethod
    def _check(atoms):
        if not atoms.pbc.all() or abs(np.linalg.det(np.asarray(atoms.cell))) < 1e-10:
            raise ValueError("FourierD3 requires a fully periodic structure with a nonsingular cell "
                             "(it never falls back to real-space D3)")

    def coordination_numbers(self, pos, strain, numbers_index, graph, tables):
        """The modified coordination numbers (the paper's Eq. 18) of every atom; positions in Angstrom."""
        # Near r_cut the steepness diverges. The logistic argument tends to -infinity
        # only if r_cut is strictly beyond the scaled pair radius, including self-images.
        minimum_cutoff = 2.0 * float(np.max(tables["rcov"])) * _BOHR
        if self.cn_cutoff <= minimum_cutoff:
            raise ValueError(f"cn_cutoff={self.cn_cutoff:.16g} Å must exceed the largest D3-scaled pair radius "
                             f"({minimum_cutoff:.16g} Å) for smooth coordination numbers")
        sender, receiver, shifts = graph
        dtype, dev = pos.dtype, pos.device
        dr = (pos[receiver] - pos[sender]) + shifts
        dr = dr + (dr[:, None, :] @ strain).squeeze(1)
        r = torch.linalg.vector_norm(dr, dim=1) / _BOHR
        rc = torch.as_tensor(tables["rcov"], dtype=dtype, device=dev)  # D3-scaled covalent radii (bohr)
        rc_pair = rc[numbers_index[sender]] + rc[numbers_index[receiver]]
        rcut = self.cn_cutoff / _BOHR
        # R_cov of the pair is the unscaled sum (3/4 of the D3-scaled one); the counting function has 4 R_cov / (3 r)
        rmid = 0.5 * (0.75 * rc_pair + rcut)
        over = (r > rmid) & (r < rcut)  # skin pairs at the cutoff must not divide by zero in backward
        denominator = torch.where(over, rcut - r, torch.ones_like(r))
        steep = torch.where(over, 16.0 + ((r - rmid) / denominator) ** 2, torch.full_like(r, 16.0))
        theta_edge = torch.where(r < rcut, torch.sigmoid(steep * (rc_pair / r - 1.0)), torch.zeros_like(r))
        return torch.zeros(len(pos), dtype=dtype, device=dev).index_add(0, sender, theta_edge)

    def coefficients(self, theta, numbers_index, decomposition):
        """The atom-centred factors ``C_l,i`` of the low-rank C6 (Eq. 22 of the paper): ``[N, rank]``."""
        tables, _, v, _ = decomposition
        dtype, dev = theta.dtype, theta.device
        cn_ref = torch.as_tensor(tables["ref_cn"], dtype=dtype, device=dev)
        nref = torch.as_tensor(tables["nref"], dtype=torch.long, device=dev)
        valid = torch.arange(7, device=dev)[None, :] < nref[:, None]
        logits = torch.where(valid[numbers_index], -4.0 * (theta[:, None] - cn_ref[numbers_index]) ** 2,
                             torch.full((len(theta), 7), -torch.inf, dtype=dtype, device=dev))
        weights = torch.softmax(logits, dim=1)  # L_ip / sum_p L_ip
        return (weights[:, :, None] * torch.as_tensor(v, dtype=dtype, device=dev)[numbers_index]).sum(1)

    def _energy(self, pos, strain, cell, numbers_index, graph, decomposition, mesh, elements):
        """Dispersion energy in hartree, differentiable in the positions (Angstrom) and the strain."""
        tables, lam, _, _ = decomposition
        dtype, dev = pos.dtype, pos.device
        theta = self.coordination_numbers(pos, strain, numbers_index, graph, tables)
        coefficient = self.coefficients(theta, numbers_index, decomposition)  # [N, R]
        lam_t = torch.as_tensor(lam, dtype=dtype, device=dev)
        p = self.parameters
        q = torch.as_tensor(tables["r4r2"], dtype=dtype, device=dev)
        kappa = 3.0 * q[:, None] * q[None, :]
        radius = p["a1"] * torch.sqrt(kappa) + p["a2"]  # R_XY (bohr)
        s = len(q)
        if not (radius > 0).all():  # the transform holds for positive radii only
            x, y = divmod(int(radius.argmin()), s)
            raise ValueError(f"FourierD3 needs positive damping radii, but a1 * sqrt(3 Q_X Q_Y) + a2 is "
                             f"{float(radius[x, y]):.6f} bohr for elements {elements[x]} and {elements[y]}")

        def potential(k):  # phi^_XY(k) for all element pairs: [S, S] + k.shape
            rows = []
            for x in range(s):
                rows.append(torch.stack([p["s6"] * fourier_potential(k, radius[x, y], 6)
                                         + p["s8"] * kappa[x, y] * fourier_potential(k, radius[x, y], 8)
                                         for y in range(s)]))
            return torch.stack(rows)

        r_self = radius.diagonal()
        phi0 = p["s6"] / r_self ** 6 + p["s8"] * kappa.diagonal() / r_self ** 8
        e_self = 0.5 * ((coefficient ** 2 * lam_t[None, :]).sum(1) * phi0[numbers_index]).sum()

        cell_b = cell / _BOHR
        deformed = cell_b + cell_b @ strain
        volume = torch.linalg.det(deformed).abs()
        inv_cell = torch.linalg.inv(deformed)
        frac = (pos / _BOHR) @ torch.linalg.inv(cell_b)  # fractional coordinates are fixed under strain
        rank = len(lam)
        e_rec = pos.new_zeros(())
        if self.summation == "mesh":
            dims = torch.tensor(mesh, device=dev)
            u = frac * dims
            base = u.floor().long()
            w = _spline_weights(u - base, self.order)  # [N, 3, order]: M(t + k) goes to grid point base - k
            offsets = torch.arange(self.order, device=dev)
            idx = [(base[:, a, None] - offsets) % mesh[a] for a in range(3)]
            sites = ((idx[0][:, :, None, None] * mesh[1] + idx[1][:, None, :, None]) * mesh[2]
                     + idx[2][:, None, None, :]).flatten(1)  # [N, order^3]
            wt = (w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]).flatten(1)
            # Each atom contributes only to its own element at a mesh site.
            sites.mul_(s).add_(numbers_index[:, None])
            grid = coefficient.new_zeros((math.prod(mesh) * s, rank))
            grid.index_add_(0, sites.flatten(), (wt[:, :, None] * coefficient[:, None, :]).flatten(0, 1))
            grid = grid.reshape(*mesh, s, rank).permute(3, 4, 0, 1, 2)  # [S, R, K0, K1, K2]
            # PyTorch's CPU transform of the permuted layout corrupts the heap for some meshes, such as 13 x 13 x 201
            f = torch.fft.fftn(grid.contiguous(), dim=(-3, -2, -1))
            axes = [torch.fft.fftfreq(n, d=1.0 / n, device=dev, dtype=dtype) for n in mesh]
            hvec = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
            knorm = torch.linalg.vector_norm(2 * math.pi * (hvec @ inv_cell.T), dim=-1)
            b = _euler_moduli(mesh, self.order, dtype, dev)
            phi = potential(knorm)  # [S, S, K0, K1, K2]
            for x in range(s):
                for y in range(s):
                    cross = (f[x] * f[y].conj()).real  # [R, K0, K1, K2]
                    e_rec = e_rec - 0.5 / volume * (lam_t[:, None, None, None] * cross * (phi[x, y] * b)).sum()
            self.info["k_vectors"] = int(math.prod(mesh))
        else:
            onehot = torch.nn.functional.one_hot(numbers_index, s).to(dtype)
            charges = (onehot[:, :, None] * coefficient[:, None, :]).reshape(len(pos), s * rank)
            kc = self.k_cut * _BOHR
            norms = torch.linalg.vector_norm(deformed.detach(), dim=1)  # |a_i|: |h_i| <= |k| |a_i| / (2 pi)
            nmax = [int(math.floor(kc * float(norms[a]) / (2 * math.pi))) for a in range(3)]
            h = torch.cartesian_prod(*[torch.arange(-n, n + 1, device=dev, dtype=dtype) for n in nmax])
            h = h.reshape(-1, 3)
            kvec = 2 * math.pi * (h @ inv_cell.T)
            keep = torch.linalg.vector_norm(kvec.detach(), dim=1) <= kc
            h, kvec = h[keep], kvec[keep]
            self.info["k_vectors"] = int(len(h))
            block = max(1, 4_000_000 // max(1, len(pos)))
            for start in range(0, len(h), block):
                hb, kb = h[start:start + block], kvec[start:start + block]
                phase = 2 * math.pi * (frac @ hb.T)  # [N, M]
                sc = (charges.T @ phase.cos()).reshape(s, rank, -1)
                ss = (charges.T @ phase.sin()).reshape(s, rank, -1)
                phi = potential(torch.linalg.vector_norm(kb, dim=1))  # [S, S, M]
                for x in range(s):
                    for y in range(s):
                        cross = sc[x] * sc[y] + ss[x] * ss[y]  # [R, M]
                        e_rec = e_rec - 0.5 / volume * (lam_t[:, None] * cross * phi[x, y]).sum()
        return e_self + e_rec

    # ------------------------------------------------------------------------------------------------------
    def compute(self, atoms_list, forces=True, stress=True):
        """Energies, forces and stress of ``ase.Atoms`` in the units and shapes of :meth:`turbomace.TurboMACE.compute`.

        Returns a dict with ``energy`` (eV), ``forces`` (eV/Angstrom) and ``stress`` (eV/Angstrom^3), as requested.
        """
        structures, single = _structure_list(atoms_list)
        if self.backend == "native":
            return self._compute_native(structures, single, forces, stress)
        energies, stresses, gradients = [], [], []
        for at in structures:
            self._check(at)
            unique = np.unique(at.numbers)
            decomposition = _decompose(tuple(int(z) for z in unique), self.rank_tol, self.max_rank)
            index = np.searchsorted(unique, at.numbers)
            dev = torch.device(self.device)
            skin = resolve_skin(self.skin, len(at), dev.type == "cuda")
            if skin:
                builder = self._cn_graph
                if builder is None or (builder.cutoff, builder.skin) != (self.cn_cutoff, skin):
                    builder = self._cn_graph = SkinGraphBuilder(self.cn_cutoff, np.int32, skin)
                before = builder.n_builds
                g, cells, _ = builder(at)
                rebuilt = builder.n_builds != before
            else:
                g, cells, _ = build_graph([at], self.cn_cutoff, np.int32)
                rebuilt = True
            mesh = self._mesh_for(len(at), at.cell.array) if self.summation == "mesh" else None
            with torch.inference_mode(False), torch.enable_grad():
                pos = torch.as_tensor(np.asarray(g.positions), dtype=torch.float64, device=dev).clone()
                pos.requires_grad_(forces)
                strain = pos.new_zeros((3, 3), requires_grad=stress)
                graph = (torch.as_tensor(np.asarray(g.sender), device=dev).long(),
                         torch.as_tensor(np.asarray(g.receiver), device=dev).long(),
                         torch.as_tensor(np.asarray(g.shifts), dtype=torch.float64, device=dev))
                cell = torch.as_tensor(np.asarray(cells).reshape(3, 3), dtype=torch.float64, device=dev)
                species = torch.as_tensor(index, device=dev).long()
                energy = self._energy(pos, strain, cell, species, graph, decomposition, mesh, unique) * _HARTREE
                variables = [x for x in (pos, strain) if x.requires_grad]
                derivatives = torch.autograd.grad(energy, variables) if variables else ()
            energies.append(energy.item())
            if forces:
                gradients.append(-derivatives[0].cpu().numpy())
            if stress:
                w = derivatives[-1].cpu().numpy()
                volume = stress_volume(at.cell.array, at.pbc)
                stresses.append(0.5 * (w + w.T) / volume)
            self.info.update(mesh=mesh, order=self.order, rank=len(decomposition[1]),
                             rank_error=decomposition[3], cn_edges=int(len(g.sender)), cn_rebuilt=rebuilt)
        out = {"energy": energies[0] if single else np.asarray(energies)}
        if forces:
            out["forces"] = np.concatenate(gradients) if gradients else np.empty((0, 3))
        if stress:
            out["stress"] = stresses[0] if single else np.asarray(stresses).reshape(-1, 3, 3)
        return out
