"""Fit the inexpensive potential that stands in for a model between its evaluations in multiple-time-step MD.

``MD(model, fast_model=fast, full_every=K)`` evaluates ``model`` every ``K``-th step only and integrates ``fast`` in
between (the impulse method: Tuckerman, Berne and Martyna, J. Chem. Phys. 97, 1990 (1992)). The step ``K dt`` between
two evaluations of ``model`` is limited by how fast ``F_model - F_fast`` changes, so ``fast`` has to follow the stiff
part of the forces. :func:`fit_fast_model` fits, to forces ``model`` gave along a short ordinary run,

``E_i = sum_j g(r_ij) + sum_l sum_ab M_l[a, b] sum_m A_i,a,lm A_i,b,lm``,  ``A_i,a,lm = sum_j f_a(r_ij) Y_lm(r_ij)``,

where ``a`` runs over the neighbours' element and ``radial`` functions of the distance, ``l <= 2``, and ``g`` and
``M_l`` depend on the elements. The forces are linear in ``g`` and ``M``, so the fit is one linear solve with one
minimum. The energy is that of a one-layer MACE model with products of two (Batatia et al., NeurIPS 2022; the
many-body form goes back to Drautz, Phys. Rev. B 99, 014104 (2019)). It is written as an ordinary
:class:`~turbomace.program.Program`, so every backend evaluates it with the kernels of its other models.
"""

from __future__ import annotations

import math

import numpy as np
import torch

_F64 = torch.float64
_CUTOFF_P = 5
_LMAX = 2
_MAX_UNKNOWNS = 20000  # normal equations of 3.2 GB
_CONTACT_WEIGHT = 0.01
_ZBL = {"c": [0.1818, 0.5099, 0.2802, 0.02817], "a_exp": 0.3, "a_prefactor": 0.4543, "p": 6}


def sample_frames(model, atoms, *, temperature=300.0, timestep=1.0, pairs=20, spacing=150, gap=None, ensemble=None,
                  seed=0):
    """Run ordinary MD and return the frames :func:`fit_fast_model` needs.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        The model to imitate.
    atoms : ase.Atoms
        An equilibrated structure. A few hundred atoms are enough, also when the production cell is larger.
    temperature : float, optional
        Target temperature in K (default 300). Take the highest one the production run will visit.
    timestep : float, optional
        Time step in fs (default 1), one the ordinary run is stable with.
    pairs : int, optional
        Number of pairs of frames (default 20).
    spacing : int, optional
        Steps from one pair to the next (default 150).
    gap : int, optional
        Steps between the two frames of a pair. Default: about 4 fs.
    ensemble : turbomace.md.Ensemble, optional
        Default: ``NVT(Langevin(friction=0.01))``. The cell must be fixed.
    seed : int, optional
        Seed of the velocities and the thermostat.

    Returns
    -------
    list of ase.Atoms
        ``2 * pairs`` frames, the two of a pair next to each other.
    """
    from .driver import DEFAULT_ENSEMBLE, MD

    ensemble = DEFAULT_ENSEMBLE if ensemble is None else ensemble
    if ensemble.varies_cell:
        raise ValueError("sample_frames needs a fixed cell: equilibrate the cell first, then sample with NVT")
    gap = max(1, round(4.0 / timestep)) if gap is None else int(gap)
    pairs, spacing = int(pairs), int(spacing)
    if pairs < 4 or gap < 1 or spacing <= gap:
        raise ValueError("sample_frames needs pairs >= 4 and spacing > gap >= 1")
    every = math.gcd(spacing, gap)
    run = MD(model, ensemble=ensemble, timestep=timestep, seed=seed,
             trajectory_interval=every, log_interval=spacing)
    res = run.run(atoms, steps=pairs * spacing, temperature=temperature)
    if res.failed:
        raise RuntimeError("the ordinary run failed: use a shorter timestep or an equilibrated structure")
    frames = []
    for k in range(1, pairs + 1):
        for step in (k * spacing - gap, k * spacing):
            frame = atoms.copy()
            frame.set_constraint()
            frame.positions = res.trajectory[step // every - 1]
            frames.append(frame)
    return frames


def fit_fast_model(model, frames, *, cutoff=6.0, radial=None, difference_weight=1.0, ridge=1e-7, contacts=8, seed=0):
    """Fit the inexpensive potential of ``MD(model, fast_model=..., full_every=...)`` to forces of ``model``.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        The model to imitate; a path is loaded on the CPU in fp64.
    frames : sequence of ase.Atoms
        Pairs of frames a few fs apart, the two of a pair next to each other (:func:`sample_frames`), from the
        phases and temperatures of the production run. ``model`` evaluates them here. The fast model knows the
        elements they contain. Masses are taken from the frames, so give repartitioned masses here as well.
    cutoff : float, optional
        Cutoff of the fast model in Angstrom (default 6).
    radial : int, optional
        Radial functions per element, at most 11. Default: 10 for one or two elements, 8 for three and 6 beyond.
    difference_weight : float, optional
        Weight of the change of the forces within a pair, relative to the forces themselves (default 1).
    ridge : float, optional
        Regularisation relative to each column's squared norm (default 1e-7).
    contacts : int, optional
        Extra frames with pairs of atoms pushed up to 0.5 Angstrom closer than in ``frames`` (default 8). They keep
        the fast model repulsive just outside its training range. 0 uses none.
    seed : int, optional
        Seed of the extra frames.

    Returns
    -------
    TurboMACE
        The fast model on the device and in the precision of ``model``. ``fast.program.save(path)`` stores it. Its
        ``program.meta["fast_fit"]`` holds the relative errors of the mass-weighted forces (``force_error``) and of
        their changes within a pair (``change_error``), measured on the last quarter of the pairs with a fit to the
        others.
    """
    from ..model import load, resolve_potential

    model = resolve_potential(model, "fit_fast_model", needs=("compute",))
    frames = list(frames)
    if len(frames) < 8 or len(frames) % 2:
        raise ValueError("fit_fast_model needs at least four pairs of frames")
    if any(not np.array_equal(a.numbers, b.numbers) for a, b in zip(frames[::2], frames[1::2])):
        raise ValueError("the two frames of a pair must hold the same atoms in the same order")
    elements = sorted({int(z) for a in frames for z in a.numbers})
    if radial is None:
        radial = {1: 10, 2: 10, 3: 8}.get(len(elements), 6)
    device = str(model.device)
    basis = _Basis(elements, int(radial), float(cutoff), device if device.startswith("cuda") else "cpu")
    if basis.unknowns > _MAX_UNKNOWNS:
        raise ValueError(f"{basis.unknowns} unknowns for {len(elements)} elements: use fewer radial functions")
    options = dict(device=device, precision=getattr(model, "precision", "fp64"))
    if device == "cpu":
        options["num_threads"] = getattr(model, "num_threads", None)

    def forces(potential, structures):
        """Mass-weighted forces, one flat array per structure (one call each: large cells need not fit together)."""
        out = [np.asarray(potential.compute(a, stress=False)["forces"], dtype=np.float64) for a in structures]
        out = [basis.tensor(f * a.get_masses()[:, None] ** -0.5).reshape(-1) for a, f in zip(structures, out)]
        if not all(bool(torch.isfinite(f).all()) for f in out):
            raise ValueError("non-finite forces for a frame of the fit")
        return out

    def changes(f):
        return [b - a for a, b in zip(f[::2], f[1::2])]

    def size(f):
        return sum(float(x @ x) for x in f)

    full = forces(model, frames)
    norm, change_norm = size(full), size(changes(full))
    if not (norm > 0 and change_norm > 0):
        raise ValueError("the forces of the frames vanish or do not change within the pairs")
    repulsion = load(basis.program(), **options)  # the fixed short-range part alone
    rest = [f - g for f, g in zip(full, forces(repulsion, frames))]
    n_pairs = len(frames) // 2
    n_fit = n_pairs - max(1, n_pairs // 4)
    gram = basis.zeros(basis.unknowns, basis.unknowns)
    rhs = basis.zeros(basis.unknowns)

    def add(rows, target, weight):
        gram.addmm_(rows.T, rows, alpha=weight)
        rhs.add_(rows.T @ target, alpha=weight)

    def add_pairs(which):
        for k in which:
            a, b = (basis.rows(x) for x in frames[2 * k:2 * k + 2])
            ya, yb = rest[2 * k:2 * k + 2]
            add(a, ya, 1 / norm)
            add(b, yb, 1 / norm)
            add(b - a, yb - ya, difference_weight ** 2 / change_norm)

    if contacts:
        extra = _contact_frames(basis, frames, int(contacts), np.random.default_rng(seed))
        close = forces(model, extra)
        limit = 9 * norm / sum(len(f) // 3 for f in full)  # atoms with larger forces count less
        damp = [(1 / (1 + f.reshape(-1, 3).square().sum(1) / limit)).repeat_interleave(3) for f in close]
        weight = _CONTACT_WEIGHT / size([d * f for d, f in zip(damp, close)])
        for a, f, g, d in zip(extra, close, forces(repulsion, extra), damp):
            add(basis.rows(a) * d[:, None], (f - g) * d, weight)
    add_pairs(range(n_fit))
    trial, held = load(basis.program(_solve(gram, rhs, ridge)), **options), slice(2 * n_fit, None)
    error = [f - g for f, g in zip(full[held], forces(trial, frames[held]))]
    report = {"force_error": math.sqrt(size(error) / size(full[held])),
              "change_error": math.sqrt(size(changes(error)) / size(changes(full[held]))),
              "pairs": n_pairs, "unknowns": basis.unknowns}
    add_pairs(range(n_fit, n_pairs))
    return load(basis.program(_solve(gram, rhs, ridge), report), **options)


def _solve(gram, rhs, ridge):
    """The regularised least-squares solution; columns that never contributed (absent pairs) get zero."""
    scale = gram.diagonal().clamp_min(0).sqrt()
    dead = scale <= 1e-12 * scale.max()
    inv = torch.where(dead, torch.zeros_like(scale), 1 / torch.where(dead, torch.ones_like(scale), scale))
    a = gram * inv[:, None] * inv[None]
    a.diagonal().add_(ridge + dead.to(a.dtype))
    factor, info = torch.linalg.cholesky_ex(a)
    if int(info):
        raise RuntimeError("the fit is ill-conditioned: raise ridge or give more frames")
    return torch.cholesky_solve((rhs * inv)[:, None], factor)[:, 0] * inv


def _harmonics(n):
    """Real harmonics of unit vectors ``n (E, 3)`` with ``sum_m Y_lm^2 = 2l + 1`` and their derivatives with respect
    to ``n``, ``(E, 2l+1)`` and ``(E, 3, 2l+1)`` for ``l = 0, 1, 2``."""
    x, y, z = n.T
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    a, b, c = math.sqrt(3), math.sqrt(15), math.sqrt(5) / 2
    yield one[:, None], torch.zeros(len(x), 3, 1, dtype=n.dtype, device=n.device)
    yield a * n, a * torch.eye(3, dtype=n.dtype, device=n.device).expand(len(x), 3, 3)
    values = torch.stack([b * x * y, b * y * z, b * z * x, b / 2 * (x * x - y * y), c * (2 * z * z - x * x - y * y)], 1)
    yield values, torch.stack([torch.stack([b * y, zero, b * z, b * x, -2 * c * x], 1),
                               torch.stack([b * x, b * z, zero, -b * y, -2 * c * y], 1),
                               torch.stack([zero, b * y, b * x, zero, 4 * c * z], 1)], 1)


class _Basis:
    """The functions of the fit: ``pair`` coefficients ``g[z_i, z_j, k]``, then for every ``l`` and element ``z_i`` the
    upper triangle of the symmetric ``M[a, b]`` with ``a = (z_j, k)``.

    Radial functions are polynomials in ``1 / (1 + (r / r0)^2)``, ``r0`` the sum of the covalent radii, times
    MACE's polynomial cutoff. The engine offers this variable as an Agnesi transform (``p = q = 2``) and the
    Chebyshev polynomials ``T_1 ... T_radial`` of it; ``mix`` makes them orthonormal on its range.
    """

    def __init__(self, elements, radial, cutoff, device):
        from ase.data import covalent_radii

        if not 1 <= radial <= 11 or not cutoff > 0:  # beyond 11 the orthonormal mix is too ill-conditioned to tabulate
            raise ValueError("radial must be 1 to 11 and cutoff positive")
        self.elements, self.radial, self.cutoff, self.device = elements, radial, cutoff, device
        self.radii = covalent_radii[elements]
        self.width = len(elements) * radial
        self.upper = torch.triu_indices(self.width, self.width, device=device)
        self.n_pair = len(elements) ** 2 * radial
        self.unknowns = self.n_pair + (_LMAX + 1) * len(elements) * self.upper.shape[1]
        grid = np.linspace(1 / (1 + (cutoff / (2 * self.radii.min())) ** 2), 1, 400)
        values = np.polynomial.chebyshev.chebvander(grid, radial)[:, 1:]
        self.mix = np.linalg.inv(np.linalg.qr(values)[1] / math.sqrt(len(grid)))

    def tensor(self, array):
        return torch.as_tensor(np.asarray(array), dtype=_F64, device=self.device)

    def zeros(self, *shape):
        return torch.zeros(shape, dtype=_F64, device=self.device)

    def edges(self, atoms):
        """Sender, receiver and the vector from sender to receiver of every pair within the cutoff."""
        from ..neighbors import batched_neighbor_list, image_shifts

        pos = self.tensor(atoms.positions)
        cell = self.tensor(atoms.cell.array)[None]
        pbc = torch.as_tensor(np.asarray(atoms.pbc, dtype=bool), device=self.device)[None]
        system = torch.zeros(len(pos), dtype=torch.int64, device=self.device)
        snd, rcv, esys, shift = batched_neighbor_list(pos, cell, pbc, self.cutoff, system, 1)
        snd, rcv = snd.long(), rcv.long()
        return snd, rcv, pos[rcv] - pos[snd] + image_shifts(shift, cell, esys)

    def species(self, atoms):
        return torch.as_tensor(np.searchsorted(self.elements, atoms.numbers), dtype=torch.int64, device=self.device)

    def functions(self, r, r0):
        """Radial functions and their derivatives, ``(E, radial)`` each."""
        u, p = r / self.cutoff, _CUTOFF_P
        a, b, c = (p + 1) * (p + 2) / 2, p * (p + 2), p * (p + 1) / 2
        cut = 1 - a * u ** p + b * u ** (p + 1) - c * u ** (p + 2)
        dcut = (-a * p * u ** (p - 1) + b * (p + 1) * u ** p - c * (p + 2) * u ** (p + 1)) / self.cutoff
        x = 1 / (1 + (r / r0) ** 2)
        dx = -2 * r / r0 ** 2 * x * x
        t, u_ = [torch.ones_like(x), x], [torch.ones_like(x), 2 * x]  # Chebyshev T_n and U_n; T_n' = n U_(n-1)
        for _ in range(self.radial - 1):
            t.append(2 * x * t[-1] - t[-2])
            u_.append(2 * x * u_[-1] - u_[-2])
        mix = self.tensor(self.mix)
        f = torch.stack(t[1:], 1) @ mix
        df = torch.stack([n * v for n, v in enumerate(u_[:self.radial], 1)], 1) @ mix * dx[:, None]
        return f * cut[:, None], df * cut[:, None] + f * dcut[:, None]

    def rows(self, atoms):
        """Mass-weighted forces of every basis function, ``(3 N, unknowns)``."""
        n_el, P, W, N = len(self.elements), self.radial, self.width, len(atoms)
        snd, rcv, vec = self.edges(atoms)
        z = self.species(atoms)
        zs, zr = z[snd], z[rcv]
        r = vec.norm(dim=1)
        unit = vec / r[:, None]
        radii = self.tensor(self.radii)
        f, df = self.functions(r, radii[zs] + radii[zr])
        out = self.zeros(N, 3, self.unknowns)
        pair = unit[:, :, None] * df[:, None]  # (E, 3, P)
        for a in range(n_el):
            for b in range(n_el):
                sel = torch.nonzero((zr == a) & (zs == b))[:, 0]
                block = self.zeros(N, 3, P)
                block.index_add_(0, snd[sel], pair[sel])
                block.index_add_(0, rcv[sel], -pair[sel])
                out[:, :, (a * n_el + b) * P:(a * n_el + b + 1) * P] = block
        slot = rcv * n_el + zs  # atom and element of the neighbour
        column = self.n_pair
        for value, slope in _harmonics(unit):
            M = value.shape[1]
            slope = (slope - unit[:, :, None] * (unit[:, :, None] * slope).sum(1, keepdim=True)) / r[:, None, None]
            grad = pair[:, :, :, None] * value[:, None, None] + f[:, None, :, None] * slope[:, :, None]  # (E, 3, P, M)
            A = self.zeros(N * n_el, P, M).index_add_(0, slot, f[:, :, None] * value[:, None]).reshape(N, W, M)
            dA = self.zeros(N * n_el, 3, P, M).index_add_(0, slot, grad)
            dA = dA.reshape(N, n_el, 3, P, M).transpose(1, 2).reshape(N, 3, W, M)
            for a in range(n_el):
                block = self.zeros(N, 3, W, W)
                own = torch.nonzero(z == a)[:, 0]
                block[own] = -torch.matmul(dA[own], A[own].transpose(1, 2)[:, None])
                for b in range(n_el):
                    part = self.zeros(N, 3, P, W)
                    sel = torch.nonzero((zr == a) & (zs == b))[:, 0]
                    for e in sel.split(max(1, 20_000_000 // (3 * P * W))):
                        part.index_add_(0, snd[e], torch.matmul(grad[e], A[rcv[e]].transpose(1, 2)[:, None]))
                    block[:, :, b * P:(b + 1) * P] += part
                block = block + block.transpose(2, 3)
                n = self.upper.shape[1]
                out[:, :, column:column + n] = block[:, :, self.upper[0], self.upper[1]]
                column += n
        out *= self.tensor(atoms.get_masses())[:, None, None] ** -0.5
        return out.reshape(3 * N, self.unknowns)

    def program(self, coefficients=None, report=None):
        """The fast model as a :class:`~turbomace.program.Program`; without coefficients its fixed repulsion alone.

        The neighbours' element is the one-hot node embedding, so channel ``(z_j, k)`` of the convolution sums
        ``f_k Y_lm`` over the neighbours of that element. ``elem_linear`` turns the channels into the eigenvectors of
        the receiver's ``M_l`` and ``symcon`` sums their squares with the eigenvalues as weights.
        """
        from ..program import Program

        n_el, P, W = len(self.elements), self.radial, self.width
        vectors = np.broadcast_to(np.eye(W), (_LMAX + 1, n_el, W, W))
        weights = np.zeros((n_el, _LMAX + 2, W))  # the linear (pair) path, then the squares of every l
        if coefficients is not None:
            x = coefficients.detach().cpu().numpy()
            i, j = self.upper.cpu().numpy()
            M = np.zeros((_LMAX + 1, n_el, W, W))
            M[:, :, i, j] = x[self.n_pair:].reshape(_LMAX + 1, n_el, -1) / 2
            values, vectors = np.linalg.eigh(M + M.transpose(0, 1, 3, 2))
            weights[:, 1:] = values.transpose(1, 0, 2)
            weights[:, 0] = np.einsum("za,zac->zc", x[:self.n_pair].reshape(n_el, W), vectors[0])
        meta = dict(model_class="FastModel", atomic_numbers=list(self.elements), r_max=self.cutoff, sh_lmax=_LMAX,
                    head="Default", heads=["Default"], num_interactions=1, embedding=None)
        if report is not None:
            meta["fast_fit"] = report
        prog = Program(meta, [], {})
        irreps = [[W, l, (-1) ** l] for l in range(_LMAX + 1)]
        scalar = [[W, 0, 1]]
        prog.add_op("embed", [], "h", {"irreps_out": scalar},
                    {"table": prog.add_tensor("embed", np.repeat(np.eye(n_el), P, axis=1))})
        prog.add_op("radial", ["r"], "R", {
            "basis": {"type": "chebyshev", "n": P}, "cutoff": {"p": _CUTOFF_P, "r_max": self.cutoff},
            "transform": {"type": "agnesi", "q": 2.0, "p": 2.0, "a": 2.0, "radii": (2 * self.radii).tolist()},
            "apply_cutoff": True, "n_out": W,
            "groups": [{"post": "none", "col": 0, "ncol": W, "acts": [None], "bias": [False], "ln_eps": [None],
                        "pair_inputs": False}],
        }, {"g0_w0": prog.add_tensor("radial_w", np.tile(self.mix, (1, n_el)))})
        prog.add_op("zbl", ["r"], "e_zbl", dict(_ZBL, radii=self.radii.tolist(), Z=list(self.elements)))
        params, instructions = {}, []
        for l in range(_LMAX + 1):
            m = np.arange(2 * l + 1)
            instructions.append({"in_block": 0, "sh_l": l, "sh_off": l * l, "out_block": l, "w_off": 0})
            params[f"cg_idx{l}"] = prog.add_tensor("cg_idx", np.stack([m, 0 * m, m], 1), np.int32)
            params[f"cg_val{l}"] = prog.add_tensor("cg_val", np.ones(len(m)))
        prog.add_op("conv", ["h", "Y", "R"], "A", {"irreps_in": scalar, "irreps_out": irreps, "sh_lmax": _LMAX,
                                                  "instructions": instructions}, params)
        prog.add_op("elem_linear", ["A"], "B", {"irreps_in": irreps, "irreps_out": irreps,
                                               "paths": [[l, l] for l in range(_LMAX + 1)]},
                    {f"w{l}": prog.add_tensor("elem_linear_w", vectors[l]) for l in range(_LMAX + 1)})
        n = (_LMAX + 1) ** 2
        l_of = np.repeat(np.arange(_LMAX + 1), 2 * np.arange(_LMAX + 1) + 1)
        mono = np.array([[c, -1] for c in range(n)] + [[c, c] for c in range(n)])
        paths = np.array([[0, 0, 0]] + [[0, n + c, 1 + l_of[c]] for c in range(n)])
        prog.add_op("symcon", ["B"], "S", {"irreps_in": irreps, "irreps_out": scalar, "n_comp": n, "agnostic": False,
                                          "blocks": [{"L": 0, "correlation": 2, "n_mono": len(mono)}]},
                    {"mono0": prog.add_tensor("sc_mono", mono, np.int32),
                     "uidx0": prog.add_tensor("sc_uidx", paths, np.int32),
                     "uval0": prog.add_tensor("sc_uval", np.ones(len(paths))),
                     "w0": prog.add_tensor("sc_w", weights)})
        prog.add_op("linear", ["S"], "e", {"irreps_in": scalar, "irreps_out": [[1, 0, 1]], "paths": [[0, 0]]},
                    {"w0": prog.add_tensor("linear_w", np.ones((W, 1)))})
        prog.add_op("energy", ["e_zbl", "e"], "E", {"scale": 1.0, "shift": 0.0, "n_scaled": 2},
                    {"e0": prog.add_tensor("e0", np.zeros(n_el))})
        return prog


def _contact_frames(basis, frames, count, rng):
    """Copies of ``frames`` with up to three close pairs of every pair of elements pushed together, to between the
    smallest distance in ``frames`` and 0.5 Angstrom less."""
    lists = []
    nearest = {}
    for a in frames:
        snd, rcv, vec = basis.edges(a)
        r = vec.norm(dim=1)
        near = torch.nonzero(r < 4.0)[:, 0]
        snd, rcv, vec, r = (t[near].cpu().numpy() for t in (snd, rcv, vec, r))
        kinds = np.sort(np.stack([a.numbers[snd], a.numbers[rcv]], 1), axis=1)
        lists.append((snd, rcv, vec, r, kinds))
        for kind in {tuple(k) for k in kinds.tolist()}:
            low = float(r[(kinds == kind).all(1)].min())
            nearest[kind] = min(low, nearest.get(kind, low))
    out = []
    for _ in range(count):
        k = int(rng.integers(len(frames)))
        snd, rcv, vec, r, kinds = lists[k]
        atoms, used = frames[k].copy(), set()
        for kind, low in sorted(nearest.items()):
            sel = np.nonzero((kinds == kind).all(1))[0]
            sel = sel[np.argsort(r[sel], kind="stable")[:200]]
            pushed = 0
            for e in rng.permutation(sel):
                i, j = int(snd[e]), int(rcv[e])
                if i == j or i in used or j in used:
                    continue
                used |= {i, j}
                target = max(0.3, low - rng.uniform(0, 0.5))
                atoms.positions[j] += vec[e] / r[e] * (target - r[e])
                pushed += 1
                if pushed == 3:
                    break
        out.append(atoms)
    return out
