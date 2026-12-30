"""Fit a program's final linear readouts to energies and forces with one regularised linear solve (#803).

With every other weight fixed, a model's energy is affine in the weights of a linear map whose output only enters the
energy sum (the readouts: for MACE the first layer's scalar readout and the last linear map of the non-linear one).
For a weight change ``d`` and per-element energy offsets ``c``, exactly,

``E = E_base + phi d + n c`` and ``F = F_base + J d``,

with ``phi = dE/dw`` and ``J = dF/dw`` evaluated once at the original weights, and ``n`` the composition. So the
best ``d`` for energies and forces under a ridge penalty is a linear least-squares problem, and one singular value
decomposition gives it for every penalty. The fitted weights are written back into a copy of the program (offsets
into ``e0``), which every backend then evaluates as an ordinary model.

The features come from the reference executor (exact radial MLP), with each structure's own zero-valued copy of the
readout weights: one backward pass gives ``phi`` for a whole batch, and ``J`` takes one more pass per readout weight
or per atom coordinate (seeded in every structure at once), whichever is fewer (#804).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

from ._readout_sweeps import Sweep, calibrate, sweep_stream, voigt as _voigt
from .program import Program
from .reference.executor import ReferenceExecutor

__all__ = ["readout_weights", "ReadoutFeatures", "readout_features", "RidgeFit", "ridge_path", "RidgeAccumulator",
           "apply_fit"]

_LINEAR = {"linear", "elem_linear"}


def readout_weights(program: Program) -> list:
    """Names of the program tensors in which the energy is affine: the weights of each ``linear`` or
    ``elem_linear`` op whose output is read by the ``energy`` op alone, and which no other op reads.

    The check is on the data flow: a map whose output feeds an activation, a product, another layer or a second
    op (a shared path) is not a readout, and neither is a tensor that another op also reads.
    """
    if not isinstance(program, Program):
        program = program.program
    readers: dict = {}
    for k, op in enumerate(program.ops):
        for name in op.inputs:
            readers.setdefault(name, []).append(op.op)
    uses: dict = {}
    for op in program.ops:
        for t in set(op.params.values()):
            uses[t] = uses.get(t, 0) + 1
    names = []
    for op in program.ops:
        if op.op in _LINEAR and readers.get(op.output) == ["energy"]:
            names += [t for t in op.params.values() if uses[t] == 1]
    return names


@dataclass
class ReadoutFeatures:
    """Base predictions and their exact derivatives with respect to the readout weights.

    Attributes
    ----------
    names : list of str
        The readout tensors, in the column order of ``phi`` and ``jac`` (each tensor flattened in C order).
    shapes : list of tuple
        Their program shapes.
    energy : numpy.ndarray
        ``(S,)`` energies of the original program (eV).
    forces : numpy.ndarray
        ``(M, 3)`` forces of the original program, all structures' atoms concatenated (eV/Angstrom).
    phi : numpy.ndarray
        ``(S, P)`` energy derivatives ``dE/dw``.
    jac : numpy.ndarray
        ``(3M, P)`` force derivatives ``dF/dw`` (rows atom-major, ``3 a + i``), or ``None`` without forces.
    numbers : list of numpy.ndarray
        Atomic numbers of each structure.
    stress : numpy.ndarray or None
        ``(S, 6)`` stresses of the original program (Voigt order xx, yy, zz, yz, xz, xy; eV/Angstrom^3, ASE's
        sign), with ``stress=True``.
    sjac : numpy.ndarray or None
        ``(6 S, P)`` stress derivatives ``d sigma / dw`` (rows structure-major), with ``stress=True``.
    orientation : dict
        Number of batches evaluated in each sweep direction.
    sweep_timings : list
        Pilot costs per distinct batch layout with ``orientation="timed"``, including the first block,
        median later block, recording cost, estimated total and selected direction. ``reused`` says whether
        that pilot supplied rows for the first batch with this layout. All times in seconds.
    record_seconds : float
        Warm-up and graph recording for the selected derivative sweeps, excluding the pilots.
    """

    names: list
    shapes: list
    energy: np.ndarray
    forces: Optional[np.ndarray]
    phi: np.ndarray
    jac: Optional[np.ndarray]
    numbers: list
    seconds: float = 0.0
    stress: Optional[np.ndarray] = None
    sjac: Optional[np.ndarray] = None
    orientation: dict = field(default_factory=dict)
    sweep_timings: list = field(default_factory=list)
    record_seconds: float = 0.

    def composition(self, elements: Sequence[int]) -> np.ndarray:
        """``(S, len(elements))`` atom counts of each structure."""
        return np.array([[int(np.sum(z == e)) for e in elements] for z in self.numbers], dtype=np.float64)


def readout_features(program, structures, *, forces: bool = True, stress: bool = False,
                     names: Optional[Sequence[str]] = None, batch_size: int = 32, dtype=torch.float64, device=None,
                     head: Optional[str] = None, orientation: str = "auto", seed_block: int = 1,
                     capture: bool = False) -> ReadoutFeatures:
    """Evaluate ``E_base``, ``F_base``, ``phi = dE/dw`` and ``J = dF/dw`` for the readout weights.

    Each structure gets its own zero-valued copy of the readout weights, so one backward pass gives ``phi`` of every
    structure in a batch. ``J`` then takes one more pass per readout weight (``orientation="weights"``: P passes),
    or one per atom coordinate, seeded in every structure of the batch at once (``"coordinates"``: three times the
    largest structure's atoms, plus six for the stress). ``"auto"`` (default) takes the one with fewer passes.

    Parameters
    ----------
    program : Program or TurboMACE
        The model (a model with a dispersion correction is refused: the correction is not part of the program).
    structures : sequence of ase.Atoms
        The structures (periodic or not).
    forces : bool, optional
        Whether to compute ``F_base`` and ``J`` (default ``True``).
    stress : bool, optional
        Whether to compute the stresses and their derivatives too (needs ``forces`` and fully periodic structures).
        Default ``False``.
    names : sequence of str, optional
        The readout tensors (default :func:`readout_weights`); each must be one of them.
    batch_size : int, optional
        Structures per evaluation (default 32).
    dtype, device : optional
        Precision and device of the evaluation (default float64 on the CPU).
    head : str, optional
        The head of a multi-head program.
    orientation : {"auto", "weights", "coordinates", "timed"}
        How ``J`` is swept. The results agree to rounding. With ``"timed"``, probe both directions
        once per layout in this call. Select the lower estimate including setup and any recording.
        Probing costs extra work and is most useful with repeated layouts.
    seed_block : int
        Number of derivative seeds to evaluate together with batched vector-Jacobian products. The default
        of one minimises intermediate storage. Larger blocks can use more memory and depend on operator support.
    capture : bool
        On CUDA, record and replay the derivative for one fixed-width seed block. Record afresh for each
        new batch so that the forward graph and its saved tensors always belong to the current structures.
    """

    if not isinstance(program, Program):
        if getattr(program, "dispersion", None) is not None:
            raise ValueError("the fit covers the program only, not the model's dispersion correction")
        program = program.program
    eligible = readout_weights(program)
    names = list(eligible if names is None else names)
    if not names:
        raise ValueError("the program has no readout in which the energy is affine")
    bad = [n for n in names if n not in eligible]
    if bad:
        raise ValueError(f"{bad} are not readout weights of this program (the energy is not affine in them)")
    if orientation not in ("auto", "weights", "coordinates", "timed"):
        raise ValueError('orientation must be "auto", "weights", "coordinates" or "timed"')
    for key, value in (("batch_size", batch_size), ("seed_block", seed_block)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if len(set(names)) != len(names):
        raise ValueError("readout names must be distinct")
    structures = list(structures)
    if not structures:
        raise ValueError("no structures")
    if stress and not forces:
        raise ValueError("stress=True needs forces=True")
    if stress and not all(np.all(a.pbc) for a in structures):
        raise ValueError("stress=True needs fully periodic structures")
    device = torch.device(device) if device is not None else torch.device("cpu")
    if not isinstance(capture, (bool, np.bool_)):
        raise TypeError("capture must be boolean")
    if capture and (not forces or device.type != "cuda"):
        raise ValueError("capture needs CUDA and forces=True")
    with sweep_stream(device, capture):
        return _features(program, structures, forces, stress, names, batch_size, dtype, device, head,
                         orientation, int(seed_block), capture)


def _features(program, structures, forces, stress, names, batch_size, dtype, device, head,
              orientation, seed_block, capture):
    import time

    from .neighbors import build_graph

    t0 = time.perf_counter()
    shapes = [tuple(np.asarray(program.tensors[n]).shape) for n in names]
    sizes = [int(np.prod(s)) for s in shapes]
    P = sum(sizes)
    numbers = [np.asarray(a.numbers) for a in structures]
    E, F, PHI, JAC, SIG, SJAC = [], [], [], [], [], []
    consts = None
    used = {"weights": 0, "coordinates": 0}
    plans, record_seconds = {}, 0.
    for start in range(0, len(structures), batch_size):
        chunk = structures[start:start + batch_size]
        S = len(chunk)
        g, _, _ = build_graph(chunk, float(program.meta["r_max"]), _species_of(program))
        if np.any(np.asarray(g.system)[np.asarray(g.sender)] != np.asarray(g.system)[np.asarray(g.receiver)]):
            raise ValueError("an edge joins two structures: the features of each structure must be its own")
        t = lambda a, dt=dtype: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        system, sender = t(g.system, torch.long), t(g.sender, torch.long)
        pos = t(g.positions).requires_grad_(forces)
        shifts = t(g.shifts)
        x = pos
        volume = None
        if stress:  # a homogeneous strain per system, at zero: dE/d(strain) is the virial
            strain = torch.zeros(S, 3, 3, dtype=dtype, device=device, requires_grad=True)
            x = pos + torch.einsum("ni,nij->nj", pos, strain[system])
            shifts = shifts + torch.einsum("ei,eij->ej", shifts, strain[system[sender]])
            volume = t([abs(np.linalg.det(a.cell.array)) for a in chunk])
        # per-structure zero copies of the readout weights: dE/dC[s] is structure s's phi
        copies = {n: torch.zeros((S,) + shape, dtype=dtype, device=device, requires_grad=True)
                  for n, shape in zip(names, shapes)}
        ex = _ReadoutExecutor(program, copies, system, dtype=dtype, device=device, consts=consts,
                              inputs=_inputs(program, np.asarray(g.system), S, head))
        consts = ex.consts
        edge_index = torch.stack([sender, t(g.receiver, torch.long)])
        ex.scripted_harmonics = seed_block == 1  # the fused backward cannot take a block of seeds
        energy = ex.energy(x, t(g.species, torch.long), edge_index, shifts, system, S)
        E.append(energy.detach().double().cpu().numpy())
        grads = torch.autograd.grad(energy.sum(), [copies[n] for n in names], create_graph=forces)
        phi = torch.cat([gr.reshape(S, -1) for gr in grads], 1)  # [S, P]
        PHI.append(phi.detach().double().cpu().numpy())
        if not forces:
            continue
        wrt = [pos, strain] if stress else [pos]
        first = torch.autograd.grad(energy.sum(), wrt, retain_graph=True)
        F.append(-first[0].detach().double().cpu().numpy())
        if stress:
            SIG.append(_voigt(first[1] / volume[:, None, None]).double().cpu().numpy())
        counts = np.bincount(np.asarray(g.system), minlength=S)
        sweeps = 3 * int(counts.max()) + (6 if stress else 0)
        preferred = "coordinates" if sweeps < P else "weights"
        way = preferred if orientation == "auto" else orientation
        sweep = None
        if orientation == "timed":
            key = (tuple(counts.tolist()), len(g.sender))
            if key not in plans and phi.requires_grad:
                timing, sweep = calibrate(phi, wrt, counts, volume, seed_block, capture, preferred)
                plans[key] = dict(counts=list(key[0]), edges=key[1], **timing)
            way = plans[key]["direction"] if phi.requires_grad else "weights"
        used[way] += 1
        if phi.requires_grad:
            if sweep is None:
                sweep = Sweep(phi, wrt, counts, volume, way, seed_block)
                if capture:
                    sweep.record()
                    record_seconds += sweep.record_seconds
            force_jac, stress_jac = sweep.run()
        else:  # a constant feature (for example, a bias-only fit)
            force_jac = phi.new_zeros((3 * len(pos), P))
            stress_jac = phi.new_zeros((6 * S, P))
        JAC.append(force_jac.double().cpu().numpy())
        if stress:
            SJAC.append(stress_jac.double().cpu().numpy())
        if phi.requires_grad:
            del sweep  # all result rows now own their storage, independently of the recording
        del phi, grads, energy, first, force_jac, stress_jac
    out = ReadoutFeatures(names, shapes, np.concatenate(E), np.concatenate(F) if forces else None,
                          np.concatenate(PHI), np.concatenate(JAC) if forces else None, numbers,
                          time.perf_counter() - t0, np.concatenate(SIG) if stress else None,
                          np.concatenate(SJAC) if stress else None)
    out.orientation, out.sweep_timings, out.record_seconds = used, list(plans.values()), record_seconds
    return out


def _inputs(program, system, n_systems, head):
    from .embedding import head_rows, joint_embedding, program_heads

    inputs = {"joint_embedding": joint_embedding(program, system, n_systems, {})}
    if program_heads(program):
        inputs["head"] = head_rows(program, n_systems, head)[system]
    return inputs


class _ReadoutExecutor(ReferenceExecutor):
    """The reference executor with each readout weight ``W`` replaced, for the nodes of structure ``s``, by
    ``W + C[s]``: ``C`` is zero, so the energy is unchanged and ``dE/dC[s]`` is structure ``s``'s ``phi``."""

    def __init__(self, program, copies, system, **kw):
        super().__init__(program, **kw)
        self._copies, self._system = copies, system

    def _linear(self, op, xs, per_elem=None):
        outs = super()._linear(op, xs, per_elem)
        for k, (bi, bo) in enumerate(op.attrs["paths"]):
            C = self._copies.get(op.params[f"w{k}"])
            if C is not None:
                Cn = C[self._system] if per_elem is None else C[self._system, per_elem]
                outs[bo] = outs[bo] + torch.einsum("nmu,nuv->nmv", xs[bi], Cn)
        for bo in op.attrs.get("bias_blocks", []):
            C = self._copies.get(op.params[f"b{bo}"])
            if C is not None:
                outs[bo] = outs[bo] + C[self._system].reshape(len(self._system), 1, -1)
        return outs


def _species_of(program):
    index = {int(z): i for i, z in enumerate(program.meta["atomic_numbers"])}

    def species_of(zs):
        missing = sorted({int(z) for z in zs} - set(index))
        if missing:
            raise ValueError(f"the structures have elements {missing} the model lacks")
        return np.array([index[int(z)] for z in zs], dtype=np.int32)
    return species_of


@dataclass
class RidgeFit:
    """One solution of the ridge path.

    Attributes
    ----------
    lam : float
        The penalty ``lambda`` on ``|d|^2``.
    d : numpy.ndarray
        ``(P,)`` change of the readout weights (columns of :class:`ReadoutFeatures`).
    elements : list of int
        Atomic numbers the offsets refer to.
    offsets : numpy.ndarray
        Energy offset of each element (eV), the minimum-norm solution: only their combinations along the data's
        compositions are determined.
    null_directions : numpy.ndarray
        ``(k, len(elements))`` offset directions the data do not determine (``k = 0`` when the compositions span
        every element); adding any multiple changes no prediction on the data.
    condition : float
        Ratio of the design's largest to smallest nonzero singular value.
    loo_energy, loo_forces, loo_stress : numpy.ndarray or None
        Held-out residuals (reference minus prediction) in input order, with shapes ``(S,)`` in eV,
        ``(M, 3)`` in eV/Angstrom and ``(S, 6)`` in eV/Angstrom^3. Available for the targets fitted
        with ``leave_one_out=True`` or ``groups`` in :func:`ridge_path`.
    """

    lam: float
    d: np.ndarray
    elements: list
    offsets: np.ndarray
    null_directions: np.ndarray
    condition: float
    info: dict = field(default_factory=dict)
    loo_energy: Optional[np.ndarray] = None
    loo_forces: Optional[np.ndarray] = None
    loo_stress: Optional[np.ndarray] = None

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.d))

    def predict(self, features: ReadoutFeatures):
        """Energies ``(S,)`` and forces ``(M, 3)`` of the fitted model on structures whose features are given."""
        comp = features.composition(self.elements)
        energy = features.energy + features.phi @ self.d + comp @ self.offsets
        forces = None if features.jac is None else features.forces + (features.jac @ self.d).reshape(-1, 3)
        return energy, forces

    def predict_stress(self, features: ReadoutFeatures) -> np.ndarray:
        """Stresses ``(S, 6)`` (Voigt, eV/Angstrom^3) of the fitted model, from features with ``stress=True``."""
        if features.sjac is None:
            raise ValueError("the features were computed without stress=True")
        return features.stress + (features.sjac @ self.d).reshape(-1, 6)


def ridge_path(features: ReadoutFeatures, energies, forces=None, lambdas=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), *,
               stresses=None, energy_weight: float = 1.0, force_weight: float = 1.0, stress_weight: float = 1.0,
               rcond: float = 1e-10, leave_one_out: bool = False, groups: Optional[Sequence] = None) -> list:
    """Fit the readout change ``d`` and element offsets ``c`` for each penalty, from one SVD.

    Minimises ``w_E^2 |E_base + phi d + n c - E|^2 / S + w_F^2 |F_base + J d - F|^2 / (3M)
    + w_S^2 |sigma_base + J_sigma d - sigma|^2 / (6S) + lambda |d|^2`` (the stress term with ``stresses``). The
    offsets are not penalised: they are eliminated by projecting the energy rows off the span of the compositions
    ``n`` (``S x elements``, rank-revealing), then recovered as the minimum-norm least-squares solution.

    Parameters
    ----------
    features : ReadoutFeatures
        From :func:`readout_features` on the training structures.
    energies : array_like
        ``(S,)`` reference energies (eV).
    forces : array_like, optional
        ``(M, 3)`` reference forces (eV/Angstrom), all atoms concatenated; needs features with forces.
    lambdas : sequence of float
        Penalties.
    stresses : array_like, optional
        ``(S, 6)`` Voigt or ``(S, 3, 3)`` reference stresses (eV/Angstrom^3, ASE's sign); needs features with
        ``stress=True``.
    energy_weight, force_weight, stress_weight : float
        ``w_E``, ``w_F`` and ``w_S``.
    rcond : float
        Relative cut-off for the compositions' rank.
    leave_one_out : bool
        Also compute the residuals when leaving out each structure, using the full fit's row
        weights and a block solve per structure and penalty. The fitted weights still use all
        structures. Requires positive weights for the targets included and a training composition
        span that survives each omission.
    groups : sequence, optional
        One label per structure. Enables the residuals and omits all structures with the same label
        together, for example neighbouring frames of a trajectory.

    Returns
    -------
    list of RidgeFit
        One per penalty, in order.
    """
    elements = sorted({int(z) for zs in features.numbers for z in zs})
    t_e, t_f, t_s = _targets(features, energies, forces, stresses)
    blocks = []
    if t_f is not None:
        blocks.append((force_weight, len(t_f), features.jac, t_f))
    if t_s is not None:
        blocks.append((stress_weight, len(t_s), features.sjac, t_s))
    if not isinstance(leave_one_out, (bool, np.bool_)):
        raise ValueError("leave_one_out must be True or False")
    held_out = None
    if leave_one_out or groups is not None:
        held_out = _holdouts(features.numbers, groups, t_f is not None, t_s is not None)
    return _solve(features.composition(elements), features.phi, t_e, len(t_e), energy_weight, blocks, lambdas,
                  elements, rcond, held_out)


def _holdouts(numbers, labels, forces, stress):
    """Row indices in the stacked design, with all energy rows first within each holdout."""
    n = len(numbers)
    if labels is None:
        labels = range(n)
    if isinstance(labels, (str, bytes)) or not hasattr(labels, "__len__") or len(labels) != n:
        raise ValueError("groups must have one label per structure")
    groups = {}
    for i, label in enumerate(labels):
        try:
            if label != label:  # NaN
                raise ValueError
            groups.setdefault(label, []).append(i)
        except (TypeError, ValueError):
            raise ValueError("groups must contain hashable labels without NaNs") from None
    if len(groups) < 2:
        raise ValueError("leave-one-out needs at least two structures or groups")
    ends = 3 * np.cumsum([0] + [len(z) for z in numbers]) if forces else None
    nf = int(ends[-1]) if forces else 0
    folds = []
    for group in groups.values():
        parts = [np.asarray(group)]
        if forces:
            parts.extend(np.arange(n + ends[i], n + ends[i + 1]) for i in group)
        if stress:
            parts.extend(n + nf + 6 * i + np.arange(6) for i in group)
        folds.append((len(group), np.concatenate(parts)))
    return folds, nf


def _leave_out(fit, held_out, q, u, gain, residual, row_scale):
    """Block deletion identity. On the held-out rows the hat matrix is B B^T, including the
    unpenalised composition projector on energy rows. Solve in the smaller of row and feature space.
    """
    folds, nf = held_out
    n, rank = q.shape
    errors = np.empty_like(residual)
    root = np.sqrt(gain)
    for ne, rows in folds:
        b = np.zeros((len(rows), rank + len(root)))
        b[:ne, :rank] = q[rows[:ne]]
        b[:, rank:] = u[rows] * root
        r = residual[rows]
        small = len(rows) <= b.shape[1]
        h = b @ b.T if small else b.T @ b
        matrix = np.eye(len(h)) - h
        try:
            if fit.lam == 0 and np.linalg.eigvalsh(matrix)[0] <= 1e-12:
                raise np.linalg.LinAlgError
            if small:
                errors[rows] = np.linalg.solve(matrix, r)
            else:
                errors[rows] = r + b @ np.linalg.solve(matrix, b.T @ r)
        except np.linalg.LinAlgError:
            raise ValueError("singular leave-one-out system, try a larger penalty") from None
    errors /= row_scale
    fit.loo_energy = errors[:n]
    if nf:
        fit.loo_forces = errors[n:n + nf].reshape(-1, 3)
    if len(errors) > n + nf:
        fit.loo_stress = errors[n + nf:].reshape(-1, 6)


def _targets(features: ReadoutFeatures, energies, forces=None, stresses=None):
    """The residuals of the original program against the references: energy ``(S,)``, force ``(3M,)`` and stress
    ``(6S,)`` rows (``None`` when not given), checked against the features."""
    e = np.asarray(energies, dtype=np.float64).reshape(-1)
    S = len(e)
    if S != len(features.energy):
        raise ValueError(f"{S} energies for {len(features.energy)} structures")
    t_f = t_s = None
    if forces is not None:
        if features.jac is None:
            raise ValueError("force targets need features computed with forces=True")
        f = np.asarray(forces, dtype=np.float64).reshape(-1)
        if f.shape != (features.jac.shape[0],):
            raise ValueError(f"forces must have {features.jac.shape[0] // 3} rows of 3")
        t_f = f - features.forces.reshape(-1)
    if stresses is not None:
        if features.sjac is None:
            raise ValueError("stress targets need features computed with stress=True")
        sig = np.asarray(stresses, dtype=np.float64)
        if sig.shape == (S, 3, 3):
            sig = np.stack([sig[:, 0, 0], sig[:, 1, 1], sig[:, 2, 2], sig[:, 1, 2], sig[:, 0, 2], sig[:, 0, 1]], 1)
        if sig.shape != (S, 6):
            raise ValueError(f"stresses must be ({S}, 6) or ({S}, 3, 3)")
        t_s = (sig - features.stress).reshape(-1)
    return e - features.energy, t_f, t_s


def _composition_factors(comp, rcond):
    """Use one rank cutoff for projection, minimum-norm recovery and the null space."""
    if not np.isfinite(rcond) or rcond < 0:
        raise ValueError("the relative rank cutoff rcond must be nonnegative and finite")
    # Keep a full right basis for the null space without forming a square matrix of structures.
    u, sv, vt = np.linalg.svd(comp, full_matrices=comp.shape[0] < comp.shape[1])
    rank = int(np.sum(sv > rcond * sv[0]))
    return u[:, :rank], vt[:rank].T / sv[:rank], vt[rank:], sv


def _solve(comp, phi, t_e, n_energy, energy_weight, groups, lambdas, elements, rcond, held_out=None):
    """The ridge path from the energy rows ``[comp | phi | t_e]`` (``n_energy`` structures) and the other row groups
    ``(weight, rows, J, t)``. Any matrices with the same Gram matrix as the data give the same fits: the data's rows
    themselves (:func:`ridge_path`) or a QR factor of them (:class:`RidgeAccumulator`)."""
    q, recover, null, _ = _composition_factors(comp, rcond)
    rank = q.shape[1]
    project = lambda x: x - q @ (q.T @ x)  # noqa: E731
    blocks = [energy_weight * project(phi) / np.sqrt(n_energy)]
    targets = [energy_weight * project(t_e) / np.sqrt(n_energy)]
    for weight, rows, jac, t in groups:
        blocks.append(weight * jac / np.sqrt(rows))
        targets.append(weight * t / np.sqrt(rows))
    A, b = np.vstack(blocks), np.concatenate(targets)
    if held_out is not None:
        weights = [energy_weight] + [g[0] for g in groups]
        if any(not np.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("leave-one-out needs positive finite weights for the included targets")
        row_scale = np.concatenate([np.full(len(t), w / np.sqrt(len(t))) for w, t in zip(weights, targets)])
        for ne, rows in held_out[0]:
            qs = q[rows[:ne]]
            if rank and np.linalg.eigvalsh(qs.T @ qs)[-1] >= 1 - 1e-12:
                raise ValueError("leaving out this group loses an element offset or composition direction "
                                 f"(structure {rows[0]})")
    unseen = ~np.any(A != 0, axis=0)  # weights the data do not reach (another head's): left exactly unchanged
    U, sig, Vt = np.linalg.svd(A, full_matrices=False)
    ub = U.T @ b
    keep = sig > sig[0] * 1e-15
    condition = float(sig[0] / sig[keep][-1]) if keep.any() else float("inf")  # nothing determined: d = 0
    fits = []
    for lam in lambdas:
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("penalties must be nonnegative and finite")
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(keep, sig / (sig ** 2 + lam), 0.0)
        d = Vt.T @ (scale * ub)
        d[unseen] = 0.0
        offsets = recover @ (q.T @ (t_e - phi @ d))
        fits.append(RidgeFit(float(lam), d, list(elements), offsets, null, condition,
                             dict(rank=rank, singular_values=sig)))
        if held_out is not None:
            gain = sig * scale
            _leave_out(fits[-1], held_out, q, U, gain, b - U @ (gain * ub), row_scale)
    return fits


def _fold(m, block):
    """A matrix with the Gram matrix of ``[m; block]`` and at most as many rows as columns (a QR factor)."""
    stacked = block if m is None else np.vstack([m, block])
    if stacked.shape[0] <= stacked.shape[1]:
        return stacked
    return np.linalg.qr(stacked, mode="r")


class RidgeAccumulator:
    """The least-squares problem of :func:`ridge_path`, accumulated block by block in ``O(P^2)`` memory (#804).

    :func:`ridge_path` needs every structure's features at once, and ``J`` alone holds ``3M x P`` numbers. Each
    :meth:`add` here folds a block of structures into small matrices with the same Gram matrix as all the rows so far
    (a QR factor of ``[rows so far; block]``), kept apart for the energy, force and stress rows, so a block's
    features can be dropped once added. :meth:`path` solves the problem of :func:`ridge_path` on every row added:
    the same normal equations, hence the same fits to rounding, and the weights of the three terms are chosen at
    solve time. An accumulator of held-out structures scores fits exactly from its compressed rows
    (:meth:`errors`), again without keeping their features.

    Memory is ``(k + P + 1)^2 + 2 (P + 1)^2`` numbers for ``P`` readout weights and ``k`` elements; a block costs one
    QR of its rows.

    Examples
    --------
    >>> train = RidgeAccumulator()
    >>> for chunk, e, f in blocks:  # doctest: +SKIP
    ...     train.add(readout_features(program, chunk), e, f)
    >>> fits = train.path(lambdas=[1e-8, 1e-6, 1e-4])  # doctest: +SKIP
    >>> scores = [held_out.errors(fit) for fit in fits]  # doctest: +SKIP
    """

    def __init__(self):
        self.elements: list = []
        self.names: Optional[list] = None
        self.shapes: Optional[list] = None
        self.structures = 0  #: structures added
        self.force_rows = 0  #: force components added (three per atom of the blocks given forces)
        self.stress_rows = 0  #: stress components added (six per structure of the blocks given stresses)
        self._e = self._f = self._s = None

    @property
    def n_weights(self) -> int:
        return sum(int(np.prod(s)) for s in self.shapes) if self.shapes is not None else 0

    def add(self, features: ReadoutFeatures, energies, forces=None, stresses=None) -> "RidgeAccumulator":
        """Fold a block of structures: their features (:func:`readout_features`) and references, as for
        :func:`ridge_path`. Blocks may give forces or stresses or not; each term averages over the rows given."""
        if self.names is None:
            self.names, self.shapes = list(features.names), [tuple(s) for s in features.shapes]
        elif list(features.names) != self.names or [tuple(s) for s in features.shapes] != self.shapes:
            raise ValueError("the features are for other readout weights than the blocks before")
        t_e, t_f, t_s = _targets(features, energies, forces, stresses)
        new = sorted({int(z) for zs in features.numbers for z in zs} - set(self.elements))
        if new:
            elements = sorted(self.elements + new)
            if self._e is not None:  # zero columns for the new elements: earlier blocks have none of them
                cols = np.zeros((self._e.shape[0], len(elements) + self._e.shape[1] - len(self.elements)))
                old = [elements.index(z) for z in self.elements]
                cols[:, old] = self._e[:, :len(self.elements)]
                cols[:, len(elements):] = self._e[:, len(self.elements):]
                self._e = cols
            self.elements = elements
        self._e = _fold(self._e, np.hstack([features.composition(self.elements), features.phi, t_e[:, None]]))
        self.structures += len(t_e)
        if t_f is not None:
            self._f = _fold(self._f, np.hstack([features.jac, t_f[:, None]]))
            self.force_rows += len(t_f)
        if t_s is not None:
            self._s = _fold(self._s, np.hstack([features.sjac, t_s[:, None]]))
            self.stress_rows += len(t_s)
        return self

    def fit_offsets(self, *, rcond: float = 1e-10) -> RidgeFit:
        """Calibrate element energies on the accumulated training rows, freezing the readouts.

        Parameters
        ----------
        rcond : float
            Relative rank cutoff for the composition matrix, as in :meth:`path`.

        Returns
        -------
        RidgeFit
            The minimum-norm element offsets (eV) with zero readout change and
            zero penalty. Rank and conditioning describe the composition matrix.
            Force and stress rows do not enter this fit. Use :meth:`errors` on
            a separate accumulator to score it against the original and refitted models.
        """
        if self._e is None:
            raise ValueError("no structures added")
        q, recover, null, sv = _composition_factors(self._e[:, :len(self.elements)], rcond)
        offsets = recover @ (q.T @ self._e[:, -1])
        rank = q.shape[1]
        condition = float(sv[0] / sv[rank - 1]) if rank else float("inf")
        return RidgeFit(0., np.zeros(self.n_weights), list(self.elements), offsets, null, condition,
                        dict(rank=rank, singular_values=sv))

    def path(self, lambdas=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), *, energy_weight: float = 1.0, force_weight: float = 1.0,
             stress_weight: float = 1.0, forces: bool = True, stress: bool = True, rcond: float = 1e-10) -> list:
        """The fits of :func:`ridge_path` on every structure added: one :class:`RidgeFit` per penalty.

        ``forces`` and ``stress`` (default ``True``) include the force and stress rows when any were added."""
        if self._e is None:
            raise ValueError("no structures added")
        k, P = len(self.elements), self.n_weights
        groups = []
        if forces and self._f is not None:
            groups.append((force_weight, self.force_rows, self._f[:, :P], self._f[:, P]))
        if stress and self._s is not None:
            groups.append((stress_weight, self.stress_rows, self._s[:, :P], self._s[:, P]))
        return _solve(self._e[:, :k], self._e[:, k:k + P], self._e[:, k + P], self.structures, energy_weight, groups,
                      lambdas, self.elements, rcond)

    def errors(self, fit: Optional[RidgeFit] = None) -> dict:
        """Root-mean-square errors of a fit on the structures added: ``"energy"`` (eV per structure), ``"forces"``
        (eV/Angstrom per component) and ``"stress"`` (eV/Angstrom^3 per Voigt component), the last two when added.
        With no argument report the original model. The compressed rows have the data's Gram matrix,
        so ``|A x|`` is the data's residual norm."""
        return {key: float(values[0]) for key, values in self.path_errors([fit]).items()}

    def path_errors(self, fits: Sequence[Optional[RidgeFit]]) -> dict:
        """Score all candidates at once against the same compressed rows.

        Return one array per available target in the units of :meth:`errors`, in input order.
        A ``None`` entry denotes the original model. All fits must use the same readout columns
        as the accumulator. The validation set can contain a subset of the training elements.
        """
        if self._e is None:
            raise ValueError("no structures added")
        k, P = len(self.elements), self.n_weights
        params = np.zeros((len(fits), k + P + 1))
        params[:, -1] = -1.
        for row, fit in zip(params, fits):
            if fit is None:
                continue
            if fit.d.shape != (P,):
                raise ValueError("the fit was made on other readout weights")
            for i, z in enumerate(self.elements):
                if z not in fit.elements:
                    raise ValueError(f"the fit has no offset for element {z}")
                row[i] = fit.offsets[fit.elements.index(z)]
            row[k:-1] = fit.d

        def rms(m, x, rows):
            return np.linalg.norm(m @ x.T, axis=0) / np.sqrt(rows)

        out = dict(energy=rms(self._e, params, self.structures))
        if self._f is not None:
            out["forces"] = rms(self._f, params[:, k:], self.force_rows)
        if self._s is not None:
            out["stress"] = rms(self._s, params[:, k:], self.stress_rows)
        return out


def apply_fit(program, fit: RidgeFit, features: ReadoutFeatures | RidgeAccumulator, *,
              head: Optional[str] = None) -> Program:
    """A copy of the program with the fitted readout weights and the offsets added to ``e0`` (the per-element
    reference energies; for a multi-head program, ``head``'s row). Pass either features or the accumulator
    they were added to. Every backend evaluates the result as a model."""
    from copy import deepcopy

    from .embedding import program_heads

    if not isinstance(program, Program):
        program = program.program
    if features.shapes is None or fit.d.shape != (sum(int(np.prod(s)) for s in features.shapes),):
        raise ValueError("the fit was made on other features")
    out = Program(deepcopy(program.meta), deepcopy(program.ops), dict(program.tensors))
    out._counter = program._counter
    start = 0
    for name, shape in zip(features.names, features.shapes):
        size = int(np.prod(shape))
        base = np.asarray(program.tensors[name])
        out.tensors[name] = (base.astype(np.float64) + fit.d[start:start + size].reshape(shape)).astype(base.dtype)
        start += size
    energy = next(op for op in program.ops if op.op == "energy")
    key = energy.params["e0"]
    e0 = np.array(program.tensors[key], dtype=np.float64)
    numbers = [int(z) for z in program.meta["atomic_numbers"]]
    heads = program_heads(program)
    rows = e0.reshape(len(heads) if heads else 1, len(numbers))
    h = heads.index(head) if heads and head is not None else 0
    if heads and head is None and len(heads) > 1:
        raise ValueError("pass the head the fit was made for")
    for z, c in zip(fit.elements, fit.offsets):
        rows[h, numbers.index(z)] += c
    out.tensors[key] = rows.reshape(e0.shape).astype(np.asarray(program.tensors[key]).dtype)
    return out
