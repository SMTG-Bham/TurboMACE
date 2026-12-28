"""Recognise directly repeated ASE cells and their homogeneous deformations."""
from functools import lru_cache

import numpy as np

# These local programs have extensive energy and no global reduction
# feeding back into the site energies. Keep this test independent of torch.
_MP = "embed radial elem_linear linear conv linear symcon linear add elem_linear " \
      "linear conv linear symcon linear add linear linear act linear energy"
_MPA = "embed radial zbl linear conv linear edge_sum node_div elem_linear symcon linear " \
       "elem_linear linear conv linear edge_sum node_div symcon linear add linear linear act linear energy"


def _local_program(model):
    return (model.dispersion is None and not model.takes_system_inputs
            and model._hx_id is None and model._head_id is None
            and " ".join(op.op for op in model.program.ops) in (_MP, _MPA))


@lru_cache(maxsize=128)
def _candidates(n):
    return [(r, n // r**3) for r in range(2, round(n**(1 / 3)) + 1)
            if n % r**3 == 0 and 1 <= n // r**3 <= 32]


@lru_cache(maxsize=4)
def _translations(r):
    shape = (r, r, r) if isinstance(r, int) else r
    return np.indices(shape, dtype=np.float64).reshape(3, -1).T


def _scale(r):
    """Per-row divisor for the ASE cell. Preserve the cubic scalar shortcut."""
    return r if isinstance(r, int) else np.asarray(r)[:, None]


@lru_cache(maxsize=256)
def _divisors(n):
    # Each unit vector is at least 2.5 Å and cell entries are bounded by 128 Å.
    return [(r, n // r) for r in range(88, 1, -1) if n % r == 0]


def _layouts(x, cell, pbc, *, scan=False):
    """Find possible complete ASE repeats. Only full verification can accept one."""
    n = len(x)
    if pbc.all():
        for r, b in _candidates(n):
            if abs(x[b, 2] - x[0, 2] - cell[2, 2] / r) <= 1.e-12:
                yield r, b

    # In ASE order the first copy displaced along axis i begins at
    # N / (r[0] ... r[i]). A nonperiodic axis must stay inside the basis.
    def choices(axis, count):
        if pbc[axis]:
            origin = x[0, axis]
            diagonal = cell[axis, axis]
            for r, b in _divisors(count):
                if abs(x[b, axis] - origin - diagonal / r) > 1.e-12:
                    continue
                if np.max(np.abs((x[b] - x[0]) - cell[axis] / r)) <= 1.e-12:
                    yield r, b
        yield 1, count

    # A static scan shares this verification across all its probes.
    # Single-frame device calls retain the higher reuse threshold.
    min_copies, max_basis = (2, 1024) if scan else (32, 128)
    extended = []
    for i, ni in choices(0, n):
        for j, nj in choices(1, ni):
            for k, b in choices(2, nj):
                if b <= max_basis and i * j * k >= min_copies and not (i == j == k and b <= 32):
                    yield (i, j, k), b
                elif 128 < b <= 1024 and i * j * k >= 8:
                    extended.append(((i, j, k), b))
    yield from extended


def _affine(x0, cell0, x, cell, matrix=None):
    """Certify the full transformed array, including independently rounded input cells."""
    if matrix is None:
        matrix = np.linalg.solve(cell0, cell)
    # Reject a rounded inverse cheaply before multiplying the full array.
    if np.array_equal(x0[:64] @ matrix, x[:64]) and np.array_equal(x0 @ matrix, x):
        return True
    if np.count_nonzero(cell0) != 3 or not cell0.diagonal().all():
        return False
    # When the caller supplies F and computes both x0 @ F and cell0 @ F,
    # dividing the latter by a diagonal cell can round F by one ulp.
    # Screen the three possible factors for each row, independently per
    # output component. Never round or apply a tolerance to a position.
    f = cell / cell0.diagonal()[:, None]
    values = np.stack([f, np.nextafter(f, -np.inf), np.nextafter(f, np.inf)])
    choices = values[_ROWS, np.arange(3)]
    probe = np.linspace(0, len(x) - 1, 48, dtype=int)
    matches = ((cell0 @ choices == cell).all(axis=1)
               & (x0[probe] @ choices == x[probe]).all(axis=1))
    if not matches.any(axis=0).all():
        return False
    chosen = choices[matches.argmax(axis=0), :, np.arange(3)].T.copy()
    # Several candidates can round to the same value on the probe.
    # Resolve ambiguity independently for each output coordinate.
    predicted = x0 @ chosen
    if np.array_equal(predicted, x):
        return True
    wrong = (predicted != x).any(axis=0)
    for col in np.flatnonzero(wrong):
        for index in np.flatnonzero(matches[:, col])[1:]:
            chosen[:, col] = choices[index, :, col]
            if np.array_equal((x0 @ chosen)[:, col], x[:, col]):
                break
        else:
            return False
    return True


_ROWS = np.indices((3, 3, 3)).reshape(3, -1).T


def _verified_unit(x, cell, unit, r, b, model):
    """Recover the original ASE unit, even if dividing the cell loses one ulp."""
    grid = _translations(r)
    translated = x[:b] + (grid @ unit)[:, None, :]
    if np.array_equal(translated.reshape(-1, 3), x):
        return unit
    if model is not None:
        model._crystal_mismatch = int(np.argmax(np.abs(translated.reshape(-1, 3) - x))) // 3
    # Only diagonal cells are separable. Each coordinate is independent,
    # so at most two other values per axis need to be tried. Even a
    # one-ulp edit of a single site must reject the entire candidate.
    if np.count_nonzero(unit) != 3 or not unit.diagonal().all():
        return None
    counts = (r, r, r) if isinstance(r, int) else r
    for axis, count in enumerate(counts):
        if np.array_equal(translated[:, :, axis].ravel(), x[:, axis]):
            continue
        for direction in (np.inf, -np.inf):
            step = np.nextafter(unit[axis, axis], direction)
            if step * count != cell[axis, axis]:
                continue
            predicted = x[:b, axis] + (grid[:, axis] * step)[:, None]
            if np.array_equal(predicted.ravel(), x[:, axis]):
                unit[axis, axis] = step
                break
        else:
            return None
    # The complete reconstruction, including cell entries, is authoritative.
    if (np.array_equal(unit * _scale(r), cell)
            and np.array_equal(x[:b] + (grid @ unit)[:, None, :], x.reshape(-1, b, 3))):
        return unit
    return None


def _current_unit(reference, cell):
    return reference[4] if np.array_equal(cell, reference[3]) else cell / _scale(reference[0])


def _motif(atoms, reference, model=None, tested=None, *, scan=False):
    """Return (repeats per axis, basis size, reference), or None on any mismatch.

    ``tested`` (a list) records whether a full affine or translation test ran, the expensive part of a rejection."""
    x, cell, z = atoms.positions, atoms.cell.array, atoms.numbers
    if z.dtype.kind not in "iu" or x.dtype != np.float64 or cell.dtype != np.float64:
        return None
    for r, b in _layouts(x, cell, atoms.pbc, scan=scan):
        # A broken repeat often fails at the same site in later frames.
        # Store only its index. A probe can reject but never accept a frame.
        site = getattr(model, "_crystal_mismatch", None)
        if site is not None and site < len(x):
            predicted = x[site % b] + _translations(r)[site // b] @ (cell / _scale(r))
            if np.max(np.abs(predicted - x[site])) > 1.e-12:
                continue
        if not np.all(z.reshape(-1, b) == z[:b]):
            continue
        unit = cell / _scale(r)
        if (not np.isfinite(unit).all() or np.max(np.abs(cell)) > 128.
                or np.linalg.svd(unit, compute_uv=False)[-1] < 2.5
                or not np.array_equal(unit * _scale(r), cell)
                or not np.all(np.abs(x[:b]) < 32.)):
            continue
        # Test a certified reference before building the full translation array.
        if reference is not None and reference[:2] == (r, b):
            x0, cell0 = reference[2:4]
            if not np.array_equal(cell0, cell):
                if tested is not None:
                    tested.append(True)
                if _affine(x0, cell0, x, cell):
                    return r, b, reference
        # Generate the translations in ASE repeat order. Test each
        # element exactly, including the last basis site of the last cell.
        if tested is not None:
            tested.append(True)
        unit = _verified_unit(x, cell, unit, r, b, model)
        if unit is not None:
            return r, b, (r, b, x.copy(), cell.copy(), unit)
    return None


def _basis_graph(model, numbers, x, cell, pbc):
    """Return an image-index topology covering all interactions of the new basis."""
    from ase import Atoms

    from .neighbors import build_graph

    cached = getattr(model, "_crystal_basis", None)
    if cached is not None:
        z, x0, cell0, radius, topology, flags = cached
        if np.array_equal(numbers, z) and np.array_equal(pbc, flags):
            # A previous omitted vector of length at least radius maps to
            # r @ F plus two internal displacements. Frobenius bounds the
            # maximum contraction along any axis. Always compare to build time.
            f = np.linalg.solve(cell0, cell)
            contraction = np.linalg.norm(f - np.eye(3))
            shift = np.linalg.norm(x - x0 @ f, axis=1).max()
            if radius * (1. - contraction) - 2 * shift > model.r_max + 1.e-9:
                return topology

    unit = Atoms(numbers=numbers, positions=x, cell=cell, pbc=pbc)
    radius = model.r_max + .35
    graph, *_ = build_graph([unit], radius, model.species_of, images=True)
    images = graph.shifts.astype(np.float64)
    graph.shifts = images @ cell
    # Keep the topology only. Geometry is always replaced before evaluation.
    device = model.device_graph(graph, repeated=False)
    topology = device, images, graph.receiver, graph.sender
    model._crystal_basis = (numbers.copy(), x.copy(), cell.copy(), radius, topology, pbc.copy())
    return topology


def _supported(model, atoms):
    try:
        from ase import Atoms
    except ImportError:  # compute also supports duck-typed structures
        return False

    return (isinstance(atoms, Atoms) and model.engine._repeated_allowed
            and model.r_max == 6. and _local_program(model))


def _expand(out, r, forces, virial, node_energy):
    copies = r**3 if isinstance(r, int) else r[0] * r[1] * r[2]
    out["energy"] *= copies
    if virial:
        out["dE_dstrain"] *= copies
    if forces:
        out["forces"] = np.tile(out["forces"], (copies, 1))
    if node_energy:
        out["node_energy"] = np.tile(out["node_energy"], copies)


def _evaluate_basis(model, device, r, positions, shifts, forces, virial, node_energy):
    device.positions = positions
    device.shifts = shifts
    out = model.compute_graph(device, forces=forces, virial=virial, node_energy=node_energy)
    _expand(out, r, forces, virial, node_energy)
    return out


def prepare_basis_strain(model, atoms, cutoff):
    """Build a single verified periodic basis for a bounded deformation scan."""
    if not _supported(model, atoms):
        return None
    matched = _motif(atoms, None)
    if matched is None:
        return None

    from ase import Atoms

    from .neighbors import build_graph

    r, b, reference = matched
    basis = Atoms(numbers=atoms.numbers[:b], positions=atoms.positions[:b], cell=reference[4], pbc=atoms.pbc)
    g, *_ = build_graph([basis], cutoff, model.species_of)
    if not 16 * b <= len(g.sender) <= 160 * b:
        return None
    x, shifts = g.positions, g.shifts
    vec = x[g.receiver] - x[g.sender] + shifts
    if np.min(np.einsum("ij,ij->i", vec, vec)) < 1.:
        return None
    device = model.device_graph(g, repeated=False)

    def transform(matrix, forces, virial, node_energy):
        return _evaluate_basis(model, device, r, x @ matrix, shifts @ matrix, forces, virial, node_energy)

    return transform


class _PreparedCell:
    """Verified reference and one padded periodic graph, never cached predictions."""

    def __init__(self, atoms, reference, basis, lengths, cutoff):
        self.reference = reference
        self.basis = basis
        self.numbers = atoms.numbers.copy()
        # A bound on the length change can certify both geometry guards.
        self.gap = min(lengths.min() - 1., np.abs(lengths - cutoff).min())
        r, _, _, _, unit = reference
        self.min_axis = np.linalg.svd(unit, compute_uv=False)[-1]
        self.offsets = (_translations(r) @ unit)[:, None, :]

    def match(self, atoms, cutoff, mismatch=None):
        r, b, x0, cell0 = self.reference[:4]
        x, cell, z = atoms.positions, atoms.cell.array, atoms.numbers
        if (x.shape != x0.shape or x.dtype != np.float64 or cell.dtype != np.float64
                or z.dtype.kind not in "iu" or not np.array_equal(atoms.pbc, self.basis[-1])
                or (isinstance(r, int) and abs(x[b, 2] - x[0, 2] - cell[2, 2] / r) > 1.e-12)
                or not np.array_equal(z, self.numbers)):
            return None
        _, base, _, radius, topology, _ = self.basis
        if np.array_equal(cell, cell0):
            if mismatch is not None and mismatch < len(x):
                expected = x[mismatch % b] + self.offsets[mismatch // b, 0]
                if not np.array_equal(x[mismatch], expected):
                    return None
            if np.array_equal(x, x0):
                return topology, True
            # Internal relaxations can move every copy of a site together.
            if (not np.all(np.abs(x[:b]) < 32.)
                    or not np.array_equal(x.reshape(-1, b, 3), x[:b] + self.offsets)):
                return None
            motion = 2 * np.linalg.norm(x[:b] - base, axis=1).max()
        else:
            unit = cell / _scale(r)
            if (not np.all(np.abs(x[:b]) < 32.) or not np.max(np.abs(cell)) <= 128.
                    or not np.array_equal(unit * _scale(r), cell)):
                return None
            f = np.linalg.solve(cell0, cell)
            contraction = np.linalg.norm(f - np.eye(3))
            if self.min_axis * (1. - contraction) < 2.5 or not _affine(x0, cell0, x, cell, f):
                return None
            # Always measure from the build geometry. Use the actual input
            # basis, including any rounding in the recovered linear map.
            shift = np.linalg.norm(x[:b] - base @ f, axis=1).max()
            motion = radius * contraction + 2 * shift
        if radius - motion <= cutoff + 1.e-9:
            return None
        return topology, motion + 1.e-9 < self.gap


def _rejected_before(model, atoms, reference):
    """These exact inputs already failed a full test against the same reference, so they would fail again."""
    seen = getattr(model, "_crystal_rejected", None)
    if seen is None or seen[0] is not reference:
        return False
    _, x, cell, z, pbc = seen
    p = atoms.positions
    return (p.shape == x.shape and p.dtype == x.dtype and p[0, 0] == x[0, 0]
            and np.array_equal(atoms.cell.array, cell) and np.array_equal(atoms.pbc, pbc)
            and np.array_equal(atoms.numbers, z) and np.array_equal(p, x))


def try_crystal(model, atoms, forces, stress, node_energy):
    """Use the verified basis with current image shifts and site positions."""
    if not _supported(model, atoms):
        return None
    reference = getattr(model, "_crystal_reference", None)
    plan = getattr(model, "_crystal_plan", None)
    prepared = None
    if plan is not None and plan.reference is reference and plan.basis is model._crystal_basis:
        prepared = plan.match(atoms, model.r_max, getattr(model, "_crystal_mismatch", None))
    if prepared is None:
        # A static structure within the mismatch probe's tolerance of a repeat
        # (a file round trip, a rescaled cell) passes the cheap checks and
        # fails only the full test. Remember such a rejection so repeated
        # calls on the same inputs skip it. Any edit or new reference clears it.
        if _rejected_before(model, atoms, reference):
            return None
        tested = []
        matched = _motif(atoms, reference, model, tested)
        if matched is None:
            if tested:
                model._crystal_rejected = (reference, atoms.positions.copy(), atoms.cell.array.copy(),
                                           atoms.numbers.copy(), atoms.pbc.copy())
            return None
        r, b, reference = matched
        unit = _current_unit(reference, atoms.cell.array)
        topology = _basis_graph(model, atoms.numbers[:b], atoms.positions[:b], unit, atoms.pbc)
        certified = False
    else:
        r, b = reference[:2]
        unit = _current_unit(reference, atoms.cell.array)
        topology, certified = prepared

    g, images, receiver, sender = topology
    if not 16 * b <= len(g.sender) <= 160 * b:
        return None
    x = atoms.positions[:b].copy()
    shifts = images @ unit
    if not certified:
        vec = x[receiver] - x[sender] + shifts
        d2 = np.einsum("ij,ij->i", vec, vec)
        if d2.min() < 1. or np.min(np.abs(d2 - model.r_max**2)) < 1.e-9:
            return None
    if prepared is None:
        # The safety margin and original topology must share the same
        # reference. Never promote a frame using another frame's padding.
        _, base, build_cell, _, _, _ = model._crystal_basis
        plan = None
        if (np.array_equal(base, x) and np.array_equal(build_cell, unit)
                and np.array_equal(unit, reference[4]) and np.array_equal(x, reference[2][:b])):
            plan = _PreparedCell(atoms, reference, model._crystal_basis, np.sqrt(d2), model.r_max)
    out = _evaluate_basis(model, g, r, x, shifts, forces, stress, node_energy)
    model._crystal_reference = reference
    model._crystal_plan = plan
    return model._finish(out, [atoms.cell.array], [atoms.pbc], forces, stress, node_energy, True)


def try_subset(model, atoms, forces, stress, node_energy):
    """Try the resident classifier once on a stable, validated automatic list."""
    nl = getattr(model, "_auto_nl", None)
    if nl is None or model._auto_hits > 2:
        return None
    ref = nl._ref
    if ref is None or "dev" not in ref or ref.get("subset_seen", 0) != model._auto_hits:
        return None
    # The private outer list holds immutable copies of every input plus the
    # engine's species, system and image arrays. A single edit disables this
    # attempt for this list's lifetime. Static trajectories with a few
    # defects can still have thousands of identical local neighbourhoods.
    ref["subset_seen"] = -1
    plan = ref.pop("subset_plan", None)
    if not _supported(model, atoms) or not atoms.pbc.all():
        return None
    x, z, cell = atoms.positions, atoms.numbers, atoms.cell.array
    if (len(x) != ref["n"] or x.dtype != np.float64 or z.dtype.kind not in "iu"
            or x[0, 0] != ref["pos"][0, 0] or not np.array_equal(cell, ref["cell"])
            or not np.array_equal(z, ref["numbers"]) or not np.array_equal(atoms.pbc, ref["pbc"])
            or not np.array_equal(x, ref["pos"])):
        return None
    if model._auto_hits < 2:
        ref["subset_seen"] = model._auto_hits + 1
        return None

    import torch

    from ._batching import _is_device_oom
    from ._repeated import _classify, _lattice

    dev = torch.device("cuda", model._cuda_index())
    sender, receiver, images = ref["dev"]
    if sender.device != dev:
        return None
    with torch.cuda.device(dev), torch.no_grad():
        try:
            if plan is None:
                # Only classify rectangular point lattices with exactly
                # reconstructible coordinates and Cartesian shifts.
                n, e = len(x), len(sender)
                if (not 16 * n <= e <= 128 * n or np.count_nonzero(cell) != 3
                        or not cell.diagonal().all()
                        or torch.cuda.mem_get_info(dev)[0] < 192 * e + 512 * n + (256 << 20)):
                    return None
                pos = torch.as_tensor(x, device=dev)
                shifts = images * torch.as_tensor(cell.diagonal().copy(), device=dev)
                grid = _lattice(pos, sender, receiver, shifts)
                if grid is None:
                    return None
                ticks, offsets, pitch = grid
                plan = _classify(ticks, torch.as_tensor(ref["species"], device=dev),
                                 torch.as_tensor(ref["system"], device=dev),
                                 sender, receiver, offsets, len(model.atomic_numbers), model.precision, pitch)
                if plan is None or len(plan.inputs[0]) * 4 > n or len(plan.inputs[3]) * 4 > e:
                    return None
            out = plan.compute(model, forces, stress, node_energy)
        except RuntimeError as exc:
            if not _is_device_oom("cuda", exc):
                raise
            ref.pop("subset_plan", None)
            return None
    ref["subset_plan"] = plan
    ref["subset_seen"] = 2
    return model._finish(out, [cell], [atoms.pbc], forces, stress, node_energy, True)
