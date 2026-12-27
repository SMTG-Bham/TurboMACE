"""Per-run ASE orchestration shared by vibrations and periodic phonons."""

from copy import deepcopy
from itertools import chain
import inspect
import math

import numpy as np

from ._batching import _structure_list, _validate_batch_limits
from ._displacement_coloring import Group, grouped_jobs, plan
from ._displacement_evaluation import DisplacementJob, evaluate_displacements
from .embedding import features_from_atoms
from ._displacement_store import (
    ASEForceCache, atoms_identity, checkpoint_store, geometry_key, model_identity,
)
from ._displacement_symmetry import (
    SymmetricForces, crystal_operations, displacement_name, displacement_symmetry, molecule_operations, repeated_cell,
)


def _check_symprec(symprec):
    if (isinstance(symprec, (bool, np.bool_)) or not isinstance(symprec, (int, float, np.integer, np.floating))
            or not np.isfinite(symprec) or symprec <= 0):
        raise ValueError("symprec must be positive and finite")


def validate_settings(delta, max_atoms, max_batch, method, coloring=False, coloring_hops=None):
    if not isinstance(coloring, (bool, np.bool_)):
        raise ValueError("coloring must be a boolean")
    if coloring_hops is not None:
        if isinstance(coloring_hops, (bool, np.bool_)) or coloring_hops not in (2, 3):
            raise ValueError("coloring_hops must be 2 or 3, or None for the exact support")
        if not coloring:
            raise ValueError("coloring_hops needs coloring=True")
    if isinstance(delta, (bool, np.bool_)) or not isinstance(delta, (int, float, np.integer, np.floating)):
        raise ValueError("delta must be positive and finite")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive and finite")
    for name, value in (("max_atoms", max_atoms), ("max_batch", max_batch)):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive integer or None")
    try:
        _validate_batch_limits(max_atoms=max_atoms, max_batch=max_batch)
    except TypeError as exc:
        raise ValueError("max_atoms and max_batch must be positive integers or None") from exc
    if method not in ("standard", "Frederiksen"):
        raise ValueError("method must be 'standard' or 'Frederiksen'")


def _inputs(structures, kind, indices):
    """Copies of the inputs, the atoms each one vibrates, whether each is a single structure, and per input the free
    directions of its atoms when a selected atom is only partly constrained (else None: ASE's Vibrations)."""
    from ase import Atoms

    from ._constrained_vibrations import free_bases, partial

    items, single = _structure_list(structures)
    copied, selections, plans = [], [], []
    for source in items:
        if not isinstance(source, Atoms):
            raise TypeError("structures must contain ASE Atoms objects")
        if not len(source):
            raise ValueError("a calculation requires at least one atom")
        atoms = source.copy()
        atoms.info = deepcopy(source.info)
        masses = atoms.get_masses()
        if not (np.isfinite(atoms.positions).all() and np.isfinite(atoms.cell).all()
                and np.isfinite(masses).all() and (masses > 0).all()):
            raise ValueError("positions and cell must be finite and atomic masses positive and finite")
        periodic = np.asarray(atoms.pbc, dtype=bool)
        if periodic.any() and np.linalg.matrix_rank(np.asarray(atoms.cell)[periodic]) < periodic.sum():
            raise ValueError("periodic directions require independent nonzero cell vectors")
        if kind == "phonons":
            if not periodic.all():
                raise ValueError("Phonons requires a fully periodic cell")
            if atoms.constraints:  # a supercell's displacements break the cells' translational equivalence
                raise ValueError("Phonons does not support constrained structures: phonons are the periodic "
                                 "crystal's modes, with every atom free")
            selected = bases = None
        else:
            # FixAtoms, FixCartesian, FixedPlane, FixedLine: each atom's free directions; none = fixed
            bases = free_bases(atoms)
            fixed = {i for i, b in enumerate(bases) if b.shape[1] == 0}
            if indices is None:
                selected = np.asarray([i for i in range(len(atoms)) if i not in fixed], dtype=int)
            else:
                selected = np.asarray(indices)
                if selected.ndim != 1 or selected.dtype.kind not in "iu":
                    raise ValueError("indices must be a one-dimensional sequence of atom integers")
                if (selected < 0).any() or (selected >= len(atoms)).any():
                    raise ValueError("indices contains an atom outside the structure")
                if len(set(selected.tolist())) != len(selected):
                    raise ValueError("indices must not contain duplicates")
                if fixed.intersection(selected.tolist()):
                    raise ValueError("indices overlaps atoms fixed by constraints")
                selected = selected.astype(int, copy=True)
            if not len(selected):
                raise ValueError("Vibrations requires at least one active atom in indices")
            if not partial(bases, selected):
                bases = None  # whole atoms only: ASE's Vibrations, as before
        # Validate metadata before starting expensive force evaluation.
        geometry_key(atoms)
        copied.append(atoms)
        selections.append(selected)
        plans.append(bases)
    return copied, selections, single, plans


def _phonon_kwargs(config):
    from ase.phonons import Phonons as ASEPhonons

    supported = "use_mean_minimum_images" in inspect.signature(ASEPhonons.__init__).parameters
    if config.use_mean_minimum_images and not supported:
        raise NotImplementedError("use_mean_minimum_images=True requires an ASE version supporting "
                                  "that Phonons option")
    return dict(use_mean_minimum_images=config.use_mean_minimum_images) if supported else {}


def _supercell_info(info, repeats):
    """The ``info`` of an N-cell supercell: the total charge is extensive (N q) and the spin multiplicity
    that of every cell's unpaired spins aligned (N (M - 1) + 1), so a neutral closed-shell cell (q = 0, M = 1) is
    unchanged. Read by the joint embedding and by D4 (``total_charge`` or ``charge``, ``total_spin`` or ``spin``)."""
    from .embedding import ALIASES

    out = deepcopy(info)
    n = int(np.prod(repeats))
    if n == 1:
        return out
    for key in ("total_charge",) + tuple(ALIASES["total_charge"]):
        if out.get(key) is not None:
            out[key] = n * float(out[key])
    for key in ("total_spin",) + tuple(ALIASES["total_spin"]):
        if out.get(key) is not None:
            out[key] = n * (float(out[key]) - 1.0) + 1.0
    return out


def _phonon_geometries(atoms, repeats, delta, displacements=None, nfree=2):
    """Displace the first reference cell. Four-point vibrations also need the outer pair of forces."""
    supercell = atoms.repeat(repeats)
    supercell.info = _supercell_info(atoms.info, repeats)
    yield "eq", supercell
    if displacements is None:
        displacements = ((atom, axis, sign) for atom in range(len(atoms)) for axis in range(3) for sign in (-1, 1))
    for atom, axis, sign in displacements:
        for step in range(1, nfree // 2 + 1):
            displaced = supercell.copy()
            displaced.positions[atom, axis] += step * sign * delta
            yield displacement_name(atom, axis, sign, step), displaced


def _alone(eq, columns, delta):
    """The displaced structures that check grouped ``columns`` (atom, axis), under names that ASE does not read."""
    for atom, axis in columns:
        for sign in (-1, 1):
            displaced = eq.copy()
            displaced.positions[atom, axis] += sign * delta
            yield f"{displacement_name(atom, axis, sign)} alone", displaced


def _column_error(cache, atom, axis, delta):
    """Largest difference (eV/Angstrom^2) in the raw force constants of one column between its grouped evaluation and
    the one alone."""
    minus, plus = (displacement_name(atom, axis, sign) for sign in (-1, 1))
    grouped = cache[minus]["forces"] - cache[plus]["forces"]
    alone = cache[f"{minus} alone"]["forces"] - cache[f"{plus} alone"]["forces"]
    return float(np.abs(grouped - alone).max()) / (2 * delta)


GATHER_JOBS = 256  # displacements per all-reduce when the results are gathered over MPI ranks


def run_displacements(config, structures, *, kind, indices=None, return_stats=False, checkpoint_dir=None,
                      _comm=None):
    """Run the displacements of ``structures`` and assemble the ASE analyses.

    Under several ASE MPI ranks (``ase.parallel.world``, or ``_comm`` with ``rank``, ``size`` and an in-place
    ``sum``) rank ``r`` evaluates displacements ``r, r + size,...`` and every rank gathers all of them,
    so each returns the same results."""
    import ase
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.parallel import DummyMPI, world

    comm = _comm if _comm is not None else (world if world.size > 1 else None)
    if comm is not None and comm.size > 1 and checkpoint_dir is not None:
        raise NotImplementedError("checkpoint_dir with several MPI ranks is not supported: every rank would "
                                  "write the same store")
    if comm is not None and comm.size == 1:
        comm = None
    atoms_list, selections, single, plans = _inputs(structures, kind, indices)
    stats = config._stats_type()
    nfree = config.nfree if kind == "vibrations" else 2
    repeats = config.supercell if kind == "phonons" else (1, 1, 1)
    if not atoms_list:
        return ([], stats) if return_stats else []
    extra = _phonon_kwargs(config) if kind == "phonons" else {}
    from .multi_gpu import MultiGPU
    if isinstance(config.model, MultiGPU):  # batches split over its devices
        model = config.model
        reference_model = model.models[0]
    else:
        model = config._resolve_model()
        reference_model = model
    # embedding features of every input read up front (a missing one fails before any evaluation): per-system ones
    # from atoms.info, per-atom ones from atoms.arrays, which displaced copies and atoms.repeat supercells
    # carry along
    program = getattr(reference_model, "program", None)
    if (getattr(program, "meta", None) or {}).get("embedding"):
        features_from_atoms(program, atoms_list)

    # symmetry decides which records are evaluated, not what they hold: a checkpoint serves runs with and without it
    physical_options = {k: v for k, v in config._options.items()
                        if k not in ("max_atoms", "max_batch", "domains", "symmetry", "symprec")
                        and (k not in ("coloring", "coloring_hops") or v)}
    manifest = dict(kind=kind, ase=ase.__version__, settings=physical_options,
                    structures=[atoms_identity(atoms) for atoms in atoms_list], indices=selections)
    if checkpoint_dir is not None:
        manifest["model"] = model_identity(reference_model)

    with checkpoint_store(checkpoint_dir, manifest) as store:
        analyses, records, symmetries = [], [], []
        checks = [[] for _ in atoms_list]  # with truncated supports: the columns that are evaluated alone as well
        for i, (atoms, selected, bases) in enumerate(zip(atoms_list, selections, plans)):
            symmetries.append(None)
            if (config.symmetry and not atoms.constraints and (atoms.pbc.all() or not atoms.pbc.any())
                    and (selected is None or len(selected) == len(atoms))):
                search = crystal_operations if atoms.pbc.all() else molecule_operations
                operations = search(atoms, model=reference_model, symprec=config.symprec)
                symmetries[i] = displacement_symmetry(operations, *repeated_cell(len(atoms), repeats))
            working = atoms.copy()
            working.info = deepcopy(atoms.info)
            # ASE uses this name for its cache identity; the read-only adapter
            # below supplies force records without creating an ASE cache tree.
            name = str(store.directory / "analysis" / str(i))
            if bases is not None:  # partly constrained atoms: displaced along their free directions only
                from ._constrained_vibrations import ConstrainedPlan

                analysis = ConstrainedPlan(working, selected, bases, config.delta, config.nfree)
            elif kind == "vibrations":
                from ase.vibrations import Vibrations as ASEVibrations

                analysis = ASEVibrations(working, indices=selected, name=name,
                                         delta=config.delta, nfree=config.nfree)
            else:
                from ase.phonons import Phonons as ASEPhonons

                analysis = ASEPhonons(working, supercell=config.supercell,
                                      delta=config.delta, center_refcell=False, name=name,
                                      comm=DummyMPI(), **extra)
            analyses.append(analysis)
            records.append({})

        failed = {}
        seen = set()

        def jobs():
            for parent, (atoms, analysis) in enumerate(zip(atoms_list, analyses)):
                grouped = None
                eligible = config.coloring and comm is None and not atoms.constraints
                if hasattr(analysis, "geometries"):  # ConstrainedPlan
                    geometries = analysis.geometries()
                else:
                    symmetry = symmetries[parent]
                    wanted = None if symmetry is None else symmetry.computed
                    eligible = eligible and nfree == 2
                    if kind == "vibrations" and wanted is None:
                        active = selections[parent]
                        geometries = ((disp.name, image) for disp, image in analysis.iterdisplace(inplace=False))
                        header = []
                    else:
                        # Only the first reference cell contributes active phonon columns.
                        active = range(len(atoms)) if wanted is None else sorted({site for site, _, _ in wanted})
                        if wanted is not None:
                            stats.rebuilt += (6 * len(atoms) - len(wanted)) * (nfree // 2)
                        geometries = _phonon_geometries(atoms, repeats, config.delta, wanted, nfree)
                        header = [("reference", atoms)] if kind == "phonons" else []
                    if eligible:
                        label, eq = next(geometries)
                        header.append((label, eq))
                        hops = config.coloring_hops
                        support = plan(model, eq, active, config.delta, hops)
                        if support is not None:
                            grouped, checks[parent] = grouped_jobs(
                                parent, eq, active, config.delta, support, records[parent], seen, store, stats,
                                wanted, hops)
                            geometries = _alone(eq, checks[parent], config.delta)
                    geometries = chain(header, geometries)
                for label, image in geometries:
                    if parent in failed:
                        break
                    key = geometry_key(image)
                    # Record every ASE label, including cache hits and images
                    # deduplicated across inputs. Only keys/counts are retained.
                    records[parent][label] = (key, len(image))
                    if key in seen:
                        continue
                    seen.add(key)
                    if store.get(image, key) is not None:
                        stats.cached += 1
                        continue
                    yield DisplacementJob(parent, label, image)
                if grouped is not None and parent not in failed:
                    yield from grouped

        def finish(parent, label, natoms, energy, forces, *, force_only=False):
            if not np.isfinite(energy) or not np.isfinite(forces).all():
                failed[parent] = ("nonfinite energy/forces or insufficient device memory for "
                                  f"displacement {label}")
                return
            key = records[parent][label][0]
            store.put_by_key(key, natoms, None if force_only else energy, forces)

        limits = dict(max_atoms=config.max_atoms, max_batch=config.max_batch, stats=stats)
        if comm is None:
            for job, energy, forces in evaluate_displacements(model, jobs(), **limits):
                if not isinstance(job, Group):
                    finish(job.parent, job.key, len(job.atoms), energy, forces)
                    continue
                if not np.isfinite(energy):
                    if len(job.sites) == 1:
                        finish(job.parent, job.key, len(job.atoms), energy, forces, force_only=True)
                        continue
                    # The batch evaluator marks a failed group with NaNs. Retry
                    # its members as ordinary jobs and report only actual failures.
                    stats.failed -= 1
                    for item, value, raw in evaluate_displacements(model, job.individual(), **limits):
                        finish(item.parent, item.key, len(item.atoms), value, raw, force_only=True)
                    continue
                ref = store.get_by_key(*records[job.parent]["eq"])
                if ref is None:
                    failed.setdefault(job.parent, "incomplete equilibrium force evaluation")
                    continue
                for label, raw in job.decode(forces, ref[1]):
                    store.put_by_key(records[job.parent][label][0], len(job.atoms), None, raw)
        else:  # several ranks: this rank's share, then every result on every rank
            order, local, index_of = [], {}, {}

            def share():
                for g, job in enumerate(jobs()):
                    order.append((job.parent, job.key, len(job.atoms)))
                    if g % comm.size == comm.rank:
                        index_of[id(job)] = g
                        yield job

            for job, energy, forces in evaluate_displacements(model, share(), **limits):
                local[index_of.pop(id(job))] = (energy, forces)
            for start in range(0, len(order), GATHER_JOBS):
                chunk = order[start:start + GATHER_JOBS]
                offsets = np.concatenate([[0], np.cumsum([n for _, _, n in chunk])]).astype(int)
                energies, forces = np.zeros(len(chunk)), np.zeros((int(offsets[-1]), 3))
                for j in range(len(chunk)):
                    got = local.pop(start + j, None)
                    if got is not None:  # NaN results stay NaN through the sum
                        energies[j] = got[0]
                        forces[offsets[j]:offsets[j + 1]] = got[1]
                comm.sum(energies)
                comm.sum(forces)
                for j, (parent, label, natoms) in enumerate(chunk):
                    finish(parent, label, natoms, float(energies[j]), forces[offsets[j]:offsets[j + 1]])

        results = []
        for parent, (atoms, analysis) in enumerate(zip(atoms_list, analyses)):
            reference_label = "eq" if kind == "vibrations" else "reference"
            reference = store.get_by_key(*records[parent][reference_label])
            error = failed.get(parent)
            if reference is None:
                error = error or "incomplete equilibrium force evaluation"
            if error:
                results.append(config._result_type(atoms=atoms, energy=float("nan"), failed=True, error=error))
                continue
            energy, forces = reference
            # This is the single ASE cache compatibility boundary. Its numerical
            # readers consume fresh force copies directly from bounded storage;
            # no second displacement pass or per-displacement JSON is needed.
            analysis.cache = ASEForceCache(store, records[parent], store.directory)
            if symmetries[parent] is not None:
                analysis.cache = SymmetricForces(analysis.cache, symmetries[parent], nfree)
            atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
            grouping_error = None
            try:
                if checks[parent]:
                    grouping_error = max(_column_error(analysis.cache, *column, config.delta)
                                         for column in checks[parent])
                if hasattr(analysis, "assemble"):  # ConstrainedPlan: the reduced Hessian
                    def forces_of(label, records=records[parent]):
                        got = store.get_by_key(*records[label]) if label in records else None
                        return None if got is None else got[1]

                    data = analysis.assemble(forces_of, config.method)
                    result = config._result_type(atoms=atoms, energy=energy, _data=data)
                elif kind == "vibrations":
                    data = analysis.get_vibrations(method=config.method, direction="central")
                    result = config._result_type(atoms=atoms, energy=energy, _data=data)
                else:
                    analysis.read(method=config.method, symmetrize=config.symmetrize, acoustic=config.acoustic)
                    analysis.calc = None
                    analysis.atoms.calc = None
                    result = config._result_type(atoms=atoms, energy=energy, _analysis=analysis)
            except RuntimeError as exc:
                if "missing or mismatched displacement force record" not in str(exc):
                    raise
                results.append(config._result_type(atoms=atoms, energy=float("nan"), failed=True, error=str(exc)))
                continue
            finally:
                # Results own their assembled arrays, never the raw force store
                # or its temporary spill files (also when analysis fails).
                analysis.cache = {}
            result.coloring_error = grouping_error
            results.append(result)
    result = results[0] if single else results
    return (result, stats) if return_stats else result
