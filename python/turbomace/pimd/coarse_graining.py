"""Force matching of the centroid potential of mean force (Te-PIGS)."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .. import units
from ..model import resolve_potential


def _replica_inputs(positions, forces, masses, temperature, replica):
    q, f = np.asarray(positions, dtype=float), np.asarray(forces, dtype=float)
    m = np.asarray(masses, dtype=float)
    if q.ndim < 3 or q.shape[-1] != 3 or q.shape != f.shape:
        raise ValueError("positions and forces must have matching shape [..., P, atoms, 3]")
    P, n = q.shape[-3:-1]
    if m.shape != (n,) or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("masses must be positive and finite, one per atom")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if isinstance(replica, bool) or not isinstance(replica, (int, np.integer)) or not 0 <= replica < P:
        raise ValueError("replica must be a bead index")
    return q, f, m, P


def replica_mean_force(positions, forces, masses, temperature, weights, replica=0):
    """Scaled-gradient estimate of the single-replica mean force (Kapil, arXiv:2610.32652, eq. 4).

    For continuous Trotter paths and physical bead forces of shape [..., P, atoms, 3],
    return the weighted sum of physical and cyclic spring forces divided by P, in eV/Å.
    The training coordinate is bead `replica`. Weights start at that bead in cyclic order,
    with first weight one. Choose fixed weights or fit them on independent data. All-one
    weights give the bead-averaged force, still conditioned on the selected bead.
    """
    q, f, m, P = _replica_inputs(positions, forces, masses, temperature, replica)
    w = np.asarray(weights, dtype=float)
    if w.shape != (P,) or w[0] != 1 or not np.isfinite(w).all():
        raise ValueError("weights must have P finite entries starting with 1")
    omega_p = P * units.kB * temperature / units.hbar
    # Move the symmetric cyclic Laplacian to the weights. Equal weights cancel the
    # springs exactly without forming large, nearly cancelling spring forces.
    w = np.roll(w, replica)
    curvature = (w - np.roll(w, 1)) + (w - np.roll(w, -1))
    physical = np.einsum("p,...pij->...ij", w, f)
    spring = -omega_p**2 * m[:, None] * np.einsum("p,...pij->...ij", curvature, q - q[..., :1, :, :])
    return (physical + spring) / P


def harmonic_replica_force(positions, forces, masses, temperature, hessian, replica=0):
    """Estimate the single-bead mean force with one weight vector per normal mode.

    Arguments and result follow :func:`replica_mean_force`. Replace its scalar
    weights by a symmetric Cartesian ``hessian`` in eV/Å², shape (3N, 3N),
    in the same atom order and frame. Use one fixed reference or the Hessian
    at the selected bead. Do not use other beads of this path to choose it.

    For a positive semidefinite quadratic potential, these weights cancel all
    conditional noise, including correlations between different atoms and
    directions. Anharmonic forces retain the same conditional mean as any
    other weighting. Negative reference curvatures are treated as flat, with
    equal bead weights. This needs a dense eigendecomposition once per call.
    """
    q, f, m, P = _replica_inputs(positions, forces, masses, temperature, replica)
    h = np.asarray(hessian, dtype=float)
    d = 3 * len(m)
    if h.shape != (d, d) or not np.isfinite(h).all() or not np.allclose(h, h.T, rtol=1e-9, atol=1e-12):
        raise ValueError("hessian must be a finite symmetric (3N, 3N) matrix")
    mass = np.repeat(np.sqrt(m), 3)
    values, modes = np.linalg.eigh((h + h.T) * 0.5 / mass[:, None] / mass)
    omega_p = P * units.kB * temperature / units.hbar
    # The bounded exponential form of cosh((P/2 - p) alpha) / cosh(P alpha/2)
    # also works at zero frequency and at very low temperature.
    alpha = 2 * np.arcsinh(np.sqrt(np.maximum(values, 0.)) / (2 * omega_p))
    p = ((np.arange(P) - int(replica)) % P)[:, None]
    w = (np.exp(-p * alpha) + np.exp(-(P - p) * alpha)) / (1 + np.exp(-P * alpha))
    lap = (w - np.roll(w, 1, axis=0)) + (w - np.roll(w, -1, axis=0))
    # Displacements and forces transform dually in mass-weighted coordinates.
    shape = (*q.shape[:-2], d)
    x = ((q - q[..., replica, None, :, :]).reshape(shape) * mass) @ modes
    force = (f.reshape(shape) / mass) @ modes
    label = (force * w - omega_p**2 * x * lap).mean(axis=-2)
    return ((label @ modes.T) * mass).reshape(*q.shape[:-3], len(m), 3)


def fit_replica_weights(positions, forces, masses, temperature, replica=0):
    """Fit the weights of :func:`replica_mean_force` that minimise the label's noise.

    Every weight vector starting with one gives the same conditional mean, so the
    one with the smallest mean square over the samples has the least noise. The
    label is linear in the weights, so this is a least-squares fit over the beads
    alone, with no binning of the training coordinate. Arguments are as for
    :func:`replica_mean_force`. Fit on frames other than those you label, or
    cross-fit between independent walkers. For a harmonic potential the fit tends
    to the weights that cancel the noise exactly.
    """
    q = np.asarray(positions, dtype=float)
    if q.ndim < 3:
        raise ValueError("positions and forces must have matching shape [..., P, atoms, 3]")
    P = q.shape[-3]
    eye = np.eye(P)
    base = replica_mean_force(q, forces, masses, temperature, eye[0], replica=replica).ravel()
    if P == 1:
        return np.ones(1)
    terms = np.stack([replica_mean_force(q, forces, masses, temperature, eye[0] + eye[p], replica=replica).ravel()
                      - base for p in range(1, P)], axis=1)
    if terms.shape[0] < P - 1:
        raise ValueError("need at least P - 1 label components to fit P - 1 weights")
    return np.concatenate([[1.0], np.linalg.lstsq(terms, -base, rcond=None)[0]])


def _label_model(model, frontend):
    from .config import model_identity

    tm = resolve_potential(model, frontend, needs=("compute",))
    # Hash the program once for the whole export, even when streaming many walkers.
    return tm, model_identity(tm) if hasattr(tm, "r_max") else {}


def _label_walker(result, tm, identity):
    """Check the sampled physics. The evaluator may use a different device, precision or radial table."""
    from .config import dispersion_identity
    from .forces import bead_input_identity

    cfg = result.config
    walker = cfg["structure_ids"].index(result.structure_id)
    sampled = cfg.get("model", {})
    for key in ("program_sha256", "fingerprint_sha256"):
        if key in sampled and sampled[key] != identity.get(key):
            raise ValueError("the model for force matching must match the sampled potential")
    if cfg.get("version", 1) >= 2:
        if dispersion_identity(tm) != cfg["dispersion"]:
            raise ValueError("the dispersion correction for force matching must match the sampled potential")
        saved = cfg["walker_inputs"]
        if bead_input_identity(tm, result.atoms) != ({} if saved is None else saved[walker]):
            raise ValueError(f"model inputs differ from those sampled for walker {result.structure_id}")
    return walker


def _check_frames(result):
    cfg = result.config
    n, atoms = len(result.trajectory), len(result.atoms)
    shape = result.trajectory.shape
    if shape not in ((n, atoms, 3), (n, cfg["beads"], atoms, 3)):
        raise ValueError(f"unexpected trajectory shape {shape} for {atoms} atoms and {cfg['beads']} beads")
    steps = np.asarray(result.trajectory_steps)
    if steps.shape != (n,) or steps.dtype.kind not in "iu" or np.any(steps < 0):
        raise ValueError("trajectory steps must give one nonnegative integer per frame")
    cells = result.trajectory_cells
    if cells is None and cfg.get("barostat") is not None:
        raise ValueError("a variable-cell trajectory needs saved cells")
    if cells is not None and cells.shape != (n, 3, 3):
        raise ValueError("trajectory cells must have shape (frames, 3, 3)")
    return steps


def _geometry(result, j):
    q = result.trajectory[j]
    cell = None if result.trajectory_cells is None else result.trajectory_cells[j]
    if not np.isfinite(q).all() or (cell is not None and not np.isfinite(cell).all()):
        raise ValueError(f"non-finite training geometry at step {result.trajectory_steps[j]}")
    return q, cell


def _baseline_forces(tm, frames, n_atoms):
    forces = np.asarray(tm.compute(frames, forces=True, stress=False)["forces"])
    expected = (len(frames) * n_atoms, 3)
    if forces.shape != expected:
        raise ValueError(f"baseline forces have shape {forces.shape}, expected {expected}")
    return forces.reshape(len(frames), n_atoms, 3)


def export_centroid_forces(path, results, model, *, discard=0.0, chunk=32):
    """Write a force-only MACE training set in extended XYZ and return the number of frames.

    For each saved frame of one or more PIMD results, REF_forces is the instantaneous
    bead-averaged force minus the baseline model's force at the centroid, both in eV/Å.
    The centroid_forces column retains the unsubtracted label. Include frames at time
    >= discard fs. Evaluate up to chunk frames of each walker together. A failed export
    preserves an existing file. Supply the original baseline, including any additive
    correction sampled in the run. Recorded model fingerprints, dispersion and walker
    inputs are checked when available. Select equilibrated, representative data.
    """
    from ase.io import write

    from .driver import PIMDResult

    if not np.isfinite(discard) or discard < 0:
        raise ValueError("discard must be finite and nonnegative (fs)")
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    tm, identity = _label_model(model, "export_centroid_forces")
    path = Path(path)
    count = 0
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        try:
            for r in ([results] if isinstance(results, PIMDResult) else results):
                if r.failed or r.trajectory is None or r.centroid_forces is None:
                    raise ValueError("export needs successful PIMD walkers with trajectory frames")
                if (r.config.get("thermostat") or {}).get("type") == "PIGLET":
                    raise ValueError("centroid force matching needs canonically sampled paths")
                if r.config.get("path_integral", "trotter") not in ("trotter", "eco"):
                    raise ValueError("centroid force export needs bead-averaged physical forces (Trotter or Eco)")
                cfg = r.config
                if cfg.get("fixed") is not None:
                    raise ValueError("centroid force export requires mobile bead coordinates")
                if cfg.get("contraction") is not None:
                    raise ValueError("centroid force export requires full bead forces without contraction")
                index = _label_walker(r, tm, identity)
                temperature = cfg["temperature"][index]
                n_atoms = len(r.atoms)
                labels = np.asarray(r.centroid_forces)
                expected = (len(r.trajectory), n_atoms, 3)
                if labels.shape != expected:
                    raise ValueError(f"centroid forces have shape {labels.shape}, expected {expected}")
                indices = np.flatnonzero(_check_frames(r) * cfg["timestep"] >= discard)
                for i in range(0, len(indices), chunk):
                    batch = indices[i:i + chunk]
                    frames = []
                    for j in batch:
                        frame = r.atoms.copy()  # keep features the baseline may read
                        q, cell = _geometry(r, j)
                        frame.positions = q.mean(axis=0) if q.ndim == 3 else q
                        if cell is not None:
                            frame.set_cell(cell)
                        frames.append(frame)
                    baseline = _baseline_forces(tm, frames, n_atoms)
                    for j, frame, force in zip(batch, frames, baseline):
                        label = labels[j]
                        residual = label - force
                        if not np.isfinite(residual).all():
                            raise ValueError(f"non-finite training force at step {r.trajectory_steps[j]}")
                        # A saved result carries the original graph and atom features, including polar
                        # conditions. Keep them on the training frame. Remove final-step momenta and
                        # pre-existing targets that do not describe this geometry or residual model.
                        for key in ("momenta", "forces", "energy", "energies", "free_energy", "stress",
                                    "stresses", "centroid_forces", "REF_forces", "REF_energy", "REF_stress",
                                    "REF_virials"):
                            frame.info.pop(key, None)
                            frame.arrays.pop(key, None)
                        frame.set_constraint()
                        frame.info.update(step=int(r.trajectory_steps[j]), walker=int(r.structure_id),
                                           temperature_K=float(temperature), beads=cfg["beads"])
                        frame.arrays.update(centroid_forces=label, REF_forces=residual)
                        write(stream, frame, format="extxyz", write_results=False)
                        count += 1
            if not count:
                raise ValueError("no trajectory frames remain after discard")
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)
    return count


def replica_force_series(result, model, weights, *, replica=0):
    """Return selected-bead force labels for a saved equilibrium Trotter trajectory.

    Re-evaluate each frame with the sampled model and inputs, one batch of beads
    at a time. The corresponding coordinates are result.trajectory[:, replica].
    Weights are in cyclic order starting at the selected bead. A bias on the
    centroid changes the bead-conditional ensemble.
    """
    cfg = result.config
    if result.failed or result.trajectory is None or result.trajectory.ndim != 4:
        raise ValueError("replica_force_series needs a successful run with beads_in_trajectory=True")
    if (cfg.get("thermostat") or {}).get("type") == "PIGLET":
        raise ValueError("single-replica labels need canonically sampled paths")
    if cfg.get("path_integral", "trotter") != "trotter" or any(cfg.get(k) is not None for k in (
            "bias", "fixed", "fix_com", "contraction", "freeze_centroid", "constrain_centroid")):
        raise ValueError("single-replica labels need unconstrained, unbiased, full-bead Trotter sampling")
    tm, identity = _label_model(model, "replica_force_series")
    temperature = cfg["temperature"][_label_walker(result, tm, identity)]
    masses = result.atoms.get_masses()
    frames = [result.atoms.copy() for _ in range(cfg["beads"])]
    labels = []
    for j, step in enumerate(_check_frames(result)):
        path, cell = _geometry(result, j)
        for frame, q in zip(frames, path):
            frame.positions = q
            if cell is not None:
                frame.set_cell(cell)
        physical = _baseline_forces(tm, frames, len(masses))
        label = replica_mean_force(path, physical, masses, temperature, weights, replica=replica)
        if not np.isfinite(label).all():
            raise ValueError(f"non-finite training force at step {step}")
        labels.append(label)
    return np.stack(labels)


def conditional_paths(atoms, model, beads, temperature, *, replica=None, walkers=1, steps, refresh=0.3,
                      interval=1, seed=0):
    """Sample Trotter paths with the centroid or one bead held at the supplied geometry.

    This Monte Carlo diagnostic for small systems mixes each path with
    a free Gaussian ring (preconditioned Crank–Nicolson). The spring density
    cancels in the Metropolis ratio. Times in the chain have no dynamical
    interpretation. Every bead starts at the target. Discard equilibration
    and compare independent walkers. Repeat at representative targets to
    measure noise across a distribution.

    Parameters
    ----------
    atoms : ase.Atoms
        Unconstrained geometry with physical isotope masses. Isolated
        structures or fixed periodic cells with continuous zero-winding paths.
    model : object or str
        Potential accepting batches in ``compute``, or a model file.
    beads : int
        Number of beads, at least two.
    temperature : float
        Physical temperature in kelvin.
    replica : int or None, optional
        Hold this zero-based bead fixed, or the centroid if omitted.
    walkers, steps : int
        Independent chains at the same geometry and proposals per chain.
    refresh : float, optional
        Amplitude of the new free path in (0, 1]. Reduce for poor acceptance.
    interval : int, optional
        Record each multiple of this step, including repeated paths on rejection.
    seed : int, optional
        Seed for a private NumPy generator.

    Returns
    -------
    positions, forces : numpy.ndarray
        Continuous positions in Å and physical forces in eV/Å, each of
        shape (walkers, steps // interval, beads, atoms, 3).
    acceptance : numpy.ndarray
        Fraction of proposals accepted per walker over the whole chain.
    """
    from .._validation import count, number
    from .state import resolve_masses, resolve_pbc

    beads, steps = count("beads", beads), count("steps", steps)
    walkers, interval = count("walkers", walkers), count("interval", interval)
    if beads < 2 or interval > steps:
        raise ValueError("conditional_paths needs at least two beads and interval <= steps")
    if replica is not None and (isinstance(replica, bool) or not isinstance(replica, (int, np.integer))
                                or not 0 <= replica < beads):
        raise ValueError("replica must be a bead index or None")
    if not len(atoms) or atoms.constraints or not np.isfinite(atoms.positions).all():
        raise ValueError("conditional_paths needs a finite, nonempty, unconstrained geometry")
    resolve_pbc(atoms)
    mass = resolve_masses(atoms, None)
    kT = units.kB * number("temperature", temperature)
    refresh = number("refresh", refresh, maximum=1.)
    carry = np.sqrt((1 - refresh) * (1 + refresh))
    rng = np.random.default_rng(seed)
    tm = resolve_potential(model, "conditional_paths", needs=("compute",))
    n = len(atoms)
    frames = [atoms.copy() for _ in range(walkers * beads)]
    target = np.asarray(atoms.positions, dtype=float)
    shape = (walkers, beads, n, 3)

    def evaluate(q):
        for frame, pos in zip(frames, q.reshape(-1, n, 3)):
            frame.positions = pos
        out = tm.compute(frames, forces=True, stress=False)
        energy, force = np.asarray(out["energy"], dtype=float), np.asarray(out["forces"], dtype=float)
        if energy.shape != (len(frames),) or force.shape != (len(frames) * n, 3):
            raise ValueError("expected one energy per bead and one force vector per atom")
        if not (np.isfinite(energy).all() and np.isfinite(force).all()):
            raise ValueError("non-finite conditional energy or force")
        # The model may return views into buffers it overwrites on the next call.
        return energy.reshape(walkers, beads).copy(), force.reshape(shape).copy()

    positions = np.empty((walkers, steps // interval, beads, n, 3))
    forces = np.empty_like(positions)
    accepted = np.zeros(walkers, dtype=int)
    q = np.broadcast_to(target, shape).copy()
    energy, force = evaluate(q)
    # The P Gaussian increments of variance P kT / (m omega_P^2)
    # conditioned on zero sum form a Brownian bridge around the ring.
    sigma = units.hbar / np.sqrt(beads * kT * mass[:, None])
    for step in range(1, steps + 1):
        inc = rng.standard_normal(shape)
        inc -= inc.mean(axis=1, keepdims=True)
        offset = carry * (q - target) + refresh * sigma * np.cumsum(inc, axis=1)
        if replica is None:
            offset -= offset.mean(axis=1, keepdims=True)
        else:
            offset -= offset[:, int(replica), None].copy()
        trial = target + offset
        e, f = evaluate(trial)
        # Each walker makes one decision. Subtract before summing so
        # large per-element offsets cancel bead by bead.
        log_ratio = (energy - e).mean(axis=1) / kT
        take = np.log1p(-rng.random(walkers)) < log_ratio
        accepted += take
        q[take], energy[take], force[take] = trial[take], e[take], f[take]
        if step % interval == 0:
            j = step // interval - 1
            positions[:, j], forces[:, j] = q, force
    return positions, forces, accepted / steps
