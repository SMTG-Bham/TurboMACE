"""Force matching of the centroid potential of mean force (Te-PIGS)."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .. import units
from ..model import resolve_potential


def replica_mean_force(positions, forces, masses, temperature, weights, replica=0):
    """Scaled-gradient estimate of the single-replica mean force (Kapil, arXiv:2610.32652, eq. 4).

    For continuous Trotter paths and physical bead forces of shape [..., P, atoms, 3],
    return the weighted sum of physical and cyclic spring forces divided by P, in eV/Å.
    The training coordinate is bead `replica`. Weights start at that bead in cyclic order,
    with first weight one. Choose fixed weights or fit them on independent data. All-one
    weights give the bead-averaged force, still conditioned on the selected bead.
    """
    q, f = np.asarray(positions, dtype=float), np.asarray(forces, dtype=float)
    m, w = np.asarray(masses, dtype=float), np.asarray(weights, dtype=float)
    if q.ndim < 3 or q.shape[-1] != 3 or q.shape != f.shape:
        raise ValueError("positions and forces must have matching shape [..., P, atoms, 3]")
    P, n = q.shape[-3:-1]
    if w.shape != (P,) or P < 1 or w[0] != 1 or not np.isfinite(w).all():
        raise ValueError("weights must have P finite entries starting with 1")
    if m.shape != (n,) or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("masses must be positive and finite, one per atom")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if not isinstance(replica, (int, np.integer)) or not 0 <= replica < P:
        raise ValueError("replica must be a bead index")
    omega_p = P * units.kB * temperature / units.hbar
    # Move the symmetric cyclic Laplacian to the weights. Equal weights cancel the
    # springs exactly without forming large, nearly cancelling spring forces.
    w = np.roll(w, replica)
    curvature = (w - np.roll(w, 1)) + (w - np.roll(w, -1))
    physical = np.einsum("p,...pij->...ij", w, f)
    spring = -omega_p**2 * m[:, None] * np.einsum("p,...pij->...ij", curvature, q - q[..., :1, :, :])
    return (physical + spring) / P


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


def export_centroid_forces(path, results, model, *, discard=0.0, chunk=32):
    """Write a force-only MACE training set in extended XYZ and return the number of frames.

    For each saved frame of one or more PIMD results, REF_forces is the instantaneous
    bead-averaged force minus the baseline model's force at the centroid, both in eV/Å.
    The centroid_forces column retains the unsubtracted label. Include frames at time
    >= discard fs. Evaluate up to chunk frames of each walker together. A failed export
    preserves an existing file. Supply the original baseline, including any additive
    correction sampled in the run. Select equilibrated, representative data.
    """
    from ase.io import write

    from .driver import PIMDResult

    if not np.isfinite(discard) or discard < 0:
        raise ValueError("discard must be finite and nonnegative (fs)")
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    tm = resolve_potential(model, "export_centroid_forces", needs=("compute",))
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
                index = cfg["structure_ids"].index(r.structure_id)
                temperature = cfg["temperature"][index]
                n_atoms = len(r.atoms)
                labels = np.asarray(r.centroid_forces)
                expected = (len(r.trajectory), n_atoms, 3)
                if labels.shape != expected:
                    raise ValueError(f"centroid forces have shape {labels.shape}, expected {expected}")
                indices = np.flatnonzero(r.trajectory_steps * cfg["timestep"] >= discard)
                for i in range(0, len(indices), chunk):
                    batch = indices[i:i + chunk]
                    frames = []
                    for j in batch:
                        frame = r.atoms.copy()  # keep features the baseline may read
                        q = r.trajectory[j]
                        frame.positions = q.mean(axis=0) if q.ndim == 3 else q
                        if r.trajectory_cells is not None:
                            frame.set_cell(r.trajectory_cells[j])
                        frames.append(frame)
                    baseline = np.asarray(tm.compute(frames, forces=True, stress=False)["forces"])
                    expected = (len(frames) * n_atoms, 3)
                    if baseline.shape != expected:
                        raise ValueError(f"baseline forces have shape {baseline.shape}, expected {expected}")
                    for j, frame, force in zip(batch, frames, baseline.reshape(len(frames), n_atoms, 3)):
                        label = labels[j]
                        residual = label - force
                        if not np.isfinite(residual).all():
                            raise ValueError(f"non-finite training force at step {r.trajectory_steps[j]}")
                        # A saved result carries the original graph and atom features, including polar
                        # conditions. Keep them on the training frame. Remove final-step momenta and
                        # pre-existing targets that do not describe this geometry or residual model.
                        for key in ("momenta", "forces", "energy", "energies", "free_energy", "stress",
                                    "stresses", "REF_forces", "REF_energy", "REF_stress", "REF_virials"):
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

    Re-evaluates one frame's beads in a batch. Use result.trajectory[:, replica] as the
    corresponding coordinates. Weights are in cyclic order starting at the selected
    bead. A bias on the centroid changes the bead-conditional ensemble.
    """
    cfg = result.config
    if result.failed or result.trajectory is None or result.trajectory.ndim != 4:
        raise ValueError("replica_force_series needs a successful run with beads_in_trajectory=True")
    if (cfg.get("thermostat") or {}).get("type") == "PIGLET":
        raise ValueError("single-replica labels need canonically sampled paths")
    if cfg.get("path_integral", "trotter") != "trotter" or any(cfg.get(k) is not None for k in (
            "bias", "fixed", "fix_com", "contraction", "freeze_centroid", "constrain_centroid")):
        raise ValueError("single-replica labels need unconstrained, unbiased, full-bead Trotter sampling")
    tm = resolve_potential(model, "replica_force_series", needs=("compute",))
    temperature = cfg["temperature"][cfg["structure_ids"].index(result.structure_id)]
    masses = result.atoms.get_masses()
    frames = [result.atoms.copy() for _ in range(cfg["beads"])]
    labels = []
    for j, path in enumerate(result.trajectory):
        for frame, q in zip(frames, path):
            frame.positions = q
            if result.trajectory_cells is not None:
                frame.set_cell(result.trajectory_cells[j])
        physical = tm.compute(frames, forces=True, stress=False)["forces"].reshape(path.shape)
        labels.append(replica_mean_force(path, physical, masses, temperature, weights, replica=replica))
    return np.stack(labels)
