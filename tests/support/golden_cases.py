"""Shared inputs of the golden md/relax trajectories (#48; tests/fixtures/ensembles_golden).

Each case is the arguments every API version shares (time step, steps, logging, seeds); the dynamics or optimiser
arguments are in the recorder (the string API it replaced) and in tests/md/test_ensembles_golden.py (the classes).
"""

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

_MD = dict(temperature=[80.0, 120.0, 60.0], timestep=4.0, steps=30, log_interval=5, trajectory_interval=10, seed=11)

MD_CASES = {name: dict(_MD) for name in (
    "nve", "langevin_torch", "langevin_hash", "langevin_nocom_torch", "bussi_torch", "bussi_hash",
    "npt_langevin_iso_torch", "npt_langevin_iso_hash", "npt_bussi_iso_torch", "npt_bussi_iso_hash",
    "npt_bussi_aniso_torch", "npt_bussi_aniso_hash", "npt_langevin_aniso_torch", "npt_langevin_aniso_hash",
    "langevin_split_torch", "bussi_split_hash")}

RELAX_CASES = {name: dict(fmax=1e-6, steps=25, refill="eager") for name in (
    "fire_fixed", "fire2_fixed", "abc_fire_fixed", "lbfgs_fixed", "bfgs_fixed", "fire_cell", "fire2_cell",
    "abc_fire_cell", "lbfgs_cell", "bfgs_cell", "lbfgs_cell_pressure", "fire_cell_kwargs")}


def assert_record_matches(got, ref, name, *, exact=False):
    """Compare recorded trajectories portably, or same-environment runs exactly.

    Historical FP64 recordings admit only 1e-12 absolute/relative roundoff from
    platform math libraries. Keys, shapes, dtypes and discrete values stay exact;
    ``exact=True`` also requires identical floating values (including NaN masks).
    See ``tests/fixtures/ensembles_golden/README.md`` for the replay evidence.
    """
    keys = sorted(k for k in ref if k.startswith(name + "."))
    assert keys and sorted(got) == keys
    for key in keys:
        actual, expected = np.asarray(got[key]), np.asarray(ref[key])
        assert actual.shape == expected.shape, key
        assert actual.dtype == expected.dtype, key
        if exact or not np.issubdtype(expected.dtype, np.floating):
            assert np.array_equal(actual, expected, equal_nan=True), key
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12,
                                       equal_nan=True, err_msg=key)


def md_structures():
    """Two periodic argon cells with thermal velocities and one without velocities (Maxwell-Boltzmann draw)."""
    out = []
    for seed, cells in ((1, (2, 2, 2)), (2, (3, 2, 2))):
        at = bulk("Ar", "fcc", a=5.26, cubic=True) * cells
        at.rattle(0.03, seed=seed)
        MaxwellBoltzmannDistribution(at, temperature_K=100.0, rng=np.random.default_rng(seed))
        Stationary(at)
        out.append(at)
    plain = bulk("Ar", "fcc", a=5.30, cubic=True) * (2, 2, 2)
    plain.set_cell(plain.cell @ (np.eye(3) + 0.01 * np.array([[1, 0.2, 0], [0, -1, 0.1], [0, 0, 0.5]])),
                   scale_atoms=True)
    out.append(plain)
    return out


def relax_structures(cell=True):
    """Rattled, strained argon cells (and, at a fixed cell, a non-periodic cluster)."""
    rng = np.random.default_rng(5)
    out = []
    for i in range(3):
        a = bulk("Ar", "fcc", a=5.3 + 0.1 * rng.normal(), cubic=True) * (1, 1, 1 + i % 2)
        a.rattle(0.05, seed=10 + i)
        a.set_cell(a.cell @ (np.eye(3) + 0.02 * rng.normal(size=(3, 3))), scale_atoms=True)
        out.append(a)
    if not cell:
        pos = bulk("Ar", "fcc", a=5.3, cubic=True).repeat((2, 2, 2)).positions
        # Atom identities/order used to record the fixtures. Equal FCC radii make
        # the old argsort(...)[:13] depend on NumPy's unstable sort implementation;
        # reordering also assigns the seeded rattle to different atoms.
        pos = pos[[28, 7, 10, 17, 21, 25, 15, 14, 12, 23, 26, 24, 20]]
        c = Atoms("Ar13", positions=pos, cell=np.eye(3) * 30, pbc=False)
        c.rattle(0.05, seed=1)
        out.append(c)
    return out


def md_record(name, results):
    """Flat dict of the arrays to compare for one md case."""
    out = {}
    for i, r in enumerate(results):
        p = f"{name}.{i}."
        out[p + "positions"] = r.atoms.positions
        out[p + "velocities"] = r.atoms.get_velocities()
        out[p + "cell"] = r.atoms.cell.array
        out[p + "energy"] = np.array([r.energy])
        out[p + "steps"] = np.array([r.steps])
        for f in r.log.dtype.names:
            if f not in ("conserved", "target_temperature"):  # added after the fixtures were recorded (#45, #127)
                out[p + "log_" + f] = r.log[f]
        out[p + "trajectory"] = r.trajectory
        out[p + "trajectory_steps"] = r.trajectory_steps
        if not r.failed:
            out[p + "forces"] = r.atoms.get_forces()
            if r.atoms.pbc.all():
                out[p + "stress"] = r.atoms.get_stress()
    return out


def relax_record(name, results):
    out = {}
    for i, r in enumerate(results):
        p = f"{name}.{i}."
        out[p + "positions"] = r.atoms.positions
        out[p + "cell"] = r.atoms.cell.array
        out[p + "energy"] = np.array([r.energy])
        out[p + "steps"] = np.array([r.steps])
        out[p + "flags"] = np.array([r.converged, r.failed])
        out[p + "forces"] = r.atoms.get_forces()
        if "stress" in r.atoms.calc.results:
            out[p + "stress"] = r.atoms.get_stress()
    return out
