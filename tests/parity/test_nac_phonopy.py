"""LO-TO splitting at finite q against phonopy's Gonze method (black box, CONTRIBUTING section 2).

phonopy receives the force constants of the same TurboMACE phonon run, the Born charges and epsilon_inf, with its
Gonze method and the e^2/(4 pi eps0) factor in eV Angstrom selected explicitly. Findings that set the tolerances:

- NAC off at commensurate q, phonopy equals ASE to its unit constants (checks the force-constant mapping).
- Rigid ions (point charges, TurboMACE's direct-Ewald ``Electrostatics``) have an exact answer at the points of a
  larger supercell: ours reproduces it to rounding; phonopy's dipole sum is within about 1.5 meV of it.
- MACEField BaTiO3 (short-ranged force constants): on a 4x4x4 supercell the two codes agree within about 2 meV at
  finite q and 1 meV at |q| = 0.01; on small supercells the interpolation of the short-range remainder (ASE's plain
  lattice sum, phonopy's shortest vectors) dominates.

Needs phonopy (``pytest.importorskip``); the BaTiO3 test also needs mace-field (``TM_MACEFIELD_OVERLAY``,
``TM_MACEFIELD_DIR``) and is slow.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms, units

from turbomace.phonons import Phonons

F2E = units._hplanck * 1e12 / units._e  # THz -> eV
A = 4.0


def _phonopy(result, atoms, sc):
    """A Phonopy object holding ``result``'s force constants (phonopy's supercell atom order)."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    ph = Phonopy(PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=atoms.cell.array,
                              scaled_positions=atoms.get_scaled_positions(), masses=atoms.get_masses()),
                 supercell_matrix=np.diag(sc), primitive_matrix=None)
    spos = ph.supercell.scaled_positions * np.array(sc)  # in units of the input cell
    analysis = result._require_analysis()  # ASE >= 3.30: get_lattice_vectors() is (cells, 3)
    lattice = (analysis.get_lattice_vectors() if hasattr(analysis, "get_lattice_vectors")
               else np.asarray(analysis._lattice_vectors_array).T)
    blocks = result.get_force_constants()  # (cells, 3N, 3N): Phi(atom a in cell 0, atom b in cell R)
    cell_of = {tuple(np.mod(r, sc)): n for n, r in enumerate(lattice)}
    frac = atoms.get_scaled_positions()
    idx, cells = [], []
    for p in spos:
        d = p - frac
        b = int(np.argmin(np.abs(d - np.rint(d)).sum(1)))
        idx.append(b)
        cells.append(np.rint(p - frac[b]).astype(int))
    ns = len(spos)
    fc = np.zeros((ns, ns, 3, 3))
    for i in range(ns):
        for j in range(ns):
            n = cell_of[tuple(np.mod(cells[j] - cells[i], sc))]
            fc[i, j] = blocks[n, 3 * idx[i]:3 * idx[i] + 3, 3 * idx[j]:3 * idx[j] + 3]
    ph.force_constants = fc
    return ph


def _phonopy_energies(ph, q, becs=None, eps=None):
    ph.nac_params = None if becs is None else {"born": becs, "dielectric": eps, "method": "gonze",
                                               "factor": units.Hartree * units.Bohr}
    ph.run_qpoints(q)
    return np.sort(ph.get_qpoints_dict()["frequencies"] * F2E, axis=1)


def _distorted_perovskite():
    # Ti off centre and a sheared cell: the Born charges of a MACEField model are not symmetric here
    return Atoms("BaTiO3", scaled_positions=[[0, 0, 0], [.52, .51, .53], [.5, .5, .02], [.5, 0, .49], [0, .5, .49]],
                 cell=[[A, 0, 0], [0.06, A, 0], [0.04, -0.05, A * 1.01]], pbc=True)


def test_rigid_ion_perovskite_against_the_exact_result_and_phonopy():
    """Point charges at general positions: the corrected 2x2x2 supercell against the exact 4x4x4 result (ours to
    rounding, phonopy's Gonze method within its dipole sum's error) and the mapping check at commensurate q."""
    pytest.importorskip("phonopy")
    from turbomace.electrostatics import Electrostatics

    at = _distorted_perovskite()
    at.set_initial_charges([2.0, 4.0, -2.0, -2.0, -2.0])
    r = {}
    for n, grid in ((2, 10), (4, 16)):
        pot = Electrostatics("ewald", cutoff=12.0, alpha=0.45, grid=(grid,) * 3)
        r[n] = Phonons(pot, supercell=(n, n, n), delta=0.005, symmetrize=0, acoustic=False, method="standard").run(at)
        assert not r[n].failed, r[n].error
    becs = np.stack([c * np.eye(3) for c in at.get_initial_charges()])
    q = [[.25, 0, 0], [.25, .25, 0], [.25, .25, .25], [.75, .25, 0], [.25, .5, 0]]
    exact = np.sort(r[4].band_structure(q), 1)
    ours = np.sort(r[2].band_structure(q, becs=becs, dielectric=np.eye(3)), 1)
    ph = _phonopy(r[2], at, (2, 2, 2))
    theirs = _phonopy_energies(ph, q, becs, np.eye(3))
    plain = np.sort(r[2].band_structure(q), 1)
    assert np.abs(ours - exact).max() <= 1e-5  # eV
    assert np.abs(theirs - exact).max() <= 3e-3
    assert np.abs(plain - exact).max() > 5e-3  # the correction matters at these points
    comm = [[.5, 0, 0], [.5, .5, 0], [0, .5, .5]]
    assert np.abs(_phonopy_energies(ph, comm) - np.sort(r[2].band_structure(comm), 1)).max() <= 1e-5


_DIR = os.environ.get("TM_MACEFIELD_DIR", "")
_OVERLAY = os.environ.get("TM_MACEFIELD_OVERLAY", "")


@pytest.mark.slow
def test_batio3_macefield_against_phonopy(tmp_path):
    """MACE-Field-BaTiO3 (tutorial checkpoint): its own Born charges and epsilon_inf = 1 + chi in a distorted cell,
    4x4x4 force constants; ours against phonopy's Gonze method at finite q and near Gamma."""
    pytest.importorskip("phonopy")
    if not (_DIR and _OVERLAY and Path(_DIR).is_dir() and Path(_OVERLAY).is_dir()):
        pytest.skip("set TM_MACEFIELD_OVERLAY and TM_MACEFIELD_DIR")
    from turbomace import load

    script = Path(__file__).resolve().parents[1] / "support" / "macefield_oracle.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [_OVERLAY, os.environ.get("PYTHONPATH", "")])))
    subprocess.run([sys.executable, "-W", "ignore", str(script), "checkpoint",
                    str(Path(_DIR) / "batio3/MACE-Field-BaTiO3.model"),
                    str(Path(_DIR) / "batio3/batio3_qe_train_sample.extxyz"), str(tmp_path)],
                   env=env, check=True, capture_output=True, text=True)
    tm = load(str(tmp_path / "program.tmace"), radial="exact")
    at = _distorted_perovskite()
    at.info["external_field"] = [0.0, 0.0, 0.0]
    resp = tm.compute(at, response=True)
    becs = resp["becs"] - resp["becs"].mean(axis=0)  # the raw sum is at rounding level
    assert np.abs(becs[1] - becs[1].T).max() > 1e-3  # asymmetric: field and displacement axes are distinguished
    eps = np.eye(3) + resp["susceptibility"]
    eps = (eps + eps.T) / 2
    sc = (4, 4, 4)
    res = Phonons(tm, supercell=sc).run(at)
    assert not res.failed, res.error
    ph = _phonopy(res, at, sc)
    near = [[.01, 0, 0], [0, 0, .01], [0, .007, .007]]
    far = [[.05, 0, 0], [0, 0, .05], [.1, .05, 0], [.2, .1, .3], [.37, .12, -.21]]
    for q, tol in ((near, 1e-3), (far, 3e-3)):  # measured 2 Dec: 0.06-0.82 meV and 0.25-2.0 meV
        ours = np.sort(res.band_structure(q, becs=becs, dielectric=eps), 1)
        theirs = _phonopy_energies(ph, q, becs, eps)
        assert np.abs(ours - theirs).max() <= tol, np.abs(ours - theirs).max(1)
        assert np.abs(ours - np.sort(res.band_structure(q), 1)).max() > 1e-3  # the correction matters there
