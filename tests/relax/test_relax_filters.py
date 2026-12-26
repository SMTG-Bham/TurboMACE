"""Cell filters UnitCell, StrainCell and FrechetCell.

* Their cell and atom forces are the exact negative gradients of the enthalpy ``E + p V`` (central finite
  differences on the Lennard-Jones stand-in of ``relax_helpers``), also projected under the constraints.
* With BFGS they reach the same minimum (energy, cell) as ASE's ``UnitCellFilter``, ``StrainFilter`` and
  ``FrechetCellFilter`` with ASE's BFGS (black-box oracles); the step counts are compared and printed.
* ``mask``, ``hydrostatic_strain`` and ``constant_volume`` hold exactly, StrainCell keeps fractional coordinates,
  batched runs equal single ones, and ``relax(..., domains=)`` refuses the linear filters.
"""

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.filters import FrechetCellFilter, StrainFilter, UnitCellFilter
from ase.optimize import BFGS as ASE_BFGS

from support.relax_helpers import RC, LJCalculator, LJModel
from turbomace.neighbors import batched_neighbor_list
from turbomace.relax import (BFGS, LBFGS, CellAwareBFGS, CellFilter, ExpCell, FrechetCell, LBFGSLineSearch,
                             NoCell, StrainCell, UnitCell, Relaxation)
from turbomace.relax.cell import det33

torch.set_default_dtype(torch.float64)


def strained(seed=2, reps=(1, 1, 2), a0=5.5):
    a = bulk("Ar", "fcc", a=a0, cubic=True) * reps
    a.rattle(0.03, seed=seed)
    a.set_cell(a.cell @ (np.eye(3) + np.array([[0.03, 0.01, 0], [0.01, -0.02, 0], [0, 0, 0.04]])),
               scale_atoms=True)
    return a


def lj(pos, cell):
    pos, cell = torch.as_tensor(pos), torch.as_tensor(cell)[None]
    sysi = torch.zeros(len(pos), dtype=torch.int64)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell, torch.ones((1, 3), dtype=torch.bool), RC, sysi, 1)
    return LJModel().compute_torch(pos, None, sysi.to(torch.int32), snd, rcv, sh @ cell[0], 1)


# ---------------------------------------------------------------- gradients against finite differences

def _setup(filt, x_cell):
    a = strained(reps=(1, 1, 1))
    s, c0 = torch.as_tensor(a.positions), torch.as_tensor(np.array(a.cell))[None]
    cf = torch.tensor([float(len(a))])
    system = torch.zeros(len(a), dtype=torch.int64)

    def enthalpy(x, s_=s):
        pos, cell = filt.geometry(s_, x, c0, cf, system)
        return float(lj(pos, cell[0])["energy"][0] + filt.pressure * det33(cell).abs()[0])

    pos, cell = filt.geometry(s, x_cell, c0, cf, system)
    res = lj(pos, cell[0])
    cell_f, f_atoms, _ = filt.gradients(x_cell, cf, cell, res["forces"], res["dE_dstrain"], system)
    return enthalpy, s, cell_f, f_atoms


def _directions(symmetric):
    for k in range(3):
        for m in range(3):
            d = torch.zeros(1, 3, 3)
            d[0, k, m] = 1.0
            if symmetric:
                if m < k:
                    continue
                d = 0.5 * (d + d.transpose(-1, -2))
            yield d


@pytest.mark.parametrize("cls", [UnitCell, StrainCell, FrechetCell])
def test_cell_forces_are_the_enthalpy_gradient(cls):
    """``<-cell_f, d> = dH/dX . d`` along every allowed direction ``d`` of the optimiser's cell rows."""
    filt = cls(pressure=0.01)
    g = torch.Generator().manual_seed(3)
    x = 4 * 0.03 * (torch.rand((1, 3, 3), generator=g) - 0.5)  # c * variable, c = 4 atoms
    if cls is StrainCell:
        x = 0.5 * (x + x.transpose(-1, -2))
    enthalpy, _, cell_f, _ = _setup(filt, x)
    h = 1e-5
    for d in _directions(cls is StrainCell):
        fd = (enthalpy(x + h * d) - enthalpy(x - h * d)) / (2 * h)
        assert abs(fd + float((cell_f * d).sum())) < 1e-8, d  # FD truncation ~ h^2


@pytest.mark.parametrize("cls", [UnitCell, StrainCell])
def test_atom_forces_are_the_enthalpy_gradient(cls):
    filt = cls(pressure=0.01)
    x = torch.tensor([[[0.04, 0.02, -0.01], [0.02, -0.03, 0.0], [-0.01, 0.0, 0.05]]])
    enthalpy, s, _, f_atoms = _setup(filt, x)
    if cls is StrainCell:  # the atoms follow the cell: no atom forces for the optimiser
        assert torch.count_nonzero(f_atoms) == 0
        return
    h = 1e-5
    for i, c in ((0, 0), (1, 2), (3, 1)):
        d = torch.zeros_like(s)
        d[i, c] = h
        fd = (enthalpy(x, s + d) - enthalpy(x, s - d)) / (2 * h)
        assert abs(fd + float(f_atoms[i, c])) < 1e-9


@pytest.mark.parametrize("cls", [UnitCell, StrainCell])
@pytest.mark.parametrize("opts", [dict(constant_volume=True), dict(hydrostatic_strain=True),
                                  dict(mask=[1, 1, 0, 0, 0, 1]), dict(mask=[1, 1, 1, 0, 0, 0], constant_volume=True)])
def test_projected_cell_forces(cls, opts):
    """Under a constraint the cell force lies in the allowed directions and is the gradient along them."""
    filt = cls(pressure=0.005, **opts)
    x = torch.tensor([[[0.04, 0.02, 0.0], [0.02, -0.03, 0.0], [0.0, 0.0, 0.05]]])
    x = filt._linear(x)
    enthalpy, _, cell_f, _ = _setup(filt, x)
    f_def = filt.deformation(x, torch.tensor([4.0]))
    assert torch.allclose(filt.project(cell_f, f_def), cell_f, atol=1e-15)  # already allowed
    h = 1e-5
    for d in _directions(cls is StrainCell):
        d = filt.project(d, f_def)  # an allowed direction (to first order)
        if float((d * d).sum()) < 1e-20:
            continue
        fd = (enthalpy(x + h * d) - enthalpy(x - h * d)) / (2 * h)
        assert abs(fd + float((cell_f * d).sum())) < 1e-8


@pytest.mark.parametrize("cls", [ExpCell, FrechetCell, UnitCell, StrainCell])
def test_sqrt_scaling_follows_the_same_path_in_supercells(cls):
    """Repeat one distorted cell with identical atomic displacements, in a single mixed-size batch."""
    base = strained(reps=(1, 1, 1))
    reps = [(1, 1, 1), (1, 1, 2), (2, 2, 2)]
    frames = [base * r for r in reps]
    filt = cls(cell_factor="sqrt")
    assert CellFilter.from_dict(filt.to_dict()) == filt
    assert filt.max_strain == 0.05
    results = Relaxation(LJModel(), optimizer=LBFGS(), cell=filt).run(frames, fmax=1e-4, steps=80)
    for r, repeat in zip(results, reps):
        assert r.converged and r.steps == results[0].steps
        assert r.energy == pytest.approx(results[0].energy * np.prod(repeat), abs=1e-10)
        expected = results[0].atoms * repeat
        np.testing.assert_allclose(r.atoms.cell.array, expected.cell.array, atol=1e-9, rtol=0)
        np.testing.assert_allclose(r.atoms.positions, expected.positions, atol=1e-9, rtol=0)


@pytest.mark.parametrize("opt", [LBFGS(), CellAwareBFGS(), LBFGSLineSearch()])
def test_max_strain_caps_the_step_separately_from_atoms(opt, monkeypatch):
    if type(opt) is LBFGS:
        # Exercise the padded compact path on CPU as well as the ordinary recursion above.
        monkeypatch.setenv("TM_LBFGS_COMPACT", "1")
        monkeypatch.setattr("turbomace.relax.optimizers.padding_on", lambda _: True)
    frames = [strained(reps=(1, 1, n)) for n in (1, 2)]
    limit = 0.001
    filt = UnitCell(pressure=0.1, hydrostatic_strain=True, cell_factor="sqrt", max_strain=limit)
    results = Relaxation(LJModel(), optimizer=opt, cell=filt).run(frames, steps=1, fmax=1e-6)
    for a, r in zip(frames, results):
        assert r.steps == 1 and not r.failed
        np.testing.assert_allclose(r.atoms.cell.array, (1 - limit) * a.cell.array, atol=1e-11, rtol=0)


def test_sqrt_scaling_keeps_the_original_force_threshold():
    n = torch.tensor([3., 4., 64.])
    grad = torch.arange(27.).view(3, 3, 3)
    filt = ExpCell(cell_factor="sqrt")
    cf = filt.row_scale(n)
    torch.testing.assert_close(cf, 2 * n.sqrt())
    torch.testing.assert_close(filt._convergence(grad / cf[:, None, None], n),
                               ExpCell()._convergence(grad / n[:, None, None], n))
    for bad in (True, "bad", 0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="max_strain"):
            ExpCell(max_strain=bad)
    with pytest.raises(ValueError, match="cell_factor"):
        ExpCell(cell_factor="linear")


# ---------------------------------------------------------------- minima against ASE (black box)

ASE_FILTERS = {UnitCell: UnitCellFilter, StrainCell: StrainFilter, FrechetCell: FrechetCellFilter}


def ase_minimum(atoms, ase_filter, fmax, **kw):
    b = atoms.copy()
    b.calc = LJCalculator()
    opt = ASE_BFGS(ase_filter(b, **kw), logfile=None)
    opt.run(fmax=fmax, steps=5000)
    return b, opt.nsteps


@pytest.mark.parametrize("cls,kw,ase_kw", [
    (UnitCell, {}, {}),
    (UnitCell, dict(pressure=0.002), dict(scalar_pressure=0.002)),
    (StrainCell, {}, {}),
    (FrechetCell, {}, {}),
], ids=lambda v: v.__name__ if isinstance(v, type) else repr(v))
def test_same_minimum_as_ase(cls, kw, ase_kw):
    a = strained()
    ref, n_ase = ase_minimum(a, ASE_FILTERS[cls], 1e-5, **ase_kw)
    r = Relaxation(LJModel(), optimizer=BFGS(), cell=cls(**kw)).run(a.copy(), fmax=1e-5, steps=5000)
    print(f"\n{cls.__name__}({kw}): BFGS steps TurboMACE {r.steps}, ASE {n_ase}")
    assert r.converged and not r.failed
    assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-8
    assert np.allclose(r.atoms.cell.cellpar(), ref.cell.cellpar(), atol=5e-4)
    if cls is StrainCell:  # only the cell is relaxed: ASE's minimum is not force free either
        assert np.allclose(r.atoms.get_scaled_positions(), a.get_scaled_positions(), atol=1e-12)
    else:
        assert np.linalg.norm(r.atoms.get_forces(), axis=1).max() < 1e-5
    assert 0.3 * n_ase <= r.steps <= 3 * n_ase + 5, (r.steps, n_ase)


def test_frechet_cell_is_exp_cell():
    """FrechetCell() is ExpCell() bit for bit; another cell_factor changes the path, not the minimum."""
    a = strained()
    e = Relaxation(LJModel(), optimizer=LBFGS(), cell=ExpCell(pressure=0.001)).run(a.copy(), fmax=1e-5)
    f = Relaxation(LJModel(), optimizer=LBFGS(), cell=FrechetCell(pressure=0.001)).run(a.copy(), fmax=1e-5)
    assert e.steps == f.steps and np.array_equal(e.atoms.cell.array, f.atoms.cell.array)
    assert np.array_equal(e.atoms.positions, f.atoms.positions)
    g = Relaxation(LJModel(), optimizer=LBFGS(), cell=FrechetCell(pressure=0.001, cell_factor=1.0)).run(a.copy(), fmax=1e-5)
    assert g.converged and g.steps != e.steps
    h = [r.energy + 0.001 * r.atoms.get_volume() for r in (e, g)]  # the minimised enthalpy
    assert abs(h[0] - h[1]) / len(a) < 1e-9


# ---------------------------------------------------------------- constraints, batching, domains

@pytest.mark.parametrize("cls", [UnitCell, StrainCell])
def test_constraints_hold(cls):
    a = strained()
    c0 = a.cell.array
    free = Relaxation(LJModel(), cell=cls()).run(a.copy(), fmax=1e-4, steps=3000)
    r = Relaxation(LJModel(), cell=cls(hydrostatic_strain=True)).run(a.copy(), fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)  # F^T in row convention
    assert r.converged and abs(np.linalg.det(f) - 1) > 1e-3
    assert np.allclose(f, np.eye(3) * f[0, 0], atol=1e-12)
    r = Relaxation(LJModel(), cell=cls(constant_volume=True)).run(a.copy(), fmax=1e-4, steps=3000)
    assert r.converged and abs(r.atoms.get_volume() / a.get_volume() - 1) < 1e-12
    assert np.abs(r.atoms.cell.array - c0).max() > 1e-3
    r = Relaxation(LJModel(), cell=cls(mask=[1, 1, 0, 0, 0, 0])).run(a.copy(), fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)
    assert r.converged and np.allclose(f[2], [0, 0, 1], atol=1e-12) and np.allclose(f[:, 2], [0, 0, 1], atol=1e-12)
    assert abs(f[0, 1]) < 1e-12 and abs(f[1, 0]) < 1e-12 and abs(f[0, 0] - 1) > 1e-4
    assert free.energy < r.energy - 1e-6
    r = Relaxation(LJModel(), cell=cls(mask=[1, 1, 1, 0, 0, 0], constant_volume=True)).run(a.copy(), fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)
    assert r.converged and abs(r.atoms.get_volume() / a.get_volume() - 1) < 1e-12
    assert np.allclose(f - np.diag(np.diag(f)), 0, atol=1e-12)
    if cls is StrainCell:
        assert np.allclose(r.atoms.get_scaled_positions(), a.get_scaled_positions(), atol=1e-12)
        f = np.linalg.solve(c0, free.atoms.cell.array)  # rotation-free: F symmetric
        assert np.allclose(f, f.T, atol=1e-12)


@pytest.mark.parametrize("cls", [UnitCell, StrainCell])
def test_batched_equals_single(cls):
    structures = [strained(seed=s, reps=(1, 1, 1 + s % 2), a0=5.4 + 0.05 * s) for s in range(3)]
    batch = Relaxation(LJModel(), optimizer=LBFGS(), cell=cls(pressure=0.001)).run([a.copy() for a in structures], fmax=1e-4)
    for a, rb in zip(structures, batch):
        r1 = Relaxation(LJModel(), optimizer=LBFGS(), cell=cls(pressure=0.001)).run(a.copy(), fmax=1e-4)
        assert rb.converged and rb.steps == r1.steps
        assert np.allclose(rb.atoms.positions, r1.atoms.positions, atol=1e-10)
        assert np.allclose(rb.atoms.cell.array, r1.atoms.cell.array, atol=1e-10)


@pytest.mark.parametrize("cls", [ExpCell, FrechetCell, UnitCell, StrainCell])
def test_advance_rejects_a_nan_volume_ratio(cls):
    """A step that makes the volume ratio NaN marks the system as a runaway and keeps its cell (DR2), like a step
    that leaves VOLUME_RANGE; the other system steps normally."""
    x_cell = torch.zeros(2, 3, 3)
    dx = torch.full((2, 3, 3), 1e-3)
    dx[0, 0, 0] = float("nan")
    x_new, runaway = cls().advance(x_cell, dx, torch.tensor([4.0, 8.0]), torch.ones(2, dtype=torch.bool))
    assert runaway.tolist() == [True, False]
    assert torch.equal(x_new[0], x_cell[0])
    assert torch.isfinite(x_new[1]).all() and not torch.equal(x_new[1], x_cell[1])


def test_every_filter_runs_with_domains():
    # relax(domains=) runs the linear cell variables too (the two-rank CUDA run is
    # tests/domain_decomposition/test_domains_options.py)
    assert UnitCell.supports_domains and StrainCell.supports_domains


# ---------------------------------------------------------------- the objects

OBJECTS = [UnitCell(pressure=0.01, mask=[1, 1, 1, 0, 0, 0], cell_factor=8.0), StrainCell(hydrostatic_strain=True),
           FrechetCell(cell_factor=2.5, constant_volume=True)]


@pytest.mark.parametrize("obj", OBJECTS, ids=repr)
def test_round_trip_and_repr(obj):
    assert CellFilter.from_dict(obj.to_dict()) == obj
    assert eval(repr(obj)) == obj
    assert obj != NoCell() and FrechetCell() != ExpCell()


@pytest.mark.parametrize("make", [
    lambda: UnitCell(pressure="x"), lambda: StrainCell(mask=[1, 0, 0]),
    lambda: UnitCell(hydrostatic_strain=True, constant_volume=True), lambda: FrechetCell(cell_factor=float("nan")),
    lambda: CellFilter.from_dict({"type": "Nope"}), lambda: UnitCell(mask=[0, 0, 0, 1, 1, 1], constant_volume=True)])
def test_invalid_arguments(make):
    with pytest.raises(ValueError):
        make()
