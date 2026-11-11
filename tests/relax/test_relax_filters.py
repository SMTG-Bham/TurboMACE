"""Cell filters UnitCell, StrainCell and FrechetCell (#45).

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
from turbomace.relax import BFGS, LBFGS, CellFilter, ExpCell, FrechetCell, NoCell, StrainCell, UnitCell, Relaxation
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


@pytest.mark.parametrize("pressure", [0.0, 0.01])
@pytest.mark.parametrize("cls", [UnitCell, StrainCell, FrechetCell])
def test_cell_forces_are_the_enthalpy_gradient(cls, pressure):
    """``<-cell_f, d> = dH/dX . d`` along every allowed direction ``d`` of the optimiser's cell rows."""
    filt = cls(pressure=pressure)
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
    (UnitCell, dict(hydrostatic_strain=True), dict(hydrostatic_strain=True)),
    (UnitCell, dict(mask=[1, 1, 1, 0, 0, 0]), dict(mask=[1, 1, 1, 0, 0, 0])),
    (StrainCell, {}, {}),
    (FrechetCell, {}, {}),
    (FrechetCell, dict(pressure=0.002), dict(scalar_pressure=0.002)),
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


@pytest.mark.parametrize("cls", [UnitCell, StrainCell, FrechetCell])
def test_batched_equals_single(cls):
    structures = [strained(seed=s, reps=(1, 1, 1 + s % 2), a0=5.4 + 0.05 * s) for s in range(3)]
    batch = Relaxation(LJModel(), optimizer=LBFGS(), cell=cls(pressure=0.001)).run([a.copy() for a in structures], fmax=1e-4)
    for a, rb in zip(structures, batch):
        r1 = Relaxation(LJModel(), optimizer=LBFGS(), cell=cls(pressure=0.001)).run(a.copy(), fmax=1e-4)
        assert rb.converged and rb.steps == r1.steps
        assert np.allclose(rb.atoms.positions, r1.atoms.positions, atol=1e-10)
        assert np.allclose(rb.atoms.cell.array, r1.atoms.cell.array, atol=1e-10)


@pytest.mark.parametrize("cell", [UnitCell(), StrainCell()])
def test_domains_not_implemented(cell):
    with pytest.raises(NotImplementedError, match="single-device"):
        Relaxation(LJModel(), cell=cell, domains="auto").run(strained())


@pytest.mark.parametrize("cell", [UnitCell(), StrainCell(), FrechetCell()])
def test_needs_full_periodicity(cell):
    a = strained()
    a.pbc = (True, True, False)
    with pytest.raises(ValueError, match="periodic"):
        Relaxation(LJModel(), cell=cell).run(a)


# ---------------------------------------------------------------- the objects

OBJECTS = [UnitCell(), UnitCell(pressure=0.01, mask=[1, 1, 1, 0, 0, 0], cell_factor=8.0),
           UnitCell(constant_volume=True), StrainCell(hydrostatic_strain=True), StrainCell(pressure=-0.002),
           FrechetCell(), FrechetCell(cell_factor=2.5, constant_volume=True)]


@pytest.mark.parametrize("obj", OBJECTS, ids=repr)
def test_round_trip_and_repr(obj):
    assert CellFilter.from_dict(obj.to_dict()) == obj
    assert eval(repr(obj)) == obj
    assert obj != NoCell() and FrechetCell() != ExpCell()


@pytest.mark.parametrize("make", [
    lambda: UnitCell(pressure="x"), lambda: UnitCell(pressure=float("inf")), lambda: StrainCell(mask=[1, 0, 0]),
    lambda: StrainCell(mask=[0] * 6), lambda: UnitCell(hydrostatic_strain=True, constant_volume=True),
    lambda: UnitCell(constant_volume="yes"), lambda: UnitCell(cell_factor=0), lambda: StrainCell(cell_factor=-1.0),
    lambda: FrechetCell(cell_factor=float("nan")), lambda: FrechetCell(cell_factor=True),
    lambda: UnitCell(mask=[[1, 1, 0], [0, 1, 0], [0, 0, 1]]), lambda: CellFilter.from_dict({"type": "Nope"}),
    lambda: UnitCell(mask=[0, 0, 0, 1, 1, 1], constant_volume=True),
    lambda: StrainCell(mask=[0, 0, 0, 0, 0, 1], constant_volume=True)])
def test_invalid_arguments(make):
    with pytest.raises(ValueError):
        make()
