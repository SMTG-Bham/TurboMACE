"""The ``domains=`` run orchestration (relaxation, MD, constraints, set-up) on the CPU, without CUDA.

A one-process gloo group stands in for the job, so :func:`turbomace.domain_decomposition.execution.setup`,
:class:`~turbomace.domain_decomposition.comm.Comm` and the drivers' reductions run as they do on a cluster. Only the
:class:`DomainSystem` (whose halo exchange and evaluation are CUDA kernels) is replaced by :class:`_PairDomain`, which
evaluates the CPU Lennard-Jones stand-in on the whole periodic structure and holds its atoms in a shuffled order, and
every migration reverses the atoms' order, so the drivers' gathers by atom id and the optimiser and thermostat state
that travels with the atoms are exercised. Each run is checked against the single-device driver on the same potential.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.build import bulk

from support.relax_helpers import RC, LJModel
from turbomace.constraints import FixAtoms, FixBondLengths, FixSymmetry, Hookean
from turbomace.domain_decomposition.grid import Grid
from turbomace.domain_decomposition.system import DistributedAtoms
from turbomace.neighbors import batched_neighbor_list
from turbomace.relax import (BFGS, FIRE, LBFGS, BFGSLineSearch, ExpCell, FrechetCell, LBFGSLineSearch, NoCell,
                             Relaxation, StrainCell, UnitCell)

ATOM_FIELDS = ("ids", "positions", "numbers", "masses", "image", "velocities")
SKIN = 0.05  # rebuilds (and migrations) every few steps


class _PairDomain:
    """``DomainSystem`` stand-in for one rank: the model on all atoms of the periodic structure (no ghosts). Its atoms
    are held in a shuffled order; ``builds`` and ``rebalances`` count the calls."""

    def __init__(self, model, atoms, comm, skin=0.0, halo_buffer_mb=256.0, features=None, polar=None, charge=None):
        self.tm, self.atoms, self.comm = model, atoms, comm
        self.grid, self.skin = atoms.grid, float(skin)
        self.features, self.polar = features, polar
        self.send_rank, self.recv_rank, _ = self.grid.neighbours(comm.rank)
        perm = torch.randperm(len(atoms), generator=torch.Generator().manual_seed(11))
        for name in ATOM_FIELDS:
            if getattr(atoms, name) is not None:
                setattr(atoms, name, getattr(atoms, name)[perm].clone())
        atoms.extra = {k: v[perm].clone() for k, v in atoms.extra.items()}
        self.stats, self.builds, self.rebalances, self.version = {}, 0, 0, None

    def build(self):
        from turbomace.domain_decomposition.driver import check_ids

        if self.version is None and getattr(self.atoms, "restored", False):
            check_ids(self.atoms, self.comm)
            self.atoms.restored = False
        self.atoms.wrap()
        self.builds += 1
        self.version = self.builds

    def update_ghosts(self):
        pass

    def reset_timing(self):
        pass

    def imbalance(self):
        return {"time": 2.0, "edges": 1.0}

    def rebalance(self, by="auto", extra=None):
        self.rebalances += 1
        return self.grid.cuts if extra is None else (self.grid.cuts, extra)

    def set_cell(self, cell):
        self.grid.set_cell(cell)

    def compute(self, forces=True, stress=True):
        at = self.atoms
        cell = torch.as_tensor(self.grid.cell, dtype=torch.float64)[None]
        system = torch.zeros(len(at), dtype=torch.int64)
        snd, rcv, _, sh = batched_neighbor_list(at.positions, cell, torch.ones((1, 3), dtype=torch.bool),
                                                self.tm.r_max, system, 1)
        species = torch.as_tensor(self.tm.species_of(at.numbers.numpy()))
        res = self.tm.compute_torch(at.positions, species, system.to(torch.int32), snd, rcv,
                                    sh.to(torch.float64) @ cell[0], 1, forces=forces, virial=stress)
        out = {"energy": float(res["energy"][0]), "forces": res["forces"]}
        if stress:
            out["stress"] = res["dE_dstrain"][0] / abs(float(np.linalg.det(self.grid.cell)))
        return out


@pytest.fixture(scope="module")
def _gloo():
    import torch.distributed as dist

    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    if created and dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture
def one_rank(_gloo, monkeypatch):
    """``setup`` on a one-rank job with the CPU as its device, the model as given and :class:`_PairDomain`s (the list
    returned collects them); every migration reverses the order of the atoms and of the state moving with them."""
    import turbomace.domain_decomposition.driver as driver
    import turbomace.domain_decomposition.execution as execution
    import turbomace.domain_decomposition.md as domain_md

    domains = []

    def domain(*args, **kwargs):
        domains.append(_PairDomain(*args, **kwargs))
        return domains[-1]

    migrate = driver._migrate

    def reversing(dom, extra=None):
        moved = migrate(dom, extra)
        at = dom.atoms
        for name in ATOM_FIELDS:
            if getattr(at, name) is not None:
                setattr(at, name, getattr(at, name).flip(0).clone())
        at.extra = {k: v.flip(0).clone() for k, v in at.extra.items()}
        return {k: v.flip(0).clone() for k, v in moved.items()}

    monkeypatch.setattr(execution, "_device", lambda model=None: torch.device("cpu"))
    monkeypatch.setattr(execution, "_model", lambda model, dev, precision="fp64", **kw: model)
    monkeypatch.setattr(driver, "DomainSystem", domain)
    monkeypatch.setattr(driver, "_migrate", reversing)
    monkeypatch.setattr(domain_md, "_migrate", reversing)
    return domains


def _argon(reps=(2, 1, 1), seed=0, strain=0.02, rattle=0.08):
    at = bulk("Ar", "fcc", a=5.3, cubic=True) * reps
    rng = np.random.default_rng(seed)
    if rattle:
        at.rattle(rattle, seed=seed)
    at.set_cell(at.cell.array @ (np.eye(3) + strain * rng.normal(size=(3, 3))), scale_atoms=True)
    return at


def _distributed(at, skin=SKIN):
    return DistributedAtoms.from_replicated(at, Grid(at.cell.array, 1, RC + skin), 0, "cpu")


# -------------------------------------------------------------------------------------------------------- relaxation


def _same_relaxation(got, ref, atol=1e-9):
    assert (got.steps, got.converged, got.failed) == (ref.steps, ref.converged, ref.failed)
    assert got.energy == pytest.approx(ref.energy, abs=atol)
    np.testing.assert_allclose(got.atoms.positions, ref.atoms.positions, rtol=0, atol=atol)
    np.testing.assert_allclose(got.atoms.cell.array, ref.atoms.cell.array, rtol=0, atol=atol)
    np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=atol)


@pytest.mark.parametrize("cell", [NoCell(), ExpCell(), FrechetCell(cell_factor=2.0), UnitCell(), StrainCell()],
                         ids=lambda c: type(c).__name__)
@pytest.mark.parametrize("optimizer", [FIRE(), LBFGS(), BFGS(), LBFGSLineSearch(), BFGSLineSearch()],
                         ids=lambda o: type(o).__name__)
def test_relaxation_over_domains_matches_one_device(one_rank, optimizer, cell):
    """Every cell filter with the per-rank (FIRE, L-BFGS) and the gathered dense (BFGS) optimisers, through
    migrations that reorder the atoms and their optimiser rows; 12 steps also stop some line searches mid-line
    (the retreat to the best point)."""
    at = _argon()
    ref = Relaxation(LJModel(), optimizer=optimizer, cell=cell).run(at, steps=12, fmax=1e-3)
    got, stats = Relaxation(LJModel(), optimizer=optimizer, cell=cell, domains="auto", skin=SKIN).run(
        at, steps=12, fmax=1e-3, return_stats=True)
    _same_relaxation(got, ref)
    if cell.variable_cell:
        np.testing.assert_allclose(got.atoms.get_stress(), ref.atoms.get_stress(), rtol=0, atol=1e-10)
    assert stats.rebuilds == one_rank[0].builds > 1 and stats.steps == got.steps
    assert got.domain is one_rank[0]


def test_domain_fire_pack_switch(one_rank, monkeypatch):
    cell = ExpCell(max_strain=0.002)
    opt = FIRE(dt=0.3)
    launch = Relaxation(LJModel(), optimizer=opt, cell=cell, domains="auto", skin=SKIN)
    monkeypatch.setenv("TM_FIRE_PACKED", "0")
    direct = launch.run(_argon(), steps=30, fmax=1e-5)
    monkeypatch.setenv("TM_FIRE_PACKED", "1")
    packed = launch.run(_argon(), steps=30, fmax=1e-5)
    _same_relaxation(packed, direct)
    assert not opt._packed


def test_relaxation_of_distributed_atoms(one_rank):
    """A ``DistributedAtoms`` input: the result is assembled from the gathered numbers and positions; ``balance``
    rebalances once before the first step; ``gather=False`` returns no structure."""
    at = _argon()
    ref = Relaxation(LJModel(), optimizer=LBFGS(), cell=ExpCell()).run(at, steps=10, fmax=1e-3)
    got = Relaxation(LJModel(), optimizer=LBFGS(), cell=ExpCell(), domains="auto", skin=SKIN, balance=True).run(
        _distributed(at), steps=10, fmax=1e-3)
    _same_relaxation(got, ref)
    np.testing.assert_array_equal(got.atoms.numbers, at.numbers)
    assert got.atoms.pbc.all() and one_rank[0].rebalances == 1
    bare = Relaxation(LJModel(), optimizer=LBFGS(), cell=ExpCell(), domains="auto", skin=SKIN, gather=False).run(
        _distributed(at), steps=10, fmax=1e-3)
    assert bare.atoms is None and bare.energy == pytest.approx(ref.energy, abs=1e-9)


@pytest.mark.parametrize("cell", [ExpCell(pressure=-0.05), UnitCell(pressure=-0.05)], ids=lambda c: type(c).__name__)
def test_relaxation_over_domains_stops_a_runaway_cell(one_rank, cell):
    """A pressure that pulls the cell apart: the step that would take the volume out of range fails the structure,
    as on one device."""
    at = _argon()
    ref = Relaxation(LJModel(), optimizer=FIRE(), cell=cell).run(at, steps=200)
    got = Relaxation(LJModel(), optimizer=FIRE(), cell=cell, domains="auto", skin=SKIN).run(at, steps=200)
    assert ref.failed and got.failed and not got.converged and got.steps == ref.steps
    assert np.isnan(got.energy)
    np.testing.assert_array_equal(got.atoms.positions, at.positions)


def test_relaxation_over_domains_fails_when_the_domains_reject_the_cell(one_rank, monkeypatch):
    """A cell the domains cannot follow (a slab thinner than the halo on a larger grid) fails the structure."""

    def reject(self, cell):
        raise ValueError("the cell shrank until a domain is thinner than the halo")

    monkeypatch.setattr(_PairDomain, "set_cell", reject)
    got = Relaxation(LJModel(), optimizer=FIRE(), cell=ExpCell(), domains="auto", skin=SKIN).run(_argon(), steps=5)
    assert got.failed and got.steps == 1 and np.isnan(got.energy)


def test_relaxation_over_domains_refusals(one_rank, monkeypatch):
    at = _argon()

    class Pinned(NoCell):
        supports_domains = False

    with pytest.raises(NotImplementedError, match="does not run the cell filter"):
        Relaxation(LJModel(), cell=Pinned(), domains="auto").run(at)
    with pytest.raises(ValueError, match="positive skin"):
        Relaxation(LJModel(), domains="auto", skin=0.0).run(at)
    monkeypatch.setattr("turbomace.relax.driver.BFGS_BUDGET", 8 * 24**2)
    with pytest.raises(ValueError, match="BFGS over 8 atoms needs a 33-row dense inverse Hessian"):
        Relaxation(LJModel(), optimizer=BFGS(), cell=ExpCell(), domains="auto").run(at)
    Relaxation(LJModel(), optimizer=BFGS(), cell=NoCell(), domains="auto").run(at, steps=1)  # 24 rows fit


# ------------------------------------------------------------------------------------------------------- constraints


def _symmetric_argon():
    at = bulk("Ar", "fcc", a=5.3, cubic=True) * (2, 1, 1)
    at.set_cell(np.diag([10.9, 5.2, 5.35]), scale_atoms=True)
    at.positions += np.random.default_rng(2).normal(scale=1e-3, size=at.positions.shape)
    return at


CONSTRAINED = {
    "fixatoms": (_argon, NoCell(), LBFGS(), lambda: [FixAtoms([0, 5])]),
    "bonds": (_argon, NoCell(), FIRE(), lambda: [FixBondLengths([(0, 1), (2, 6)]), FixAtoms([3])]),
    "fixatoms-cell": (_argon, ExpCell(), BFGS(), lambda: [FixAtoms([1])]),
    "symmetry-exp": (_symmetric_argon, FrechetCell(), LBFGS(), lambda: [FixSymmetry()]),
    "symmetry-unit": (_symmetric_argon, UnitCell(), FIRE(), lambda: [FixSymmetry()]),
    "symmetry-strain": (_symmetric_argon, StrainCell(), FIRE(), lambda: [FixSymmetry()]),
}


@pytest.mark.parametrize("case", CONSTRAINED)
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_constrained_relaxation_over_domains_matches_one_device(one_rank, monkeypatch, case, sparse):
    """Constraint fields gathered by atom id (``TM_DD_CONS_SPARSE=1``: only the constrained atoms' rows) give the
    single-device relaxation; FixSymmetry also symmetrises the cell rows of both cell parametrisations."""
    monkeypatch.setenv("TM_DD_CONS_SPARSE", "1" if sparse else "0")
    make, cell, optimizer, constraints = CONSTRAINED[case]
    at = make()
    got = Relaxation(LJModel(), optimizer=optimizer, cell=cell, constraints=constraints(), domains="auto",
                     skin=SKIN).run(at, steps=15, fmax=1e-3)
    if case.startswith("symmetry"):
        assert got.symmetry_kept is True and got.steps > 1
    if case == "fixatoms":
        np.testing.assert_array_equal(got.atoms.positions[[0, 5]], at.positions[[0, 5]])
    ref = Relaxation(LJModel(), optimizer=optimizer, cell=cell, constraints=constraints()).run(at, steps=15, fmax=1e-3)
    _same_relaxation(got, ref)


def test_constrained_relaxation_of_distributed_atoms(one_rank):
    """Explicit constraints with a ``DistributedAtoms`` input bind to the structure gathered from the ranks."""
    at = _argon()
    kw = dict(optimizer=LBFGS(), cell=NoCell(), constraints=[FixAtoms([2, 4])])
    ref = Relaxation(LJModel(), **kw).run(at, steps=10, fmax=1e-3)
    got = Relaxation(LJModel(), domains="auto", skin=SKIN, **kw).run(_distributed(at), steps=10, fmax=1e-3)
    _same_relaxation(got, ref)
    np.testing.assert_allclose(got.atoms.positions[[2, 4]], at.positions[[2, 4]], rtol=0, atol=1e-12)


def test_domain_constraints_refusals():
    from turbomace.domain_decomposition.constraints import domain_constraints

    at = _argon()
    assert domain_constraints(None, None, "relax") == ([], False)
    assert domain_constraints([], at, "md") == ([], False)
    with pytest.raises(ValueError, match="constraints with domains= need the structure"):
        domain_constraints([FixAtoms([0])], None, "relax")
    with pytest.raises(NotImplementedError, match="Hookean with a variable cell and domains="):
        domain_constraints([Hookean(0, 1, k=1.0)], at, "relax", variable_cell=True)
    with pytest.raises(NotImplementedError, match="FixBondLengths in a variable-cell relaxation with domains="):
        domain_constraints([FixBondLengths([(0, 1)])], at, "relax", variable_cell=True)
    bound, has = domain_constraints([FixBondLengths([(0, 1)])], at, "md", variable_cell=True)
    assert has and type(bound[0][0]) is FixBondLengths


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["unwrapped", "wrapped"])
def test_domain_constraints_match_batch_constraints(_gloo, sparse, wrapped):
    """Every operation of ``DomainConstraints`` on one rank's shuffled atoms against ``BatchConstraints`` on the
    whole structure (wrapped: the positions passed are wrapped into the cell and unwrapped with the image counts)."""
    from turbomace.constraints import BatchConstraints, bind_all
    from turbomace.domain_decomposition.comm import Comm
    from turbomace.domain_decomposition.constraints import DomainConstraints

    at = _argon()
    at.positions[1] += at.cell[0] * 1.3  # an atom outside the cell: wrapped with a nonzero image count
    n = len(at)
    bound = bind_all([[FixBondLengths([(0, 1), (2, 3)]), FixAtoms([5])]], [at], "md")[0]
    da = _distributed(at)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    for name in ("ids", "positions", "numbers", "masses", "image"):
        setattr(da, name, getattr(da, name)[perm].clone())
    assert bool((da.image != 0).any())
    dc = DomainConstraints(bound, da, n, Comm(), unit_weights=False, wrapped=wrapped, sparse=sparse)
    assert (dc.cidx is not None) is sparse and dc.has_bonds and not dc.has_cell
    mass = torch.as_tensor(at.get_masses(), dtype=torch.float64)
    full = BatchConstraints([bound], [0], 1, torch.device("cpu"), 1.0 / mass, mass)
    cell = torch.as_tensor(at.cell.array, dtype=torch.float64)
    batch = SimpleNamespace(system=torch.zeros(n, dtype=torch.int64), S=1, cell=cell[None])
    rng = np.random.default_rng(4)
    x_full = torch.as_tensor(at.positions, dtype=torch.float64)
    x_mine = da.positions.clone() if wrapped else x_full[da.ids].clone()
    ids = da.ids

    f = torch.as_tensor(rng.normal(size=(n, 3)))
    f_mine, e_mine = f[ids].clone(), torch.zeros(1, dtype=torch.float64)
    vir_mine, vir = torch.zeros(1, 3, 3, dtype=torch.float64), torch.zeros(1, 3, 3, dtype=torch.float64)
    e = dc.forces(batch, x_mine, f_mine, e_mine, virial=vir_mine)
    full.forces(batch, x_full, f, torch.zeros(1, dtype=torch.float64), virial=vir)
    torch.testing.assert_close(f_mine, f[ids], rtol=0, atol=1e-12)
    torch.testing.assert_close(vir_mine, vir, rtol=0, atol=1e-12)
    assert float(e) == float(e_mine) == 0.0

    u = torch.as_tensor(rng.normal(size=(n, 3)))
    u_mine = u[ids].clone()
    dc.project(SimpleNamespace(cell=cell), u_mine, x_mine)  # a 2-d cell is taken as the one structure's
    full.project(batch, u, x_full)
    torch.testing.assert_close(u_mine, u[ids], rtol=0, atol=1e-12)

    step = torch.as_tensor(rng.normal(scale=0.05, size=(n, 3)))
    new_full, new_mine = x_full + step, x_mine + step[ids]
    dc.adjust_positions(batch, x_mine.clone(), new_mine)
    full.adjust_positions(batch, x_full, new_full)
    shift = da.image.to(torch.float64) @ cell if wrapped else 0.0
    torch.testing.assert_close(new_mine + shift, new_full[ids], rtol=0, atol=1e-10)

    h, dt = 0.5, 1.0
    torch.testing.assert_close(dc.shake_virial(batch, x_mine, x_mine + step[ids], h, dt),
                               full.shake_virial(batch, x_full, x_full + step, h, dt), rtol=0, atol=1e-10)
    g = torch.as_tensor(rng.normal(size=(1, 3, 3)))
    torch.testing.assert_close(dc.cell(batch, g), g)
    e3 = torch.eye(3, dtype=torch.float64)[None]
    assert bool(dc.axes_invariant(e3, torch.ones(1, 3, dtype=torch.bool)).all())


def test_constraint_structure_gathers_distributed_atoms(_gloo):
    from turbomace.domain_decomposition.comm import Comm
    from turbomace.domain_decomposition.constraints import constraint_structure

    at = _argon()
    at.set_masses(np.linspace(30.0, 50.0, len(at)))
    at.positions[3] -= at.cell[2] * 1.2  # wrapped by the domains; gathered unwrapped
    da = _distributed(at)
    da.ids, da.positions, da.numbers, da.masses, da.image = (t.flip(0).clone() for t in (
        da.ids, da.positions, da.numbers, da.masses, da.image))
    comm = Comm()
    assert constraint_structure(None, None, da, len(at), comm) is None
    assert constraint_structure([FixAtoms([0])], at, da, len(at), comm) is at
    got = constraint_structure([FixAtoms([0])], None, da, len(at), comm)
    np.testing.assert_allclose(got.positions, at.positions, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(got.numbers, at.numbers)
    np.testing.assert_allclose(got.get_masses(), at.get_masses(), rtol=0, atol=0)
    np.testing.assert_allclose(got.cell.array, at.cell.array, rtol=0, atol=0)


# ------------------------------------------------------------------------------------------------ molecular dynamics


def _ensembles():
    from turbomace.md import (GLE, MTK, NPT, NVE, NVT, AdaptiveQTB, BerendsenBarostat, Bussi, CRescale,
                               Langevin, NoseHooverChain)

    return {
        "nve": NVE(),
        "langevin": NVT(Langevin(0.02)),
        "nhc": NVT(NoseHooverChain(50.0)),
        "crescale": NPT(Bussi(30.0), CRescale(pressure=1.0, compressibility=0.05, tau=50.0)),
        "berendsen": NPT(Bussi(30.0), BerendsenBarostat(pressure=1.0, compressibility=0.05, tau=50.0)),
        "mtk": NPT(NoseHooverChain(50.0), MTK(pressure=1.0, tau=200.0)),
        "gle": NVT(GLE([[0.1, 0.05], [-0.05, 0.2]], np.diag([300.0, 400.0]), 300.0)),
        "adqtb": NVT(AdaptiveQTB()),
        "element_adqtb": NVT(AdaptiveQTB(segment=8, group_by="element")),
    }


MD_KW = dict(timestep=2.0, seed=3, log_interval=5, trajectory_interval=5)


def _md(ensemble, domains=True, **kw):
    from turbomace.md import MD

    if domains:
        kw = {"domains": "auto", "skin": SKIN, **kw}
    return MD(LJModel(), ensemble=ensemble, **{**MD_KW, **kw})


def _same_md(got, ref, atol=1e-10, stress=True):
    assert (got.steps, got.failed) == (ref.steps, ref.failed)
    assert got.log.dtype == ref.log.dtype and len(got.log) == len(ref.log)
    for name in ref.log.dtype.names:
        np.testing.assert_allclose(got.log[name], ref.log[name], rtol=1e-10, atol=atol, err_msg=name)
    assert got.energy == pytest.approx(ref.energy, abs=atol)
    np.testing.assert_allclose(got.atoms.positions, ref.atoms.positions, rtol=0, atol=atol)
    np.testing.assert_allclose(got.atoms.get_velocities(), ref.atoms.get_velocities(), rtol=0, atol=atol)
    np.testing.assert_allclose(got.atoms.cell.array, ref.atoms.cell.array, rtol=0, atol=atol)
    np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=atol)
    if stress:
        np.testing.assert_allclose(got.atoms.get_stress(), ref.atoms.get_stress(), rtol=0, atol=atol)
    if ref.trajectory is not None:
        np.testing.assert_array_equal(got.trajectory_steps, ref.trajectory_steps)
        np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=atol)


@pytest.mark.parametrize("name", list(_ensembles()))
def test_md_over_domains_matches_one_device(one_rank, name):
    """Thermostats, barostats (the cell moves with the domains) and per-atom bath state (GLE, adaptive QTB) through
    migrations that reorder the atoms; the log (with the stress), trajectory, callback and final state agree with the
    single-device run with counter-based noise. Rebalancing on the measured imbalance carries the per-atom state."""
    from turbomace.md import Ramp

    ensemble = _ensembles()[name]
    temperature = Ramp(200.0, 400.0) if name in ("langevin", "nhc", "crescale") else 300.0
    at = _argon((2, 2, 1))
    frames = []
    ref = _md(ensemble, domains=False, noise="hash", log_stress=True).run(at, steps=20, temperature=temperature)
    got, stats = _md(ensemble, log_stress=True, balance=1.5).run(at, steps=20, temperature=temperature,
                                                                   callback=frames.append, return_stats=True)
    _same_md(got, ref)
    assert [f.step for f in frames] == list(ref.log["step"]) and got.domain is one_rank[0]
    assert stats.rebuilds == one_rank[0].builds > 2 and one_rank[0].rebalances == stats.rebuilds
    assert stats.steps == 20 and stats.atom_steps == 20 * len(at)


@pytest.mark.parametrize("runaway", [True, False])
def test_rescaled_domain_endpoint_failure_keeps_the_committed_step(one_rank, monkeypatch, runaway):
    """A rejected final halo update cannot return the calculator from the preceding cell."""
    from contextlib import nullcontext
    import turbomace.domain_decomposition.md as domain_md

    refresh = domain_md._refresh
    calls = []

    def check(dom, st, rule, balance):
        calls.append(st.nstep)
        if len(calls) == 4:
            if runaway:
                raise domain_md.RunawayStep(50.)
            raise FloatingPointError("invalid final cell")
        return refresh(dom, st, rule, balance)

    monkeypatch.setattr(domain_md, "_refresh", check)
    atoms = _argon((2, 2, 1))
    warning = pytest.warns(UserWarning, match="final geometry at step 3") if runaway else nullcontext()
    with warning:
        result, stats = _md(_ensembles()["crescale"]).run(atoms, steps=3, temperature=300., return_stats=True)
    assert calls == [1, 2, 3, 3]
    assert result.failed and result.steps == stats.steps == 3
    assert np.isnan(result.energy) and result.atoms.calc is None
    assert stats.atom_steps == 3 * len(atoms)
    np.testing.assert_array_equal(result.log["step"], [0, 3])


def test_md_over_domains_with_velocities_and_distributed_atoms(one_rank):
    """Given velocities lose their centre-of-mass motion as on one device; a ``DistributedAtoms`` input gets the
    counter-based draw (centre of mass removed) and its result is assembled from the gathered numbers."""
    from turbomace.md import NVT, Langevin

    at = _argon((2, 2, 1))
    at.set_velocities(np.random.default_rng(1).normal(scale=0.01, size=(len(at), 3)) + [0.003, 0.0, -0.002])
    ref = _md(NVT(Langevin(0.02)), domains=False, noise="hash").run(at, steps=10)
    _same_md(_md(NVT(Langevin(0.02))).run(at, steps=10), ref)

    da = _distributed(at)
    da.velocities = None
    got = _md(NVT(Langevin(0.02))).run(da, steps=10)
    np.testing.assert_array_equal(got.atoms.numbers, at.numbers)
    p = (at.get_masses()[:, None] * got.atoms.get_velocities()).sum(0)
    np.testing.assert_allclose(p, 0.0, atol=1e-12)
    assert got.atoms.pbc.all() and not got.failed and got.steps == 10


def test_md_over_domains_writes_rank_trajectories_without_gathering(one_rank, tmp_path):
    from turbomace.domain_decomposition.traj import read_frames
    from turbomace.md import NVE

    at = _argon((2, 2, 1))
    ref = _md(NVE(), domains=False).run(at, steps=10)
    got = _md(NVE(), gather=False).run(at, steps=10, trajectory_dir=str(tmp_path))
    assert got.atoms is None and got.trajectory is None and got.energy == pytest.approx(ref.energy, abs=1e-10)
    frames = list(read_frames(str(tmp_path)))  # (and step 0, which the gathered trajectory leaves out)
    assert [f[0] for f in frames] == [0, 5, 10] and list(ref.trajectory_steps) == [5, 10]
    np.testing.assert_allclose(frames[0][1], at.positions, rtol=0, atol=1e-5)  # fp32 files
    np.testing.assert_allclose(np.stack([f[1] for f in frames[1:]]), ref.trajectory, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="with gather=False pass trajectory_dir"):
        _md(NVE(), gather=False).run(at, steps=2)


@pytest.mark.parametrize("name", ["nhc", "gle"])
def test_md_over_domains_resumes_from_its_checkpoint(one_rank, tmp_path, name):
    """A run stopped at step 8 and called again continues from its checkpoint (atoms, velocities, the thermostat's
    per-system or per-atom state) to the unbroken run's trajectory; the trajectory files are cut at the checkpoint."""
    from turbomace.domain_decomposition.traj import read_frames
    from turbomace.md import checkpoint_ensemble

    ensemble = _ensembles()[name]
    at = _argon((2, 2, 1))
    whole = _md(ensemble).run(at, steps=12, checkpoint_dir=str(tmp_path / "whole"), checkpoint_interval=4)
    part = _md(ensemble).run(at, steps=8, checkpoint_dir=str(tmp_path / "part"), checkpoint_interval=4,
                             trajectory_dir=str(tmp_path / "traj"))
    assert part.steps == 8 and sorted(os.listdir(tmp_path / "part")) == ["latest", "step0000000008"]
    saved = json.loads((tmp_path / "part" / "step0000000008" / "ensemble.json").read_text())
    assert saved["ensemble"] == ensemble.to_dict() and saved["temperature"] is not None
    assert checkpoint_ensemble(str(tmp_path / "part")).to_dict() == ensemble.to_dict()
    resumed = _md(ensemble).run(at, steps=12, checkpoint_dir=str(tmp_path / "part"), checkpoint_interval=4,
                                trajectory_dir=str(tmp_path / "traj"))
    assert resumed.steps == 12 and list(resumed.log["step"]) == [10, 12]
    np.testing.assert_allclose(resumed.atoms.positions, whole.atoms.positions, rtol=0, atol=1e-10)
    np.testing.assert_allclose(resumed.atoms.get_velocities(), whole.atoms.get_velocities(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(resumed.log["conserved"], whole.log["conserved"][-2:], rtol=0, atol=1e-10)
    frames = list(read_frames(str(tmp_path / "traj")))
    assert [f[0] for f in frames] == [0, 5, 10]
    np.testing.assert_allclose(frames[-1][1], whole.trajectory[-1], rtol=0, atol=1e-5)
    assert sorted(os.listdir(tmp_path / "part")) == ["latest", "step0000000012"]


def test_md_over_domains_resume_checks(one_rank, tmp_path):
    """Resuming with another ensemble warns and starts its state afresh; another moving temperature ramp is refused;
    a checkpoint whose per-atom state has the wrong shape is refused."""
    from turbomace._warn import TurboMACEWarning
    from turbomace.md import NVT, Langevin, Ramp

    gle = _ensembles()["gle"]
    at = _argon((2, 2, 1))
    run = str(tmp_path / "run")
    _md(gle).run(at, steps=4, checkpoint_dir=run)
    with pytest.warns(TurboMACEWarning, match="resuming .*saved with"):
        other = _md(NVT(Langevin(0.02))).run(at, steps=6, checkpoint_dir=run)
    assert other.steps == 6 and not other.failed
    with pytest.raises(ValueError, match="temperature"):
        _md(NVT(Langevin(0.02))).run(at, steps=8, checkpoint_dir=run, temperature=Ramp(100.0, 500.0))
    bad = str(tmp_path / "bad")
    _md(gle).run(at, steps=4, checkpoint_dir=bad)
    part = os.path.join(bad, "step0000000004", "rank000000")
    aux = np.load(os.path.join(part, "x_0.aux.npy"))
    np.save(os.path.join(part, "x_0.aux.npy"), np.concatenate([aux, aux], axis=1))
    with pytest.raises(ValueError, match="per-atom state 'aux' has shape"):
        _md(gle).run(at, steps=6, checkpoint_dir=bad)
    # distributed atoms resume too (the structure comes from the checkpoint either way)
    dist_run = str(tmp_path / "distributed")
    _md(gle).run(_distributed(at), steps=4, checkpoint_dir=dist_run)
    resumed = _md(gle).run(_distributed(at), steps=6, checkpoint_dir=dist_run)
    assert resumed.steps == 6 and list(resumed.log["step"]) == [5, 6]


def test_md_over_domains_fails_like_one_device(one_rank):
    """A non-finite energy at the start or later, an atom that runs away and non-finite velocities of a distributed
    input each finish the structure as failed."""
    from turbomace.md import MD, NVE

    class Breaking(LJModel):
        """Non-finite energies from the fourth evaluation on."""

        def compute_torch(self, *args, **kwargs):
            out = super().compute_torch(*args, **kwargs)
            if self.calls > 3:
                out["energy"] = out["energy"] * float("nan")
            return out

    at = _argon((2, 2, 1))
    nan = MD(LJModel(nan_element=18), ensemble=NVE(), domains="auto", skin=SKIN).run(at, steps=5)
    assert nan.failed and nan.steps == 0 and np.isnan(nan.energy)
    np.testing.assert_array_equal(nan.atoms.positions, at.positions)
    later = MD(Breaking(), ensemble=NVE(), domains="auto", skin=SKIN).run(at, steps=5)
    # step 3 is the first with a non-finite energy: the last completed step is 2 (one device reports 3)
    assert later.failed and later.steps == 2 and np.isnan(later.energy) and list(later.log["step"]) == [0]

    fast = at.copy()
    fast.set_velocities(np.where(np.arange(len(at))[:, None] == 3, 80.0, 0.0) * [1.0, 0.0, 0.0])
    with pytest.warns(UserWarning, match="blew up"):
        ref = _md(NVE(), domains=False, fix_com=False).run(fast, steps=5)
    with pytest.warns(UserWarning, match="blew up at step 1"):
        got = _md(NVE(), fix_com=False).run(fast, steps=5)
    assert got.failed and ref.failed and got.steps == ref.steps == 0

    da = _distributed(at)
    da.velocities = torch.full((len(at), 3), float("inf"), dtype=torch.float64)
    bad = _md(NVE(), fix_com=False).run(da, steps=5)
    assert bad.failed and bad.steps == 0 and bad.atoms is not None


@pytest.mark.parametrize("name", ["mtk", "crescale"])
def test_md_over_domains_fails_when_the_domains_reject_the_cell(one_rank, monkeypatch, name):
    """MTK moves the cell before the force call, CRescale after it: either way a cell the domains cannot follow ends
    the run as failed with a warning."""

    def reject(self, cell):
        raise ValueError("the cell shrank until a domain is thinner than the halo")

    monkeypatch.setattr(_PairDomain, "set_cell", reject)
    with pytest.warns(UserWarning, match="the cell at step 1 cannot be run over the domains"):
        got = _md(_ensembles()[name]).run(_argon((2, 2, 1)), steps=5)
    assert got.failed and got.steps == 0 and np.isnan(got.energy)


def _rigid():
    return [FixAtoms([0, 9]), FixBondLengths([(1, 2), (5, 6)])]


@pytest.mark.parametrize("name", ["langevin", "mtk"])
def test_md_over_domains_constraints_match_one_device(one_rank, name):
    """Fixed atoms and rigid bonds in NVT and NpT: the bond constraints' virial reaches the barostat (the cell
    follows the single-device run)."""
    ensemble = _ensembles()[name]
    at = _argon((2, 2, 1))
    ref = _md(ensemble, domains=False, noise="hash", constraints=_rigid()).run(at, steps=12)
    got = _md(ensemble, constraints=_rigid()).run(at, steps=12)
    _same_md(got, ref, stress=name == "langevin")  # NpT: test_md_over_domains_final_stress_with_rigid_bonds
    assert got.atoms.get_distance(1, 2, mic=True) == pytest.approx(at.get_distance(1, 2, mic=True), abs=1e-8)
    if name == "langevin":
        np.testing.assert_array_equal(got.atoms.positions[[0, 9]], at.positions[[0, 9]])


def test_md_over_domains_final_stress_with_rigid_bonds(one_rank):
    ensemble = _ensembles()["mtk"]  # moves the cell before the force call: the same volume in both paths
    at = _argon((2, 2, 1))
    ref = _md(ensemble, domains=False, noise="hash", constraints=_rigid()).run(at, steps=12)
    got = _md(ensemble, constraints=_rigid()).run(at, steps=12)
    np.testing.assert_allclose(got.atoms.get_stress(), ref.atoms.get_stress(), rtol=1e-8, atol=1e-12)


def test_md_over_domains_refusals(one_rank):
    from turbomace.md import NVE, NVT, Langevin

    at = _argon()
    with pytest.raises(ValueError, match="noise='hash'"):
        _md(NVT(Langevin(0.02)), noise="torch").run(at, steps=1)
    with pytest.raises(ValueError, match="positive skin"):
        _md(NVE(), skin=0.0).run(at, steps=1)
    for interval in (-1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="checkpoint_interval must be a nonnegative integer"):
            _md(NVE()).run(at, steps=1, checkpoint_interval=interval)
    with pytest.raises(ValueError, match="max_atoms / max_systems are batch limits"):
        _md(NVE(), max_atoms=100).run(at, steps=1)
    with pytest.raises(ValueError, match="balance must be a threshold >= 1"):
        _md(NVE(), balance=0.5).run(at, steps=1)
    with pytest.raises(ValueError, match="give one temperature"):
        _md(NVE()).run(at, steps=1, temperature=[300.0, 400.0])
    one = _md(NVT(Langevin(0.02))).run(at, steps=2, temperature=np.array([350.0]))
    assert one.log["target_temperature"][0] == pytest.approx(350.0)


def test_run_md_over_a_domain_system(one_rank, tmp_path):
    """The lower-level loop: NVE with given velocities follows the single-device run (no centre-of-mass removal),
    writing per-rank trajectories with velocities, checkpoints and rebalancing at rebuilds."""
    from turbomace.domain_decomposition.comm import Comm
    from turbomace.domain_decomposition.execution import unwrapped
    from turbomace.domain_decomposition.md import run_md
    from turbomace.domain_decomposition.traj import read_frames
    from turbomace.md import MD, NVE

    at = _argon((2, 2, 1))
    at.set_velocities(np.random.default_rng(5).normal(scale=0.01, size=(len(at), 3)))
    ref = MD(LJModel(), ensemble=NVE(), timestep=2.0, fix_com=False, log_interval=2, trajectory_interval=2).run(
        at, steps=6)
    dom = _PairDomain(LJModel(), _distributed(at), Comm(), skin=SKIN)
    rows = []
    log = run_md(dom, 6, timestep=2.0, log_interval=2, callback=lambda *row: rows.append(row),
                 checkpoint_dir=str(tmp_path / "ck"), checkpoint_interval=4, trajectory=str(tmp_path / "traj"),
                 trajectory_interval=2, trajectory_velocities=True, trajectory_precision="fp64", balance=1.5)
    assert rows == log and [r[0] for r in log] == [2, 4, 6]
    np.testing.assert_allclose([r[1] for r in log], ref.log["energy"][1:], rtol=0, atol=1e-10)
    np.testing.assert_allclose([r[2] for r in log], ref.log["kinetic"][1:], rtol=0, atol=1e-10)
    order = torch.argsort(dom.atoms.ids)
    np.testing.assert_allclose(unwrapped(dom.atoms)[order], ref.atoms.positions, rtol=0, atol=1e-10)
    frames = list(read_frames(str(tmp_path / "traj")))
    assert [f[0] for f in frames] == [0, 2, 4, 6]
    np.testing.assert_allclose(np.stack([f[1] for f in frames[1:]]), ref.trajectory, rtol=0, atol=1e-10)
    np.testing.assert_allclose(frames[-1][2], ref.atoms.get_velocities(), rtol=0, atol=1e-10)
    assert sorted(os.listdir(tmp_path / "ck")) == ["latest", "step0000000006"]
    assert dom.stats["rebuilds"] > 0 and dom.stats["rebalances"] == dom.stats["rebuilds"]


def test_run_md_refusals_and_blowups(one_rank, tmp_path):
    from turbomace.domain_decomposition.comm import Comm
    from turbomace.domain_decomposition.md import run_md
    from turbomace.md import NVT, Bussi

    at = _argon((2, 2, 1))
    dom = _PairDomain(LJModel(), _distributed(at), Comm(), skin=SKIN)
    with pytest.raises(ValueError, match=r"run_md runs NVE\(\) or NVT\(Langevin"):
        run_md(dom, 1, ensemble=NVT(Bussi(10.0)))
    dom.skin = 0.0
    with pytest.raises(ValueError, match="skin > 0"):
        run_md(dom, 1)
    nan = _PairDomain(LJModel(nan_element=18), _distributed(at), Comm(), skin=SKIN)
    with pytest.raises(FloatingPointError, match="non-finite energy at MD step 1"):
        run_md(nan, 2)
    fast = _PairDomain(LJModel(), _distributed(at), Comm(), skin=SKIN)
    fast.atoms.velocities = torch.full((len(at), 3), float("inf"), dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="non-finite positions at MD step 1.*last checkpoint in .* is intact"):
        run_md(fast, 2, checkpoint_dir=str(tmp_path))
    runaway = _PairDomain(LJModel(), _distributed(at), Comm(), skin=SKIN)
    runaway.atoms.velocities = torch.zeros((len(at), 3), dtype=torch.float64)
    runaway.atoms.velocities[4, 0] = 80.0  # 15.7 A in a 2 fs step
    with pytest.raises(FloatingPointError, match=r"MD step 1: the simulation blew up \(an atom moved 15.7 A"):
        run_md(runaway, 2, timestep=2.0)


# ------------------------------------------------------------------------------------------------------------ set-up


def test_setup_refusals(one_rank):
    from turbomace.domain_decomposition.execution import setup

    at = _argon()

    def call(structures, need_velocities=False, **kw):
        return setup(structures, LJModel(), "auto", SKIN, 0, True, lambda: 0.02, 0, 1.0, need_velocities, **kw)

    with pytest.raises(ValueError, match="domains= runs one structure over many GPUs"):
        call([at, at.copy()])
    flat = at.copy()
    flat.pbc = [True, True, False]
    with pytest.raises(ValueError, match="periodic in all three directions"):
        call(flat)
    broken = at.copy()
    broken.positions[2, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite positions or cell"):
        call(broken)
    hot = at.copy()
    hot.set_velocities(np.full((len(at), 3), np.inf))
    with pytest.raises(ValueError, match="non-finite velocities"), np.errstate(invalid="ignore"):
        call(hot, need_velocities=True)
    thin = DistributedAtoms.from_replicated(at, Grid(at.cell.array, 1, RC), 0, "cpu")
    with pytest.raises(ValueError, match="the atoms' grid halo is below the model cutoff plus skin"):
        call(thin)
    tm, dev, comm, dom, at_in, n, single, step0 = call([at], need_velocities=True, constraints=[FixAtoms([0])])
    assert (dev.type, comm.size, n, single, step0) == ("cpu", 1, len(at), False, 0) and at_in is at
    assert dom.features is None and dom.polar is None
    # an anchoring constraint keeps the drawn velocities' centre-of-mass motion (as on one device)
    p = (dom.atoms.masses[:, None] * dom.atoms.velocities).sum(0)
    assert float(p.abs().max()) > 1e-6


def test_require_dist_and_device(monkeypatch):
    import torch.distributed as dist

    from turbomace.domain_decomposition import execution

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(ValueError, match="domains= needs a torch.distributed job"):
        execution._require_dist()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="domains= needs CUDA"):
        execution._device()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert execution._device() == torch.device("cuda", 3)
    # CPU ranks (#577): a CPU model, a configuration loading one on the CPU, or ranks started on the CPU
    cpu_model = SimpleNamespace(compute_torch=None, device="cpu")
    assert execution._device(cpu_model) == torch.device("cpu")
    assert execution._device(SimpleNamespace(_options={"device": "cpu"})) == torch.device("cpu")
    assert execution._device(SimpleNamespace(compute_torch=None, device="cuda:0")) == torch.device("cuda", 3)
    from turbomace.domain_decomposition import comm

    monkeypatch.setattr(comm, "_CPU_RANKS", True)
    assert execution._device() == torch.device("cpu")
    monkeypatch.setattr(comm, "_CPU_RANKS", False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "gloo")
    assert execution._device() == torch.device("cuda", 3)  # gloo with a visible GPU: still this process's GPU
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert execution._device() == torch.device("cpu")  # gloo without one: CPU ranks


def test_model_resolution(monkeypatch):
    from turbomace.domain_decomposition.execution import _model

    with pytest.raises(ValueError, match="needs the model on this rank's GPU"):
        _model(LJModel(), "cuda:0")
    cpu = SimpleNamespace(compute_torch=None, device="cpu", is_cuda=False)
    assert _model(cpu, "cpu") is cpu  # CPU ranks (#577)
    with pytest.raises(ValueError, match="CPU ranks need a CPU model"):
        _model(SimpleNamespace(compute_torch=None, device="cuda:0", is_cuda=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="does not run Metal models"):
        _model(SimpleNamespace(compute_torch=None, device="mps", is_metal=True), "cpu")
    gpu = LJModel()
    gpu.is_cuda = True
    assert _model(gpu, "cuda:0") is gpu
    seen = []
    monkeypatch.setattr("turbomace.model.as_model", lambda m, **kw: seen.append(("as_model", kw)) or m)
    monkeypatch.setattr("turbomace.model.load", lambda path, **kw: seen.append((path, kw)) or gpu)
    assert _model(gpu, "cuda:0", head="pbe") is gpu
    assert _model("pot.tmace", torch.device("cuda", 1), precision=None, radial="exact") is gpu
    assert seen == [("as_model", {"head": "pbe"}),
                    ("pot.tmace", {"device": "cuda:1", "precision": "fp64", "radial": "exact"})]


def test_grid_choice():
    from turbomace.domain_decomposition.execution import _grid

    cell = np.diag([30.0, 20.0, 20.0])
    with pytest.raises(ValueError, match="the grid has 2 domains but the job has 3 ranks"):
        _grid(Grid(cell, 2, 5.0), cell, 3, 5.0)
    with pytest.raises(ValueError, match=r"the grid's halo \(5.0 A\) is below the cutoff plus skin \(6.0 A\)"):
        _grid(Grid(cell, 2, 5.0), cell, 2, 6.0)
    with pytest.raises(ValueError, match=r"domains must be 'auto', \(px, py, pz\)"):
        _grid((2, 1), cell, 2, 5.0)
    given = Grid(cell, 2, 6.0)
    copy = _grid(given, cell, 2, 5.0)  # a copy: the run moves its cell and cut planes
    assert copy is not given and copy.dims == given.dims and copy.cutoff == 6.0
    assert _grid((3, 1, 1), cell, 3, 5.0).dims == (3, 1, 1)
    assert _grid(True, cell, 2, 5.0).P == _grid("auto", cell, 2, 5.0).P == 2


def test_resume_reads_the_latest_checkpoint_on_any_number_of_ranks(tmp_path):
    from turbomace.domain_decomposition.execution import _resume, read_checkpoint_ensemble, unwrapped, want_gather

    at = _argon((4, 1, 1))
    tm = SimpleNamespace(r_max=RC)
    assert _resume(str(tmp_path), SimpleNamespace(size=1, rank=0), tm, SKIN, "cpu") is None
    assert read_checkpoint_ensemble(str(tmp_path)) is None
    saved = Grid(at.cell.array, 2, RC + SKIN, dims=(2, 1, 1))
    for rank in range(2):
        DistributedAtoms.from_replicated(at, saved, rank, "cpu").save(str(tmp_path / "step0000000007"), 7)
    (tmp_path / "latest").write_text("step0000000007" + chr(10))
    assert read_checkpoint_ensemble(str(tmp_path)) is None  # no ensemble.json: not an MD checkpoint
    one, step = _resume(str(tmp_path), SimpleNamespace(size=1, rank=0), tm, SKIN, "cpu")  # another grid
    assert step == 7 and one.grid.dims == (1, 1, 1) and len(one) == len(at)
    order = torch.argsort(one.ids)
    np.testing.assert_allclose(unwrapped(one)[order], at.positions, rtol=0, atol=1e-12)
    half, _ = _resume(str(tmp_path), SimpleNamespace(size=2, rank=1), tm, SKIN, "cpu")  # the saved grid
    assert half.grid.dims == (2, 1, 1) and 0 < len(half) < len(at)
    with pytest.raises(ValueError, match="gather must be True, False or 'auto'"):
        want_gather("yes", 10)
    assert want_gather(False, 10) is False and want_gather("auto", 10) is True


def test_polar_and_embedding_inputs():
    from turbomace.domain_decomposition.execution import _embedding_features, _polar_inputs

    at = _argon()
    defaults = {"total_charge": 0.0, "total_spin": 1.0}
    assert _polar_inputs(SimpleNamespace(is_les=True), at) == defaults
    assert _polar_inputs(LJModel(), at) is None
    polar = SimpleNamespace(is_polar=True)
    assert _polar_inputs(polar, None) == defaults
    at.info.update(charge=1.0, spin=3.0)
    assert _polar_inputs(polar, at) == {"total_charge": 1.0, "total_spin": 3.0}
    at.info["external_field"] = [0.0, 0.0, 0.1]
    with pytest.raises(NotImplementedError, match="without an external field"):
        _polar_inputs(polar, at)
    # A MACEField model takes the structure's field on every rank; a DistributedAtoms input has no field. A model that
    # is both polar and field-bearing is treated as polar, so it still refuses a field.
    field = SimpleNamespace(is_field=True)
    assert _polar_inputs(field, None) == {**defaults, "external_field": [0.0, 0.0, 0.0]}
    assert _polar_inputs(field, at) == {"total_charge": 1.0, "total_spin": 3.0, "external_field": [0.0, 0.0, 0.1]}
    with pytest.raises(NotImplementedError, match="without an external field"):
        _polar_inputs(SimpleNamespace(is_polar=True, is_field=True), at)

    per_atom = SimpleNamespace(program=SimpleNamespace(meta={"embedding": {"features": [
        {"name": "magmom", "per": "atom"}, {"name": "total_charge", "per": "graph"}]}}))
    with pytest.raises(NotImplementedError, match=r"per-atom embedding features \(\['magmom'\]\)"):
        _embedding_features(per_atom, at)
    assert _embedding_features(LJModel(), None) is None
    assert _embedding_features(LJModel(), at) is None  # no joint embedding
