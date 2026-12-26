"""MonteCarloBarostat: isotropic Monte-Carlo volume moves inside turbomace.md.

* The acceptance rule against an exact result: an ideal gas (zero potential) of N atoms at pressure P samples
  ``p(V) ~ V^N exp(-P V/kT)``, a Gamma distribution of shape N + 1, so <V> = (N + 1) kT/P and Var V = (N + 1)(kT/P)^2.
  A wrong Jacobian (N instead of N + 1, or none) moves the mean by kT/P per missing unit (11% here).
* With position constraints (fixed atoms, a plane, the centre of mass) the same law with N replaced by the position
  degrees of freedom left over three; a stiff atom-pair spring is in the trial energy.
* Lennard-Jones argon: the same mean volume as stochastic cell rescaling (CRescale) at the same pressure.
* Bookkeeping: trial evaluations are energy-only (forces=False, virial=False), one per move; batch invariance with
  hash noise; validation and serialisation.
"""

import numpy as np
import pytest
from ase import Atoms, units

from support.exact_refs import gamma_law
from support.md_helpers import ARGON_NPT, IdealGasModel, argon_crescale
from support.relax_helpers import LJModel, thermal_argon
from support.devices import cuda_available, skip_unless_cuda
from turbomace.md import MD, NPT, CRescale, Langevin, MonteCarloBarostat, ensemble_from_dict


def md(structures, model, *, ensemble, temperature=300.0, timestep=1.0, steps=1000, log_interval=10, seed=0, skin=0.5,
       noise="auto", structure_ids=None, return_stats=False):
    """The tests' shorthand for ``MD(model, ...).run(structures, ...)``."""
    sim = MD(model, ensemble=ensemble, timestep=timestep, seed=seed, skin=skin, log_interval=log_interval, noise=noise)
    return sim.run(structures, steps=steps, temperature=temperature, structure_ids=structure_ids,
                   return_stats=return_stats)


class CountingLJ(LJModel):
    def __init__(self):
        super().__init__()
        self.flags = []

    def compute_torch(self, *args, forces=True, virial=True, **kw):
        self.flags.append((forces, virial))
        return super().compute_torch(*args, forces=forces, virial=virial, **kw)


def _gas(n=8, length=10.0, seed=0):
    rng = np.random.default_rng(seed)
    return Atoms("Ar" * n, positions=rng.uniform(0, length, size=(n, 3)), cell=np.eye(3) * length, pbc=True)


def test_ideal_gas_volume_follows_the_exact_distribution():
    n, temp, systems = 8, 300.0, 48
    kt = units.kB * temp
    p_ev = 9 * kt / 1000.0  # <V> = 1000 A^3
    baro = MonteCarloBarostat(pressure=p_ev / units.GPa, interval=1, max_dv=0.3, adapt=False)
    res = md([_gas(n, seed=s) for s in range(systems)], IdealGasModel(), ensemble=NPT(Langevin(0.05), baro),
             temperature=temp, timestep=1.0, steps=1500, log_interval=5, seed=3, noise="hash")
    vols = np.concatenate([r.log["volume"][50:] for r in res])  # after 250 steps
    mean, var = gamma_law(n + 1, kt, p_ev)
    assert not any(r.failed for r in res)
    assert abs(vols.mean() / mean - 1) < 0.02, (vols.mean(), mean)
    assert abs(vols.var() / var - 1) < 0.08, (vols.var(), var)


@pytest.mark.parametrize("name", ["fixed_atoms", "fixed_plane", "fixed_line", "fixed_components", "fixed_com"])
def test_ideal_gas_with_position_constraints_follows_the_constrained_distribution(name):
    """Position constraints hold in the reference frame of the cell under a volume move, so the volume of an ideal
    gas follows a Gamma law of shape (3 N - removed)/3 + 1 (not N + 1): three fixed atoms, one atom in a plane or on a
    line, two fixed components, a fixed centre of mass. A wrong exponent moves the mean by kT/P per missing unit
    (6-33% here). The constrained coordinates keep their fractional values."""
    from turbomace.constraints import FixAtoms, FixCartesian, FixCom, FixedLine, FixedPlane

    n, temp, systems = 8, 300.0, 48
    cons, removed = {"fixed_atoms": ([FixAtoms([0, 1, 2])], 9), "fixed_plane": ([FixedPlane([0], (0, 0, 1))], 1),
                     "fixed_line": ([FixedLine([0], (0, 0, 1))], 2),
                     "fixed_components": ([FixCartesian([0], (True, False, True))], 2),
                     "fixed_com": ([FixCom()], 3)}[name]
    shape = (3 * n - removed) / 3 + 1
    kt = units.kB * temp
    p_ev = shape * kt / 1000.0  # <V> = 1000 A^3
    baro = MonteCarloBarostat(pressure=p_ev / units.GPa, interval=1, max_dv=0.3, adapt=False)
    sim = MD(IdealGasModel(), ensemble=NPT(Langevin(0.05), baro), timestep=1.0, seed=3, skin=0.5, log_interval=5,
             noise="hash", constraints=cons)
    res = sim.run([_gas(n, seed=s) for s in range(systems)], steps=1500, temperature=temp)
    vols = np.concatenate([r.log["volume"][50:] for r in res])
    mean, var = gamma_law(shape, kt, p_ev)  # mean 1000 A^3
    assert not any(r.failed for r in res)
    assert abs(vols.mean() / mean - 1) < 0.02, (vols.mean(), mean)
    assert abs(vols.var() / var - 1) < 0.08, (vols.var(), var)
    # the constrained coordinates keep their fractional values (the cell stays cubic): fixed atoms all three, a plane
    # normal to z its z, a line along z its x and y, fixed components x and z
    held = {"fixed_atoms": (slice(0, 3), [0, 1, 2]), "fixed_plane": (slice(0, 1), [2]),
            "fixed_line": (slice(0, 1), [0, 1]), "fixed_components": (slice(0, 1), [0, 2])}.get(name)
    if held is not None:
        rows, axes = held
        for r, a in zip(res, [_gas(n, seed=s) for s in range(systems)]):
            s0 = a.positions[rows] @ np.linalg.inv(a.cell.array)
            s1 = r.atoms.positions[rows] @ np.linalg.inv(r.atoms.cell.array)
            d = (s1 - s0)[:, axes]
            assert np.abs(d - np.round(d)).max() < 1e-9  # equal up to a lattice vector (wrapping)


def _dimer_gas(n_dimers, n_free, length=10.0, bond=1.2, seed=0):
    """``n_dimers`` rigid dimers (atoms 2k, 2k+1, ``bond`` apart) and ``n_free`` single atoms in a cubic cell."""
    rng = np.random.default_rng(seed)
    pos = []
    for _ in range(n_dimers):
        c, v = rng.uniform(0, length, size=3), rng.normal(size=3)
        v *= bond / np.linalg.norm(v)
        pos += [c, c + v]
    pos += list(rng.uniform(0, length, size=(n_free, 3)))
    return Atoms("Ar" * (2 * n_dimers + n_free), positions=np.array(pos), cell=np.eye(3) * length, pbc=True)


@pytest.mark.parametrize("n_dimers,n_free", [(4, 0), (2, 4)], ids=["dimers", "dimers_and_atoms"])
def test_ideal_gas_of_rigid_molecules_scales_the_centres_of_mass(n_dimers, n_free):
    """A volume move scales the centre of mass of every bonded cluster and carries its atoms rigidly, so the
    volume of an ideal gas of rigid dimers follows a Gamma law of shape (clusters + free atoms) + 1 (not atoms + 1),
    and the bonds keep their lengths exactly (up to rounding). A wrong count moves the mean by kT/P per missing unit."""
    from turbomace.constraints import FixBondLengths

    systems, temp = 48, 300.0
    centres = n_dimers + n_free
    shape = centres + 1
    kt = units.kB * temp
    p_ev = shape * kt / 1000.0  # <V> = 1000 A^3
    baro = MonteCarloBarostat(pressure=p_ev / units.GPa, interval=1, max_dv=0.3, adapt=False)
    sim = MD(IdealGasModel(), ensemble=NPT(Langevin(0.05), baro), timestep=1.0, seed=3, skin=0.5, log_interval=5,
             noise="hash", constraints=[FixBondLengths([(2 * k, 2 * k + 1) for k in range(n_dimers)])])
    gases = [_dimer_gas(n_dimers, n_free, seed=s) for s in range(systems)]
    res = sim.run([a.copy() for a in gases], steps=1500, temperature=temp)
    vols = np.concatenate([r.log["volume"][50:] for r in res])
    mean, var = gamma_law(shape, kt, p_ev)  # mean 1000 A^3
    assert not any(r.failed for r in res)
    assert abs(vols.mean() / mean - 1) < 0.02, (vols.mean(), mean)
    assert abs(vols.var() / var - 1) < 0.08, (vols.var(), var)
    for r in res:
        for k in range(n_dimers):
            assert abs(r.atoms.get_distance(2 * k, 2 * k + 1, mic=True) - 1.2) < 1e-8


def test_trial_energy_includes_the_pair_restraint():
    """A stiff spring between two gas atoms (3 A apart, rest length 0) makes a volume increase of a few percent
    cost tens of kT in the trial energy, so over 24 systems the volume falls (about -0.25 in ln V after 20 moves)
    while the free gas does an unbiased walk (mean ln V within about 0.05 of zero)."""
    from turbomace.constraints import Hookean

    at = Atoms("Ar2", positions=[[1.0, 1.0, 1.0], [4.0, 1.0, 1.0]], cell=np.eye(3) * 10.0, pbc=True)
    baro = MonteCarloBarostat(pressure=0.0, interval=1, max_dv=0.05, adapt=False)
    kw = dict(ensemble=NPT(Langevin(0.05), baro), timestep=1.0, seed=3, skin=0.5, log_interval=1, noise="hash")

    def mean_ln_v(constraints):
        res = MD(IdealGasModel(), constraints=constraints, **kw).run([at.copy() for _ in range(24)], steps=20,
                                                                      temperature=300.0)
        return float(np.mean([np.log(r.log["volume"][-1] / 1000.0) for r in res]))

    held, free = mean_ln_v([Hookean(0, 1, k=5.0)]), mean_ln_v([])
    assert held < -0.1, held
    assert free > -0.1, free


def test_lennard_jones_volume_matches_crescale():
    """The only check of the energy change in the acceptance rule: the Monte-Carlo barostat's mean volume of an LJ
    liquid is CRescale's within 1%. Margin, measured over eight system and noise seed sets: at 6000 steps the
    difference was +0.07% to +0.51%, with the energy change halved in the rule -1.3% to -2.0% (at 3000 steps). Shorter
    runs do not keep the 1% bound: at 3000 steps (burn-in 1000) the difference reached +0.88% and at 2000 steps +1.44%."""
    temp, p_gpa, dt = (ARGON_NPT[k] for k in ("temperature", "pressure", "timestep"))
    steps, burn = 6000, 1000
    systems = [thermal_argon(seed=s, temperature=temp) for s in range(6)]
    mc = md([a.copy() for a in systems], LJModel(),
            ensemble=NPT(Langevin(ARGON_NPT["friction"]), MonteCarloBarostat(p_gpa, interval=5)),
            temperature=temp, timestep=dt, steps=steps, log_interval=10, seed=1, noise="hash")
    cr = md([a.copy() for a in systems], LJModel(), ensemble=NPT(Langevin(ARGON_NPT["friction"]), argon_crescale()),
            temperature=temp, timestep=dt, steps=steps, log_interval=10, seed=1, noise="hash")
    v_mc = np.concatenate([r.log["volume"][burn // 10:] for r in mc]).mean()
    v_cr = np.concatenate([r.log["volume"][burn // 10:] for r in cr]).mean()
    assert not any(r.failed for r in mc + cr)
    assert abs(v_mc / v_cr - 1) < 0.01, (v_mc, v_cr)


def test_trial_evaluations_are_energy_only_and_moves_follow_the_interval():
    model = CountingLJ()
    md([thermal_argon(seed=0)], model, ensemble=NPT(Langevin(0.02), MonteCarloBarostat(0.0, interval=4)),
       temperature=60.0, timestep=4.0, steps=40, log_interval=40, seed=1)
    trials = [f for f in model.flags if f == (False, False)]
    assert len(trials) == 10  # one per move: steps 4, 8, ..., 40
    assert all(f[0] for f in model.flags if f != (False, False))  # every other evaluation has forces


def test_batch_invariance_with_hash_noise():
    structs = [thermal_argon(seed=s, temperature=60.0) for s in range(3)]
    ens = NPT(Langevin(0.02), MonteCarloBarostat(0.05, interval=2))
    kw = dict(temperature=60.0, timestep=4.0, steps=60, log_interval=10, seed=2, noise="hash")
    together = md([a.copy() for a in structs], LJModel(), ensemble=ens, **kw)
    alone = [md([a.copy()], LJModel(), ensemble=ens, structure_ids=[i], **kw)[0] for i, a in enumerate(structs)]
    for x, y in zip(together, alone):
        assert np.allclose(x.atoms.cell.array, y.atoms.cell.array, rtol=0, atol=1e-10)
        assert np.allclose(x.atoms.positions, y.atoms.positions, rtol=0, atol=1e-9)


def test_moves_change_the_volume_and_some_are_rejected():
    res = md([thermal_argon(seed=0, temperature=60.0)], LJModel(),
             ensemble=NPT(Langevin(0.02), MonteCarloBarostat(0.05, interval=1, max_dv=0.05, adapt=False)),
             temperature=60.0, timestep=4.0, steps=200, log_interval=1, seed=1, noise="hash")[0]
    v = res.log["volume"]
    changed = np.count_nonzero(np.diff(v))
    assert 0 < changed < len(v) - 1  # moves happen, and not all are accepted at this step size


def test_validation_and_serialisation():
    for bad in (dict(interval=0), dict(interval=1.5), dict(max_dv=0.0), dict(adapt=1), dict(pressure=float("nan"))):
        with pytest.raises(ValueError):
            MonteCarloBarostat(**bad)
    b = MonteCarloBarostat(0.1, interval=10, max_dv=0.02, adapt=False)
    assert not b.needs_virial and b.varies_cell
    ens = NPT(Langevin(0.01), b)
    assert ensemble_from_dict(ens.to_dict()) == ens
    assert repr(b) == "MonteCarloBarostat(pressure=0.1, interval=10, max_dv=0.02, adapt=False)"


@pytest.mark.slow
@pytest.mark.cuda
def test_montecarlo_barostat_on_a_real_model():
    """MACE-OMAT-0 medium on SrTiO3 135 atoms (TM_OMAT_TMACE), fp32, 2 GPa, 300 K: the Monte-Carlo barostat (which
    never asks for the virial) gives the mean volume of CRescale, and the virial pressure it never used averages to the
    target, over four independent seeds each."""
    import os
    import sys

    path = os.environ.get("TM_OMAT_TMACE", "")
    if not os.path.isfile(path) or not cuda_available():
        pytest.skip("set TM_OMAT_TMACE to the MACE-OMAT-0 medium .tmace (and run on a GPU)")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bench"))
    from memory_breakdown import perovskite
    from turbomace import load
    from turbomace.md import Bussi

    tm = load(path, device="cuda", precision="fp32")
    at = perovskite(1) * (3, 3, 3)
    out = {}
    for name, baro in (("mc", MonteCarloBarostat(2.0, interval=10)),
                       ("cr", CRescale(pressure=2.0, compressibility=0.006, tau=300.0))):
        vols, press = [], []
        for seed in range(4):
            r = md(at, tm, ensemble=NPT(Bussi(), baro), temperature=300, timestep=2.0, steps=6000, log_interval=5,
                   seed=40 + seed, noise="hash")
            assert not r.failed
            vols.append(r.log["volume"][len(r.log) // 5:].mean())
            press.append(r.log["pressure"][len(r.log) // 5:].mean())
        out[name] = np.array(vols), np.array(press)
    (v_mc, p_mc), (v_cr, _) = out["mc"], out["cr"]
    err_v = np.hypot(v_mc.std(ddof=1), v_cr.std(ddof=1)) / 2
    assert abs(v_mc.mean() - v_cr.mean()) < 4 * err_v + 1e-3 * v_cr.mean(), (v_mc, v_cr)
    err_p = p_mc.std(ddof=1) / 2
    assert abs(p_mc.mean() - 2.0) < 4 * err_p + 0.1, (p_mc, err_p)


@pytest.mark.cuda
def test_cuda_moves_that_need_a_new_list(monkeypatch):
    """On CUDA the engine owns the neighbour graph: a trial geometry beyond the skin rebuilds the batch's list (a
    temporary list would leave the batch's graph unprepared, ValueError at the next evaluation). Large moves every
    step on the synthetic model force such rebuilds; the run completes and its volume changes."""
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              precision="fp64")
    original = tm.compute_torch
    flags = []

    def compute(*args, forces=True, virial=True, **kw):
        flags.append((forces, virial))
        return original(*args, forces=forces, virial=virial, **kw)

    monkeypatch.setattr(tm, "compute_torch", compute)
    a = [s for s in sample_structures() if s.pbc.all()][0] * (3, 3, 3)
    r, st = md([a], tm, ensemble=NPT(Langevin(0.05), MonteCarloBarostat(0.5, interval=1, max_dv=0.2, adapt=False)),
               temperature=300.0, timestep=1.0, steps=30, log_interval=5, skin=0.1, seed=1, noise="hash",
               return_stats=True)
    r = r[0]
    assert not r.failed and r.steps == 30 and st.rebuilds > 3
    assert np.count_nonzero(np.diff(r.log["volume"])) > 0
    assert np.isfinite(r.log["pressure"]).all()
    assert np.isfinite(r.atoms.get_stress()).all()
    force_flags = [virial for forces, virial in flags if forces]
    assert force_flags[0] and force_flags[-1]  # a rejected final trial leaves the last force/stress outputs intact
    assert (True, False) in flags  # ordinary force evaluations omit the virial between logs
    assert sum(not forces for forces, _ in flags) == 30
    assert all(not virial for forces, virial in flags if not forces)


def _elastic_gas(barostat, runs=256, n=4, seed=173):
    """Free atoms confined in shape only. U = c (tr(H^T H) / V^(2/3) - 3) / 2."""
    import torch
    from turbomace.md.stepper import MDState

    class ElasticState(MDState):
        def trial_energy(self, pos, cell):
            return self.evaluate(cell)[0]

        def trial_derivatives(self, pos, cell):
            energy, virial = self.evaluate(cell)
            return energy, torch.zeros_like(pos), virial

        def evaluate(self, cell):
            metric = cell.mT @ cell / torch.linalg.det(cell)[:, None, None]**(2/3)
            trace = metric.diagonal(dim1=1, dim2=2).sum(1)
            return 3 * (trace - 3), 6 * (metric - (trace / 3)[:, None, None] * torch.eye(3, dtype=cell.dtype))

        def request_forces(self, which):
            self.energy, self.W = self.evaluate(self.cell)

        def set_cell(self, cell, volume):
            self.cell, self.volume = cell, volume

    st = ElasticState()
    st.gen, st.hash_noise = torch.Generator().manual_seed(seed), False
    st.S = runs
    st.system = torch.arange(runs).repeat_interleave(n)
    st.kt = torch.ones(runs, dtype=torch.float64)
    st.mass = st.kt[st.system]
    st.volume = st.kt * (n + 1)
    st.cell = torch.eye(3, dtype=torch.float64)[None] * st.volume[:, None, None]**(1/3)
    st.pos = torch.rand((n * runs, 3), dtype=torch.float64, generator=st.gen)
    st.vel = torch.zeros_like(st.pos)
    st.forces = torch.zeros_like(st.pos)
    st.request_forces(None)
    st.cstate = barostat.init_state(st)
    return st


def test_symmetric_strain_inverse_and_volume_for_skew_cells():
    import torch
    from turbomace.md.montecarlo import _deform, _strain_basis

    st = _elastic_gas(MonteCarloBarostat(anisotropic=True), runs=4)
    st.cell[:, 0, 2] = .3
    st.cell[:, 1, 0] = -.8
    step = torch.randn((4, 6), dtype=torch.float64, generator=st.gen) * .12
    original = st.pos, st.cell
    basis = _strain_basis(st.cell)
    st.pos, st.cell = _deform(st, step, basis)
    torch.testing.assert_close(st.cell.det() / st.volume, step[:, 0].exp(), rtol=1.e-13, atol=1.e-14)
    for initial, back in zip(original, _deform(st, -step, basis)):
        torch.testing.assert_close(initial, back, rtol=1.e-13, atol=1.e-14)


@pytest.mark.parametrize("shape, aimed", [(True, False), (True, True), (False, True)])
def test_shape_moves_sample_the_free_atom_volume_law(shape, aimed):
    import torch

    baro = MonteCarloBarostat(1 / units.GPa, interval=1, anisotropic=shape, aimed=aimed, max_dv=.24,
                             adapt=aimed, adapt_moves=100)
    st = _elastic_gas(baro)
    volumes = []
    for st.nstep in range(1, 1101):
        baro.apply(st, None)
        if st.nstep > 200:
            volumes.append(st.volume)
    # The elastic energy depends only on shape, so V has a Gamma(N+1, 1) law.
    v = torch.stack(volumes)
    assert abs(float(v.mean()) - 5.) < .14
    assert abs(float(v.var()) - 5.) < .6
    if shape:
        assert float(st.cell[:, 0, 1].std()) > .1
    torch.testing.assert_close(st.cell.det(), st.volume, atol=2.e-10, rtol=2.e-11)


def test_random_shape_trials_use_native_batches_and_keep_hash_noise_local():
    import torch

    model = CountingLJ()
    baro = MonteCarloBarostat(.05, interval=2, anisotropic=True, max_dv=.007, adapt_moves=10)
    ensemble = NPT(Langevin(.02), baro)
    assert ensemble_from_dict(ensemble.to_dict()) == ensemble
    opts = dict(temperature=60., timestep=3., steps=26, log_interval=2, noise="hash", seed=132, ensemble=ensemble)
    frames = [thermal_argon(seed=i, temperature=60.) for i in range(2)]
    results = md(frames, model, **opts)
    assert model.flags.count((False, False)) == 13
    for i, r in enumerate(results):
        alone = md([frames[i]], LJModel(), structure_ids=[i], **opts)[0]
        assert not r.failed and not alone.failed
        np.testing.assert_allclose(alone.atoms.cell.array, r.atoms.cell.array, atol=1.e-11)
        np.testing.assert_allclose(alone.atoms.positions, r.atoms.positions, atol=1.e-9)
        assert np.abs(np.tril(r.atoms.cell.array, k=-1)).max() > 1.e-5
    # A window after the requested warm-up cannot change the step.
    st = _elastic_gas(baro, runs=8)
    for st.nstep in range(1, 21):
        baro.apply(st, None)
    frozen = st.cstate["dlnv"].clone()
    for st.nstep in range(21, 81):
        baro.apply(st, None)
    assert torch.equal(st.cstate["dlnv"], frozen)


@pytest.mark.parametrize("options", [dict(anisotropic=True), dict(aimed=True)])
def test_shape_rejects_incompatible_constraints_and_bias(options):
    from turbomace.md import FixBondLengths

    baro = MonteCarloBarostat(**options)
    npt = NPT(Langevin(.02), baro)
    with pytest.raises(NotImplementedError, match="unconstrained"):
        MD(IdealGasModel(), ensemble=npt, constraints=[FixBondLengths([(0, 1)])]).run(_gas(), steps=1)
    with pytest.raises(NotImplementedError, match="PLUMED"):
        MD(IdealGasModel(), ensemble=npt).run(_gas(), steps=1, bias=object())
    for kw in [dict(anisotropic=1), dict(aimed=1), dict(adapt_moves=0), dict(adapt_moves=True)]:
        with pytest.raises(ValueError):
            MonteCarloBarostat(**kw)


def test_exact_harmonic_aim_accepts_independent_draws_and_learns_only_in_warmup():
    import torch

    k = 100.
    baro = MonteCarloBarostat(interval=1, max_dv=k**-.5, aimed=True, adapt=False)
    st = _elastic_gas(baro, runs=512)
    eye = torch.eye(3, dtype=torch.float64)

    def derivatives(pos, cell):
        x = (cell.det() / 5).log()
        # Cancel the V^(N+1) factor. The target in x is a zero-mean Gaussian.
        energy = .5 * k * x**2 + 5 * x
        stress = (k * x + 5)[:, None, None] * eye
        return energy, torch.zeros_like(pos), stress

    st.trial_derivatives = derivatives
    st.energy, st.forces, st.W = derivatives(st.pos, st.cell)
    samples = []
    for st.nstep in range(1, 32):
        baro.apply(st, None)
        samples.append((st.volume / 5.).log())
    x = torch.stack(samples)
    assert torch.equal(st.cstate["tries"], st.cstate["accepted"])
    assert abs(float(x.mean())) < .003
    assert float(x.var()) == pytest.approx(1/k, rel=.04)
    assert abs(float((x[:-1] * x[1:]).mean()) * k) < .04

    # Start much too stiff, learn from the local force change, then freeze.
    fit = MonteCarloBarostat(interval=1, max_dv=.05, aimed=True, adapt_moves=30)
    st.cstate = fit.init_state(st)
    for st.nstep in range(1, 31):
        fit.apply(st, None)
    learned = {key: st.cstate[key].clone() for key in ("work", "strain2", "stiffness")}
    assert float(learned["stiffness"].mean()) == pytest.approx(k, rel=.05)
    for st.nstep in range(31, 61):
        fit.apply(st, None)
    for key, value in learned.items():
        assert torch.equal(st.cstate[key], value)


@pytest.mark.parametrize("anisotropic", [False, True])
def test_aimed_trials_use_one_extra_call_and_keep_the_corresponding_forces(anisotropic):
    from support.relax_helpers import LJCalculator

    frames = [thermal_argon(seed=i, temperature=60.) for i in range(3)]
    model = CountingLJ()
    baro = MonteCarloBarostat(.05, interval=2, max_dv=.01, anisotropic=anisotropic, aimed=True, adapt_moves=8)
    ensemble = NPT(Langevin(.02), baro)
    assert baro.needs_virial and ensemble_from_dict(ensemble.to_dict()) == ensemble
    opts = dict(temperature=60., timestep=3., steps=40, log_interval=2, noise="hash", seed=23, ensemble=ensemble)
    results = md(frames, model, **opts)
    assert len(model.flags) == 1 + 40 + 20
    assert all(force and virial for force, virial in model.flags)
    for i, result in enumerate(results):
        assert not result.failed
        alone = md([frames[i]], LJModel(), structure_ids=[i], **opts)[0]
        np.testing.assert_allclose(result.atoms.positions, alone.atoms.positions, atol=1.e-10)
        np.testing.assert_allclose(result.log["volume"], alone.log["volume"], atol=1.e-9)
        reference = result.atoms.copy()
        reference.calc = LJCalculator()
        assert reference.get_potential_energy() == pytest.approx(result.energy, abs=1.e-11)
        np.testing.assert_allclose(result.atoms.get_forces(), reference.get_forces(), atol=1.e-10)


def test_nonfinite_guided_trials_leave_rejected_systems_untouched():
    import torch

    baro = MonteCarloBarostat(interval=1, max_dv=.02, aimed=True)
    st = _elastic_gas(baro, runs=3)
    initial = [x.clone() for x in (st.pos, st.cell, st.volume, st.energy, st.forces, st.W)]

    def invalid(pos, cell):
        energy, virial = st.evaluate(cell)
        forces = torch.ones_like(pos)
        energy[0], forces[4, 0], virial[2, 2, 2] = float("nan"), float("inf"), float("nan")
        return energy, forces, virial

    st.trial_derivatives = invalid
    st.nstep = 1
    baro.apply(st, None)
    for old, new in zip(initial, (st.pos, st.cell, st.volume, st.energy, st.forces, st.W)):
        assert torch.equal(old, new)
    assert all(torch.isfinite(v).all() for v in st.cstate.values())
