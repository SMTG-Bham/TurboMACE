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
