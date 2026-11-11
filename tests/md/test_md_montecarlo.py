"""MonteCarloBarostat (#117): isotropic Monte-Carlo volume moves inside turbomace.md.

* The acceptance rule against an exact result: an ideal gas (zero potential) of N atoms at pressure P samples
  ``p(V) ~ V^N exp(-P V/kT)``, a Gamma distribution of shape N + 1, so <V> = (N + 1) kT/P and Var V = (N + 1)(kT/P)^2.
  A wrong Jacobian (N instead of N + 1, or none) moves the mean by kT/P per missing unit (11% here).
* Lennard-Jones argon: the same mean volume as stochastic cell rescaling (CRescale) at the same pressure.
* Bookkeeping: trial evaluations are energy-only (forces=False, virial=False), one per move; batch invariance with
  hash noise; validation and serialisation.
"""

import numpy as np
import pytest
import torch
from ase import Atoms, units

from support.relax_helpers import LJModel, thermal_argon
from turbomace.md import MD, NPT, CRescale, Langevin, MonteCarloBarostat, ensemble_from_dict


def md(structures, model, *, ensemble, temperature=300.0, timestep=1.0, steps=1000, log_interval=10, seed=0, skin=0.5,
       noise="auto", structure_ids=None, return_stats=False):
    """The tests' shorthand for ``MD(model, ...).run(structures, ...)``."""
    sim = MD(model, ensemble=ensemble, timestep=timestep, seed=seed, skin=skin, log_interval=log_interval, noise=noise)
    return sim.run(structures, steps=steps, temperature=temperature, structure_ids=structure_ids,
                   return_stats=return_stats)


class ZeroModel(LJModel):
    """No interactions: energy, forces and virial zero (an ideal gas)."""

    def compute_torch(self, *args, **kw):
        out = super().compute_torch(*args, **kw)
        return {k: torch.zeros_like(v) for k, v in out.items()}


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
    res = md([_gas(n, seed=s) for s in range(systems)], ZeroModel(), ensemble=NPT(Langevin(0.05), baro),
             temperature=temp, timestep=1.0, steps=3000, log_interval=5, seed=3, noise="hash")
    vols = np.concatenate([r.log["volume"][100:] for r in res])  # after 500 steps
    mean, var = (n + 1) * kt / p_ev, (n + 1) * (kt / p_ev) ** 2
    assert not any(r.failed for r in res)
    assert abs(vols.mean() / mean - 1) < 0.02, (vols.mean(), mean)
    assert abs(vols.var() / var - 1) < 0.08, (vols.var(), var)


def test_lennard_jones_volume_matches_crescale():
    temp, p_gpa, steps, burn = 60.0, 0.05, 6000, 1000
    systems = [thermal_argon(seed=s, temperature=temp) for s in range(6)]
    mc = md([a.copy() for a in systems], LJModel(), ensemble=NPT(Langevin(0.02), MonteCarloBarostat(p_gpa, interval=5)),
            temperature=temp, timestep=4.0, steps=steps, log_interval=10, seed=1, noise="hash")
    cr = md([a.copy() for a in systems], LJModel(),
            ensemble=NPT(Langevin(0.02), CRescale(p_gpa, compressibility=0.3, tau=400.0)),
            temperature=temp, timestep=4.0, steps=steps, log_interval=10, seed=1, noise="hash")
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
    if not os.path.isfile(path) or not torch.cuda.is_available():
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
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_moves_that_need_a_new_list(precision, monkeypatch):
    """On CUDA the engine owns the neighbour graph: a trial geometry beyond the skin rebuilds the batch's list (a
    temporary list would leave the batch's graph unprepared, ValueError at the next evaluation). Large moves every
    step on the synthetic model force such rebuilds; the run completes and its volume changes."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              precision=precision)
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
