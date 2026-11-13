"""Target-temperature ramps in turbomace.md (#127): ``temperature=Ramp(start, end, steps, hold)``.

The target of step n is start + (end - start) clamp((n - hold) / steps, 0, 1), a function of the step number alone.
Checks: the schedule arithmetic and its argument checks; a flat ramp reproduces a constant temperature bit for bit;
the log's ``target_temperature`` follows the schedule; the measured temperature follows a ramp for the Langevin,
Bussi, Berendsen, Nose-Hoover chain, Andersen, G-JF and VEC Langevin thermostats, and in NpT under the C-rescale,
MTK, Melchionna and Langevin-piston barostats; structures with different ramps batched give their single runs
(counter-based noise, to the stand-in's rounding); speculative chunks (TM_MD_SYNC) replay ramped steps bit for bit;
a ramp to 0 K is refused where masses scale with kT (Nose-Hoover chain, MTK) and runs under Langevin; the plateau is
exactly ``end``; NumPy scalars are accepted and bools refused; a ramp under NVE warns.

The model is the Lennard-Jones stand-in of tests/support/relax_helpers.py (argon-like); all runs are seeded.
"""

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon
from turbomace.md import (GJF, MD, MTK, NPT, NVT, Andersen, Berendsen, Bussi, CRescale, IsotropicMTK, Langevin,
                          LangevinPiston, Melchionna, MelchionnaThermostat, NoseHooverChain, Ramp, VECLangevin)

torch.set_default_dtype(torch.float64)


def argon(cells=(2, 2, 2), temperature=40.0, seed=0):
    return thermal_argon(cells, temperature, seed, 5.26)


def _same(a, b):
    for x, y in zip(a, b):
        assert x.failed == y.failed and x.steps == y.steps
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
        assert x.log.tobytes() == y.log.tobytes()


def test_ramp_schedule_and_checks():
    r = Ramp(100.0, 300.0, steps=10, hold=5)
    assert [r.at(n, 50) for n in (0, 5, 6, 10, 15, 40)] == [100.0, 100.0, 120.0, 200.0, 300.0, 300.0]
    whole = Ramp(0.0, 1000.0)  # steps=None: the whole run
    assert whole.at(50, 100) == 500.0 and whole.at(100, 100) == 1000.0
    assert eval(repr(r)).resolved(50) == r.resolved(50)
    for bad in (dict(start=-1.0, end=1.0), dict(start=1.0, end=float("nan")), dict(start=1.0, end=2.0, steps=0),
                dict(start=1.0, end=2.0, steps=1.5), dict(start=1.0, end=2.0, hold=-1)):
        with pytest.raises(ValueError):
            Ramp(**bad)
    with pytest.raises(ValueError, match="one per structure"):
        MD(LJModel()).run([argon(), argon()], steps=1, temperature=[Ramp(1.0, 2.0)] * 3)


@pytest.mark.parametrize("ens", [NVT(Langevin(0.02)), NVT(Bussi(tau=40.0)), NVT(NoseHooverChain(tau=40.0))],
                         ids=repr)
def test_flat_ramp_is_the_constant_temperature(ens):
    """Ramp(T, T) installs no schedule: the run is the constant-temperature one, bit for bit."""
    md = MD(LJModel(), ensemble=ens, timestep=4.0, log_interval=5, seed=3)
    a = md.run([argon(seed=1), argon(seed=2)], temperature=60.0, steps=30)
    b = md.run([argon(seed=1), argon(seed=2)], temperature=Ramp(60.0, 60.0, steps=10), steps=30)
    _same(a, b)
    assert np.all(a[0].log["target_temperature"] == 60.0)


def test_logged_target_follows_the_schedule():
    ramp = Ramp(20.0, 80.0, steps=40, hold=10)
    r = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=1).run(
        argon(), temperature=ramp, steps=60)
    steps = r.log["step"]
    want = [ramp.at(int(s), 60) if s > 0 else 20.0 for s in steps]
    assert np.allclose(r.log["target_temperature"], want, rtol=0, atol=1e-9), (r.log["target_temperature"], want)


@pytest.mark.parametrize("thermo", [Langevin(0.05), Bussi(tau=40.0), Berendsen(tau=40.0), NoseHooverChain(tau=80.0),
                                    Andersen(collision_frequency=0.02), GJF(friction=0.05), VECLangevin(friction=0.05)],
                         ids=repr)
def test_measured_temperature_follows_a_ramp(thermo):
    """40 K -> 120 K over 1500 steps of 4 fs (6 ps), coupling times of 20-80 fs: the mean measured temperature over a
    window trails the target by about the coupling time, and ends at the final target."""
    ramp = Ramp(40.0, 120.0, steps=1500)
    res = MD(LJModel(), ensemble=NVT(thermo), timestep=4.0, log_interval=5, seed=7, noise="hash").run(
        [argon((3, 3, 3), temperature=40.0, seed=s) for s in range(4)], temperature=ramp, steps=2000)
    temp = np.mean([r.log["temperature"] for r in res], axis=0)
    target = res[0].log["target_temperature"]
    step = res[0].log["step"]
    for lo, hi in ((600, 900), (1100, 1500), (1700, 2000)):  # middle, end of the ramp, plateau
        sel = (step > lo) & (step <= hi)
        assert abs(temp[sel].mean() / target[sel].mean() - 1) < 0.1, (lo, hi, temp[sel].mean(), target[sel].mean())


@pytest.mark.parametrize("ens", [NPT(Bussi(tau=40.0), CRescale(pressure=0.05, compressibility=0.3, tau=200.0)),
                                 NPT(Bussi(tau=40.0), IsotropicMTK(pressure=0.05, tau=400.0)),
                                 NPT(Bussi(tau=40.0), MTK(pressure=0.05, tau=400.0)),
                                 NPT(MelchionnaThermostat(tau=40.0),
                                     Melchionna(pressure=0.05, compressibility=0.3, tau=200.0)),
                                 NPT(GJF(friction=0.05),
                                     LangevinPiston(pressure=0.05, compressibility=0.3, tau=500.0, friction=0.01))],
                         ids=repr)
def test_npt_temperature_follows_a_ramp(ens):
    """The NpT ensembles under the same 40 K -> 120 K ramp as above (at 0.05 GPa): no run fails, the measured
    temperature follows the target and the volume stays finite and positive."""
    ramp = Ramp(40.0, 120.0, steps=1500)
    res = MD(LJModel(), ensemble=ens, timestep=4.0, log_interval=5, seed=7, noise="hash").run(
        [argon((3, 3, 3), temperature=40.0, seed=s) for s in range(4)], temperature=ramp, steps=2000)
    assert not any(r.failed for r in res)
    temp = np.mean([r.log["temperature"] for r in res], axis=0)
    target = res[0].log["target_temperature"]
    step = res[0].log["step"]
    for lo, hi in ((600, 900), (1100, 1500), (1700, 2000)):
        sel = (step > lo) & (step <= hi)
        assert abs(temp[sel].mean() / target[sel].mean() - 1) < 0.1, (lo, hi, temp[sel].mean(), target[sel].mean())
    for r in res:
        assert np.all(np.isfinite(r.log["volume"])) and np.all(r.log["volume"] > 0)


def test_batched_ramps_equal_single_runs():
    """Different ramps and a constant temperature in one batch: each structure's single run (counter-based noise)."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=5, noise="hash")
    temps = [Ramp(30.0, 90.0, steps=25), 50.0, Ramp(80.0, 20.0, hold=5)]
    structs = [argon(seed=s) for s in range(3)]
    batched = md.run(structs, temperature=temps, steps=40, structure_ids=[0, 1, 2])
    for i in range(3):
        (single,) = md.run([structs[i]], temperature=[temps[i]], steps=40, structure_ids=[i])
        x = batched[i]
        # the Lennard-Jones stand-in sums a batch's forces and energies in another order: tolerances as test_md.py
        assert np.abs(x.atoms.positions - single.atoms.positions).max() < 1e-10
        assert np.abs(x.atoms.get_velocities() - single.atoms.get_velocities()).max() < 1e-10
        for f in ("step", "target_temperature"):
            assert np.array_equal(x.log[f], single.log[f]), f
        for f in ("energy", "kinetic", "temperature", "conserved"):
            assert np.allclose(x.log[f], single.log[f], rtol=1e-9, atol=1e-10), f


@pytest.mark.parametrize("ens", [NVT(Langevin(0.02)), NVT(Bussi(tau=40.0)), NVT(NoseHooverChain(tau=40.0))],
                         ids=repr)
def test_ramped_chunks_replay_bit_for_bit(monkeypatch, ens):
    """TM_MD_SYNC=8 (speculative chunks, undone and replayed at rebuilds) against one sync per step."""
    def run(n):
        monkeypatch.setenv("TM_MD_SYNC", str(n))
        return MD(LJModel(), ensemble=ens, timestep=6.0, log_interval=7, seed=2, skin=0.3).run(
            [argon(seed=1, temperature=60.0), argon(seed=4, temperature=60.0)],
            temperature=[Ramp(60.0, 200.0, steps=50), Ramp(60.0, 10.0)], steps=80, return_stats=True)
    one, _ = run(1)
    chunked, st = run(8)
    _same(one, chunked)
    assert st.host_syncs < st.steps


def test_ramp_to_zero_kelvin_is_rejected_where_masses_scale_with_kt():
    """Nose-Hoover chain and MTK masses are N kT tau^2: a ramp to (or from) 0 K would divide by zero on its last step,
    so the run refuses it up front; Langevin cools to 0 K."""
    from turbomace.md import NPT, IsotropicMTK

    with pytest.raises(ValueError, match="end of a Ramp"):
        MD(LJModel(), ensemble=NVT(NoseHooverChain())).run([argon()], temperature=Ramp(60.0, 0.0), steps=2)
    with pytest.raises(ValueError, match="end of a Ramp"):
        MD(LJModel(), ensemble=NPT(Bussi(), IsotropicMTK())).run([argon()], temperature=Ramp(60.0, 0.0), steps=2)
    r = MD(LJModel(), ensemble=NVT(Langevin(0.05)), timestep=4.0, log_interval=5, seed=1).run(
        argon(), temperature=Ramp(60.0, 0.0, steps=10), steps=15)
    assert not r.failed and np.all(r.log["target_temperature"][r.log["step"] >= 10] == 0.0)


def test_schedule_plateau_is_exactly_end_and_host_steps_match_device_counters():
    """The plateau is end bit for bit (kt0 + (kt1 - kt0) * 1 can miss it by a rounding step) and the start is start;
    a host step number gives the same target as a device step counter (the eager path makes no device tensor)."""
    from types import SimpleNamespace

    from ase import units

    from turbomace.md.schedule import KtSchedule

    kt0, kt1 = [units.kB * 300.0, units.kB * 0.1], [units.kB * 900.0, units.kB * 1234.567]
    sch = KtSchedule(kt0, kt1, [0, 3], [7, 11], "cpu")
    for n in range(0, 20):
        st = SimpleNamespace(kt=torch.zeros(2), nstep=n)
        sch.apply(st)
        dev = SimpleNamespace(kt=torch.zeros(2), nstep=torch.tensor(n))
        sch.apply(dev)
        assert torch.equal(st.kt, dev.kt)
        if n >= 7:  # system 0: hold 0, 7 steps
            assert float(st.kt[0]) == kt1[0]
        if n >= 14:  # system 1: hold 3, 11 steps
            assert float(st.kt[1]) == kt1[1]
        if n == 0:
            assert float(st.kt[0]) == kt0[0]
        if n <= 3:
            assert float(st.kt[1]) == kt0[1]
    assert Ramp(300.0, 900.0, steps=7).at(7, 7) == 900.0
    r = MD(LJModel(), ensemble=NVT(Langevin(0.05)), timestep=4.0, log_interval=1, seed=1).run(
        argon(), temperature=Ramp(300.0, 900.0, steps=7), steps=9)
    want = float(units.kB * 900.0) / units.kB  # the log's target is kt / kB
    assert np.all(r.log["target_temperature"][r.log["step"] >= 7] == want)


def test_ramp_takes_numpy_scalars_and_rejects_bools():
    r = Ramp(np.float32(300.0), np.int64(600), steps=np.int64(10), hold=np.int32(2))
    assert r.resolved(50) == (300.0, 600.0, 2, 10)
    for bad in (dict(start=True, end=300.0), dict(start=300.0, end=np.bool_(False)),
                dict(start=1.0, end=2.0, steps=True), dict(start=1.0, end=2.0, hold=False), dict(start="1", end=2.0)):
        with pytest.raises(ValueError):
            Ramp(**bad)


def test_ramp_without_a_thermostat_warns():
    from turbomace.md import NVE

    with pytest.warns(UserWarning, match="no thermostat"):
        MD(LJModel(), ensemble=NVE(), timestep=4.0).run(argon(), temperature=Ramp(40.0, 80.0), steps=2)


@pytest.fixture(scope="module")
def synthetic():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name,noise", [("langevin", "torch"), ("langevin", "hash"), ("bussi", "torch")])
def test_cuda_ramped_step_graph_is_bit_identical(synthetic, monkeypatch, name, noise):
    """CUDA step graphs (TM_MD_GRAPH) with a moving target: the graphs compute the target from their device step
    counter, so they replay the eager chunks' ramped trajectory bit for bit (the fused Langevin kernel is not used)."""
    from support.helpers import sample_structures
    from turbomace import load

    import turbomace.md.driver as drv

    structures = [a for a in sample_structures() if a.pbc.all()]
    tm = load(synthetic, device="cuda", precision="fp64")
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    ens = {"langevin": NVT(Langevin(0.05)), "bussi": NVT(Bussi(50.0))}[name]
    temps = [Ramp(300.0, 900.0, steps=60)] + [600.0] * (len(structures) - 1)
    kw = dict(ensemble=ens, timestep=1.0, steps=80, temperature=temps, skin=0.3, log_interval=6, seed=4, noise=noise,
              return_stats=True)
    monkeypatch.setenv("TM_MD_SYNC", "16")
    runs = {}
    for key, env in (("eager", {"TM_MD_GRAPH": "0"}), ("graph", {})):
        monkeypatch.delenv("TM_MD_GRAPH", raising=False)
        for k_, v_ in env.items():
            monkeypatch.setenv(k_, v_)
        runs[key] = MD._run_with_options(structures, tm, **kw)
    (a, sa), (b, sb) = runs["eager"], runs["graph"]
    assert sa.graph_chunks == 0 and sb.graph_chunks > 0
    for x, y in zip(a, b):
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
        assert x.log.tobytes() == y.log.tobytes()
    assert a[0].log["target_temperature"][-1] == 900.0
