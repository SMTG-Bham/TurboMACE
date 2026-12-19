"""Target-temperature ramps in turbomace.md: ``temperature=Ramp(start, end, steps, hold)``.

The target of step n is start + (end - start) clamp((n - hold) / steps, 0, 1), a function of the step number alone.
Checks: the schedule arithmetic and its argument checks; a flat ramp reproduces a constant temperature bit for bit;
the log's ``target_temperature`` follows the schedule; the measured temperature follows a ramp for a thermostat that
reads the target directly (Bussi) and one that caches values derived from it (Nose-Hoover chain, ``kt_cached`` as
Langevin, Andersen, G-JF and VEC Langevin), and in NpT under the isotropic MTK barostat (masses N kT tau^2);
structures with different ramps batched give their single runs (counter-based noise, to the stand-in's rounding);
speculative chunks (TM_MD_SYNC) replay ramped steps bit for bit;
a ramp to 0 K is refused where masses scale with kT (Nose-Hoover chain, MTK) and runs under Langevin; the plateau is
exactly ``end``; NumPy scalars are accepted and bools refused; a ramp under NVE warns.

Continuation: a run split into two calls (``first_step``) is the unbroken run bit for bit for the stateless
thermostats with counter-based noise (also at a constant temperature) when the masses let the velocities pass through
ASE's momenta unchanged: on the CPU engine at the default skin (the logged pressure to rounding), with the stand-in at
skin=0 (it sums forces in the neighbour list's order); to rounding with a skin and argon's mass, and speculative chunks
continue it as one sync per step does, bit for bit; missing velocities are drawn at the target of ``first_step``; the
argument checks; the schedule a ``domains=`` checkpoint stores and the resume check (CPU, on the checkpoint files; the
CUDA domains test runs it end to end).

The model is the Lennard-Jones stand-in of tests/support/relax_helpers.py (argon-like); all runs are seeded.
"""

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon
from support.devices import requires_cuda
from turbomace.md import (GJF, MD, NPT, NVT, Andersen, Berendsen, Bussi, IsotropicMTK, Langevin, NoseHooverChain, Ramp,
                          ReplicaExchange, VECLangevin)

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


def test_flat_ramp_is_the_constant_temperature():
    """Ramp(T, T) installs no schedule: the run is the constant-temperature one, bit for bit."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3)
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


@pytest.mark.parametrize("thermo", [Bussi(tau=40.0), NoseHooverChain(tau=80.0)], ids=repr)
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


def test_npt_temperature_follows_a_ramp():
    """NpT with the isotropic MTK barostat (masses N kT tau^2) under the same 40 K -> 120 K ramp as above (at
    0.05 GPa): no run fails, the measured temperature follows the target and the volume stays finite and positive."""
    ramp = Ramp(40.0, 120.0, steps=1500)
    ens = NPT(Bussi(tau=40.0), IsotropicMTK(pressure=0.05, tau=400.0))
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


def test_ramped_chunks_replay_bit_for_bit(monkeypatch):
    """TM_MD_SYNC=8 (speculative chunks, undone and replayed at rebuilds) against one sync per step."""
    def run(n):
        monkeypatch.setenv("TM_MD_SYNC", str(n))
        md = MD(LJModel(), ensemble=NVT(NoseHooverChain(tau=40.0)), timestep=6.0, log_interval=7, seed=2, skin=0.3)
        return md.run(
            [argon(seed=1, temperature=60.0), argon(seed=4, temperature=60.0)],
            temperature=[Ramp(60.0, 200.0, steps=50), Ramp(60.0, 10.0)], steps=80, return_stats=True)
    one, _ = run(1)
    chunked, st = run(8)
    _same(one, chunked)
    assert st.host_syncs < st.steps


def test_ramp_to_zero_kelvin_is_rejected_where_masses_scale_with_kt():
    """Nose-Hoover chain and MTK masses are N kT tau^2: a ramp to (or from) 0 K would divide by zero on its last step,
    so the run refuses it up front; Langevin cools to 0 K."""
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


def _argon32(seed):
    """Argon with masses of 32: ASE keeps momenta (mass times velocity), and with a power-of-two mass the velocities
    come back from them unchanged, so a run continued from ``result.atoms`` starts from the exact state."""
    at = argon(seed=seed)
    at.set_masses(np.full(len(at), 32.0))
    return at


def _split(md, structs, temperature, n, m):
    """``n`` steps, then ``m`` more from the results with ``first_step=n``; and the unbroken ``n + m`` steps."""
    first = md.run(structs, temperature=temperature, steps=n)
    second = md.run([r.atoms for r in first], temperature=temperature, steps=m, first_step=n)
    return first, second, md.run(structs, temperature=temperature, steps=n + m)


def _same_as_unbroken(first, second, whole, n):
    for a, b, w in zip(first, second, whole):
        assert not w.failed and (a.steps, b.steps) == (n, w.steps)
        assert np.array_equal(b.atoms.positions, w.atoms.positions)
        assert np.array_equal(b.atoms.get_velocities(), w.atoms.get_velocities())
        assert a.log.tobytes() == w.log[w.log["step"] <= n].tobytes()
        assert b.log.tobytes() == w.log[w.log["step"] > n].tobytes()  # (no row for step n itself)


_STATELESS = [Langevin(0.02), Bussi(tau=40.0), Berendsen(tau=40.0), Andersen(collision_frequency=0.01), GJF(0.02),
              VECLangevin(0.02)]


def _close_to_unbroken(second, whole, n):
    for b, w in zip(second, whole):
        assert not w.failed and b.steps == w.steps
        assert np.abs(b.atoms.positions - w.atoms.positions).max() < 1e-12
        assert np.abs(b.atoms.get_velocities() - w.atoms.get_velocities()).max() < 1e-12
        tail = w.log[w.log["step"] > n]
        for f in ("step", "target_temperature"):
            assert np.array_equal(b.log[f], tail[f]), f
        np.testing.assert_allclose(b.log["temperature"], tail["temperature"], rtol=1e-10)


@pytest.mark.parametrize("thermo", _STATELESS, ids=lambda t: type(t).__name__)
def test_continued_ramp_is_the_unbroken_run(thermo):
    """20 steps, then 30 with first_step=20, in the middle of a ramp (hold 5, 40 steps): the 50-step run bit for bit
    (counter-based noise keyed by the step, the target by the step); log rows and result.steps count from 0. skin=0
    rebuilds the neighbour list at every step in both runs: with a skin the second call builds a fresh list at step 20,
    in whose pair order this Lennard-Jones stand-in sums its forces (last bit, the test below; the CPU engine's forces
    do not depend on it, test_continued_ramp_on_the_cpu_engine_is_the_unbroken_run)."""
    md = MD(LJModel(), ensemble=NVT(thermo), timestep=4.0, log_interval=5, seed=3, noise="hash", skin=0.0)
    first, second, whole = _split(md, [_argon32(1), _argon32(2)], Ramp(30.0, 90.0, steps=40, hold=5), 20, 30)
    _same_as_unbroken(first, second, whole, 20)
    assert second[0].log["target_temperature"][-1] == 90.0


def test_continued_runs_with_a_skin_chunks_and_constant_temperatures(monkeypatch):
    """With a skin (and argon's mass, whose momenta round in ASE) the continued run is the unbroken one to rounding,
    with the same steps and targets; speculative chunks (TM_MD_SYNC=8) continue it bit for bit as one sync per step
    does. At a constant temperature (the noise counter alone) skin=0 gives the unbroken run bit for bit, and without
    first_step the second call starts the noise again."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=6.0, log_interval=5, seed=2, noise="hash", skin=0.3)
    ramps = [Ramp(60.0, 200.0, steps=50), Ramp(60.0, 10.0, steps=30, hold=10)]
    runs = {}
    for sync in ("1", "8"):
        monkeypatch.setenv("TM_MD_SYNC", sync)
        runs[sync] = _split(md, [argon(seed=1), argon(seed=4)], ramps, 25, 55)
    _close_to_unbroken(runs["1"][1], runs["1"][2], 25)
    _same(runs["1"][1], runs["8"][1])
    _, st = md.run([r.atoms for r in runs["8"][0]], temperature=ramps, steps=55, first_step=25, return_stats=True)
    assert st.host_syncs < st.steps  # the continued call ran speculative chunks
    monkeypatch.delenv("TM_MD_SYNC")
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=6.0, log_interval=5, seed=2, noise="hash", skin=0.0)
    first, second, whole = _split(md, [_argon32(5)], 50.0, 15, 15)
    _same_as_unbroken(first, second, whole, 15)
    again = md.run([r.atoms for r in first], temperature=50.0, steps=15)
    assert np.abs(again[0].atoms.positions - whole[0].atoms.positions).max() > 1e-6


def test_continued_run_draws_missing_velocities_at_the_current_target():
    """A structure without velocities continued at step 25 of a ramp gets them at the target of step 25 (60 K), as a
    constant 60 K run draws them; no log row, and result.steps is 25."""
    ramp = Ramp(30.0, 90.0, steps=40, hold=5)
    at = argon()
    del at.arrays["momenta"]
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, seed=3)
    r = md.run(at, temperature=ramp, steps=0, first_step=25)
    want = md.run(at, temperature=ramp.at(25, 0), steps=0)
    assert ramp.at(25, 0) == 60.0
    assert np.array_equal(r.atoms.get_velocities(), want.atoms.get_velocities())
    assert r.steps == 25 and len(r.log) == 0


def test_first_step_checks():
    md = MD(LJModel())
    for bad in (-1, 1.5):
        with pytest.raises(ValueError, match="first_step must be"):
            md.run(argon(), steps=1, first_step=bad)
    with pytest.raises(ValueError, match="needs its steps"):  # steps=None spans one call: it cannot continue
        md.run(argon(), steps=1, first_step=10, temperature=Ramp(30.0, 90.0))
    flat = md.run(argon(), steps=1, first_step=10, temperature=Ramp(30.0, 30.0))  # (a flat Ramp is a constant)
    assert flat.steps == 11 and list(flat.log["step"]) == [11]
    with pytest.raises(ValueError, match="checkpoint_dir"):
        MD(LJModel(), domains="auto").run(argon(), steps=1, first_step=5)
    with pytest.raises(ValueError, match="exchange"):
        md.run([argon(), argon()], temperature=[30.0, 40.0], steps=1, first_step=5, exchange=ReplicaExchange(10))


def test_domains_checkpoint_stores_and_checks_the_schedule(tmp_path):
    """What ``domains=`` checkpoints write to ``ensemble.json`` (the resolved schedule) and the check of a resumed run
    against it: the same schedule (also a Ramp(steps=None) resolved against the same total steps, or given its resolved
    steps explicitly) resumes; another ramp, a ramp against a constant, or a Ramp(steps=None) with another total raises;
    constant temperatures may change; a checkpoint written before the schedule was stored is not checked."""
    import json

    from turbomace.domain_decomposition.md import _ensemble_file, _resumed_ensemble
    from turbomace.md.schedule import checkpoint_record, resolve

    def rec(temperature, steps):
        return checkpoint_record(resolve(temperature, 1, steps)[0][0])

    def write(content):  # as turbomace.domain_decomposition.checkpoint writes the files of rank 0
        sub = tmp_path / "step0000000010"
        sub.mkdir(exist_ok=True)
        with open(sub / "ensemble.json", "w") as f:
            json.dump(content, f)
        (tmp_path / "latest").write_text("step0000000010\n")

    ens = NVT(Langevin(0.02))
    write(_ensemble_file(ens, [{}], rec(Ramp(300.0, 600.0, hold=5), 30)))
    saved = _resumed_ensemble(str(tmp_path), rec(Ramp(300.0, 600.0, hold=5), 30))
    assert saved["ensemble"] == ens.to_dict()
    assert saved["temperature"] == {"start": 300.0, "end": 600.0, "hold": 5, "steps": 25}
    _resumed_ensemble(str(tmp_path), rec(Ramp(300.0, 600.0, steps=25, hold=5), 40))  # the same, explicitly
    for other in (rec(Ramp(300.0, 600.0, hold=5), 40), rec(Ramp(300.0, 900.0, hold=5), 30), rec(300.0, 30)):
        with pytest.raises(ValueError, match=r"written with temperature Ramp\(300.0, 600.0, steps=25, hold=5\)"):
            _resumed_ensemble(str(tmp_path), other)
    write(_ensemble_file(ens, [{}], rec(300.0, 30)))
    _resumed_ensemble(str(tmp_path), rec(350.0, 30))
    with pytest.raises(ValueError, match="same constant temperature"):
        _resumed_ensemble(str(tmp_path), rec(Ramp(300.0, 600.0), 30))
    write({"ensemble": ens.to_dict(), "state": [{}]})  # written by a version that stored no temperature record
    assert _resumed_ensemble(str(tmp_path), rec(Ramp(300.0, 900.0), 30))["ensemble"] == ens.to_dict()


@pytest.fixture(scope="module")
def synthetic():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def test_continued_ramp_on_the_cpu_engine_is_the_unbroken_run(synthetic):
    """The CPU engine (a synthetic MACE model) at the default skin, a water lattice with masses 1 and 16 (ASE's momenta
    give the velocities back unchanged): 20 + 30 steps are the 50-step run bit for bit in positions, velocities and
    every log column but the pressure. Its virial is summed over the second call's fresh neighbour list, which may round the
    last bit differently (measured: 4e-16 GPa at two log steps)."""
    from ase.md.velocitydistribution import Stationary, thermalize_momenta

    from support.molecules import water_lattice
    from turbomace import load

    at = water_lattice()
    at.set_masses(np.where(at.numbers == 1, 1.0, 16.0))
    thermalize_momenta(at, temperature_K=300, rng=np.random.default_rng(0))
    Stationary(at)
    md = MD(load(synthetic), ensemble=NVT(Langevin(0.05)), timestep=0.5, log_interval=5, seed=4, noise="hash")
    ramp = Ramp(300.0, 600.0, steps=40, hold=5)
    first, second, whole = _split(md, [at], ramp, 20, 30)
    (a,), (b,), (w,) = first, second, whole
    assert (a.steps, b.steps, w.steps) == (20, 50, 50) and not w.failed
    assert np.array_equal(b.atoms.positions, w.atoms.positions)
    assert np.array_equal(b.atoms.get_velocities(), w.atoms.get_velocities())
    tail = w.log[w.log["step"] > 20]
    for f in b.log.dtype.names:
        if f == "pressure":
            np.testing.assert_allclose(b.log[f], tail[f], rtol=1e-12, atol=1e-12)
        else:
            assert np.array_equal(b.log[f], tail[f]), f


@pytest.mark.cuda
@requires_cuda
def test_cuda_ramped_step_graph_is_bit_identical(synthetic, monkeypatch):
    """CUDA step graphs (TM_MD_GRAPH) with a moving target: the graphs compute the target from their device step
    counter, so they replay the eager chunks' ramped trajectory bit for bit (the fused Langevin kernel is not used)."""
    from support.helpers import sample_structures
    from turbomace import load

    import turbomace.md.driver as drv

    structures = [a for a in sample_structures() if a.pbc.all()]
    tm = load(synthetic, device="cuda", precision="fp64")
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    temps = [Ramp(300.0, 900.0, steps=60)] + [600.0] * (len(structures) - 1)
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=1.0, steps=80, temperature=temps, skin=0.3, log_interval=6, seed=4,
              noise="torch", return_stats=True)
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
