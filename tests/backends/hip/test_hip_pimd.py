"""Exercise the shared sampler with HIP dispatch and opt-in AMD integration tests."""
import numpy as np
import pytest
import torch
from ase import Atoms
from support.hip_drivers import CHECKPOINT, NativeAllocationFailure, host_policy, structures

from turbomace import load
from turbomace.pimd import CentroidBarostat, DistanceRestraint, PILE, pimd
from turbomace.pimd.forces import BeadForces, _bead_device
from turbomace.pimd.state import RingPolymerState


@pytest.fixture(params=["host-policy", pytest.param("hip", marks=pytest.mark.hip)])
def driver(request, monkeypatch):
    monkeypatch.setenv("TM_HIP_PIMD", "1")
    if request.param == "host-policy":
        return host_policy(monkeypatch, allow_explicit=True)[0]
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    return load(CHECKPOINT, device=f"hip:{torch.cuda.current_device()}", radial="exact")


def state(model):
    items = structures() + [Atoms("O", positions=[[0., 0., 0.]])]
    st = RingPolymerState.build([a.positions for a in items], [a.numbers for a in items],
                                [a.get_masses() for a in items], np.array([a.cell.array for a in items]),
                                [bool(a.pbc.all()) for a in items], np.array([11, 23, 42]), np.full(3, 200.),
                                4, _bead_device(model))
    delta = np.random.default_rng(269).normal(0., .04, st.q.shape)
    st.q.add_(st.q.new_tensor(delta))
    return st


@pytest.mark.parametrize("budget,centroid", [(None, False), (4, False), (None, True), (4, True)])
def test_energies_forces_and_strains(driver, monkeypatch, budget, centroid):
    monkeypatch.setenv("TM_PIMD_CENTROID", str(int(centroid)))
    st = state(driver)
    bf = BeadForces(driver, st, max_atoms=budget)
    assert bf.kind == "hip" and bf.device == st.device
    cpu = load(CHECKPOINT, radial="exact")
    ref = state(cpu)
    oracle = BeadForces(cpu, ref, max_atoms=1)
    oracle.centroid_lists = False
    for step in range(3):
        if step:
            for q in (st.q, ref.q):
                q[1, 0, 1] += .02 if step == 1 else .55
        expected = oracle(ref, virial=True, rebuild=True)
        got = bf(st, virial=True, rebuild=step == 2)
        assert (bf.n_parts == 1) == (budget is None)
        assert (bf._centroid is not None) == centroid
        for actual, target in zip(got, expected):
            assert actual.device == st.device
            np.testing.assert_allclose(actual.cpu(), target, atol=1e-9, rtol=0.)


def compare(a, b):
    for got, ref in zip(a, b, strict=True):
        assert got.structure_id == ref.structure_id and got.steps == ref.steps and not got.failed
        np.testing.assert_array_equal(got.trajectory_steps, ref.trajectory_steps)
        for key in ("trajectory", "beads", "bead_momenta", "centroid_forces", "kinetic_cv_atoms"):
            np.testing.assert_allclose(getattr(got, key), getattr(ref, key), atol=1e-8, rtol=1e-10)
        for key in got.log.dtype.names:
            np.testing.assert_allclose(got.log[key], ref.log[key], atol=1e-8, rtol=1e-10)


@pytest.mark.parametrize("mode", ["beads", "modes", "barostat", "restraint"])
def test_restart_and_microbatches(driver, mode, tmp_path):
    items = structures()
    for atoms in items:
        atoms.set_momenta(None)

    def run(model, steps, **kwargs):
        return pimd(items, model, beads=4, timestep=.1, temperature=200., steps=steps, seed=269,
                    structure_ids=[11, 23], init="free", log_interval=1, trajectory_interval=2,
                    beads_in_trajectory=True, thermostat=PILE(tau=50.),
                    bias=DistanceRestraint(0, 1, 1., .1) if mode == "restraint" else None,
                    barostat=CentroidBarostat() if mode == "barostat" else None,
                    mode_state=mode == "modes", log_stress=mode == "barostat", **kwargs)

    expected = run(load(CHECKPOINT, radial="exact"), 4)
    actual = run(driver, 4, max_atoms=4)
    compare(actual, expected)
    run(driver, 2, checkpoint_dir=tmp_path)
    resumed, stats = run(driver, 4, checkpoint_dir=tmp_path, return_stats=True)
    assert stats.restarted_from == 2
    compare(resumed, expected)


@pytest.mark.parametrize("where", ["build", "evaluate"])
def test_retry_preserves_beads_and_fences_the_workspace(monkeypatch, where):
    monkeypatch.setenv("TM_HIP_PIMD", "1")
    model, trace = host_policy(monkeypatch, allow_explicit=True)
    st = state(model)
    bf = BeadForces(model, st)
    if where == "build":
        build = bf._build

        def limited(part, x):
            if part["s"] == (0, bf.S):
                raise NativeAllocationFailure("injected during search")
            build(part, x)

        monkeypatch.setattr(bf, "_build", limited)
    else:
        trace.fail_at = 1
    got = bf(st, virial=True)
    assert bf.retries == 1 and bf.n_parts == 2
    assert trace.released == ["wait", "release"]
    cpu = load(CHECKPOINT, radial="exact")
    ref = state(cpu)
    for actual, target in zip(got, BeadForces(cpu, ref)(ref, virial=True)):
        torch.testing.assert_close(actual, target, atol=1e-10, rtol=0.)
    trace.fail_at, trace.error = len(trace.calls) + 1, RuntimeError
    with pytest.raises(RuntimeError, match="injected"):
        bf(st)
    assert bf.retries == 1


def test_terminal_single_bead_oom_and_explicit_device_mismatch(monkeypatch):
    monkeypatch.setenv("TM_HIP_PIMD", "1")
    model, trace = host_policy(monkeypatch, allow_explicit=True)
    st = state(model)
    bf = BeadForces(model, st, max_atoms=1)
    trace.fail_at = 1
    with pytest.raises(NativeAllocationFailure):
        bf(st)
    assert bf.retries == 0 and not trace.released
    monkeypatch.setattr("turbomace._hip_backend.resident_backend", lambda *a: torch.device("cuda:2"))
    with pytest.raises(ValueError, match="state is on cpu, the model on cuda:2"):
        BeadForces(model, st)


def test_no_cuda_graph_capture_on_rocm(monkeypatch):
    from turbomace.pimd.driver import _StepGraphs

    monkeypatch.setenv("TM_PIMD_GRAPH", "1")
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    assert not _StepGraphs(torch.device("cuda:0")).enabled
