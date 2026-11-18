"""MD and relaxation state of Metal models on mps (#391): float32 positions, velocities, forces, cells and the
optimiser/thermostat state stay on the GPU and ``compute_torch`` reads them in place, against the float64 host state
(``TM_METAL_STATE=cpu``, the path every Metal run took before)."""

import numpy as np
import pytest
from ase.build import bulk

from turbomace import _core, load, next_graph_version
from turbomace.export.mace_export import export_model

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device"),
              pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")]


@pytest.fixture(scope="module")
def tm():
    from support.helpers import make_model

    return load(export_model(make_model(r_max=4.5)), device="metal", precision="fp32")


@pytest.fixture
def devices(tm, monkeypatch):
    """The devices of the positions every ``compute_torch`` call of the test received."""
    seen = []
    orig = type(tm).compute_torch

    def spy(self, positions, *a, **k):
        seen.append(positions.device.type)
        return orig(self, positions, *a, **k)

    monkeypatch.setattr(type(tm), "compute_torch", spy)
    return seen


def _structures(n=2, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        at = bulk("C", "diamond", a=3.57, cubic=True).repeat((2, 2, 2))
        at.positions += rng.normal(scale=0.05, size=at.positions.shape)
        z = at.numbers.copy()
        z[::3] = 8
        z[1::4] = 1
        at.numbers = z
        out.append(at)
    return out


def _both(monkeypatch, devices, run):
    """``run()`` with the host state and with the mps state; asserts where each evaluated."""
    out = []
    for mode in ("cpu", "mps"):
        monkeypatch.setenv("TM_METAL_STATE", mode)
        devices.clear()
        out.append(run())
        assert set(devices) == {mode}, (mode, set(devices))
    return out


def _ensembles():
    from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin

    # one per stage the step calls components at: none, MID (BAOAB), POST_STEP (rescaling), a barostat
    return {"nve": NVE(), "langevin": NVT(Langevin(0.02)), "bussi": NVT(Bussi(50.0)),
            "crescale": NPT(Langevin(0.02), CRescale(tau=100.0, anisotropic=True))}


@pytest.mark.parametrize("name", ["nve", "langevin", "bussi", "crescale"])
def test_md_state_on_mps_matches_host_state(tm, devices, monkeypatch, name):
    from turbomace.md import MD

    ats = _structures()
    md = MD(tm, ensemble=_ensembles()[name], timestep=0.5, log_interval=10, seed=3, noise="hash")
    host, dev = _both(monkeypatch, devices, lambda: md.run([a.copy() for a in ats], temperature=300, steps=40))
    for a, b in zip(host, dev):
        assert not b.failed and b.steps == 40
        np.testing.assert_allclose(b.atoms.positions, a.atoms.positions, atol=2e-4)
        np.testing.assert_allclose(b.atoms.get_velocities(), a.atoms.get_velocities(), atol=1e-5)
        np.testing.assert_allclose(b.atoms.cell.array, a.atoms.cell.array, atol=2e-4)
        assert b.atoms.positions.dtype == np.float64 and b.log["conserved"].dtype == np.float64
        np.testing.assert_allclose(b.log["conserved"], a.log["conserved"], atol=2e-4)
        np.testing.assert_allclose(b.log["temperature"], a.log["temperature"], rtol=1e-4)
        assert abs(b.energy - a.energy) < 2e-4


def test_md_state_on_mps_chunks_repeat_single_steps(tm, monkeypatch):
    """Speculative chunks (one sync per 16 steps) undo and replay steps that needed a rebuild: the trajectory, with the
    default (generator) noise, is the one-sync-per-step trajectory bit for bit, and two runs repeat bit for bit (the
    mps sums have a fixed order; the carried rounding of the positions is part of each snapshot)."""
    from turbomace.md import MD, NVT, Langevin

    monkeypatch.setenv("TM_METAL_STATE", "mps")
    at = _structures(1)[0]
    md = MD(tm, ensemble=NVT(Langevin(0.05)), timestep=1.0, log_interval=7, seed=5, skin=1.0)
    runs = {}
    for sync in ("1", "16", "16"):
        monkeypatch.setenv("TM_MD_SYNC", sync)
        r, st = md.run(at.copy(), temperature=600, steps=100, return_stats=True)
        runs.setdefault(sync, []).append((r, st))
    (one, _), = runs["1"]
    (a, st_a), (b, _) = runs["16"]
    assert st_a.replays > 0 and st_a.host_syncs < 100 and not one.failed
    for r in (a, b):
        assert np.array_equal(r.atoms.positions, one.atoms.positions)
        assert np.array_equal(r.atoms.get_velocities(), one.atoms.get_velocities())
        assert np.array_equal(r.log["conserved"], one.log["conserved"])


def test_relax_state_on_mps_matches_host_state(tm, devices, monkeypatch):
    from turbomace.relax import BFGS, FIRE, LBFGS, ExpCell, NoCell, Relaxation

    ats = _structures()
    for opt, cell in ((FIRE(), NoCell()), (LBFGS(), ExpCell()), (BFGS(), NoCell())):
        relax = Relaxation(tm, optimizer=opt, cell=cell)
        host, dev = _both(monkeypatch, devices, lambda: relax.run([a.copy() for a in ats], fmax=1e-9, steps=8))
        for a, b in zip(host, dev):
            assert b.steps == a.steps == 8 and not b.failed
            np.testing.assert_allclose(b.atoms.positions, a.atoms.positions, atol=2e-4)
            np.testing.assert_allclose(b.atoms.cell.array, a.atoms.cell.array, atol=2e-4)
            assert abs(b.energy - a.energy) < 2e-4


def test_metal_state_unsupported_and_size_gate(tm, devices, monkeypatch):
    """Runs the mps state does not cover keep the host state (auto) or raise (TM_METAL_STATE=mps); small batches
    keep the host state under auto."""
    import turbomace.md.driver as md_driver
    from turbomace.md import MD, NVE, NVT, NoseHooverChain
    from turbomace.relax import LBFGSLineSearch, Relaxation

    at = _structures(1)[0]
    monkeypatch.delenv("TM_METAL_STATE", raising=False)
    MD(tm, ensemble=NVE(), timestep=0.5).run(at.copy(), steps=2)
    assert set(devices) == {"cpu"}  # 64 atoms: below the size gate
    devices.clear()
    monkeypatch.setattr(md_driver, "MPS_STATE_ATOMS", 64)
    MD(tm, ensemble=NVE(), timestep=0.5).run(at.copy(), steps=2)
    assert set(devices) == {"mps"}
    devices.clear()
    MD(tm, ensemble=NVT(NoseHooverChain(tau=50.0)), timestep=0.5).run(at.copy(), steps=2)
    assert set(devices) == {"cpu"}  # extended coordinates: the float64 host state
    monkeypatch.setenv("TM_METAL_STATE", "mps")
    with pytest.raises(NotImplementedError, match="NoseHooverChain"):
        MD(tm, ensemble=NVT(NoseHooverChain(tau=50.0)), timestep=0.5).run(at.copy(), steps=2)
    with pytest.raises(NotImplementedError, match="LBFGSLineSearch"):
        Relaxation(tm, optimizer=LBFGSLineSearch()).run(at.copy(), steps=2)
    monkeypatch.setenv("TM_METAL_STATE", "gpu")
    with pytest.raises(ValueError, match="TM_METAL_STATE"):
        MD(tm, ensemble=NVE(), timestep=0.5).run(at.copy(), steps=2)


def test_compensated_drift_carries_rounding():
    """Float32 positions take each drift with its rounding carried (Kahan): pos + pos_lo follows the float64 sum,
    where plain float32 additions lose it; another in-place move of pos drops the carried part."""
    from types import SimpleNamespace

    from turbomace.md.stepper import compensated_drift

    rng = np.random.default_rng(0)
    x0 = rng.uniform(5.0, 40.0, (500, 3))
    v = rng.normal(scale=1e-4, size=(500, 3))
    st = SimpleNamespace(pos=torch.tensor(x0, dtype=torch.float32, device="mps"),
                         vel=torch.tensor(v, dtype=torch.float32, device="mps"), pos_ver=-1)
    st.pos_lo = torch.tensor(x0 - st.pos.cpu().numpy().astype(np.float64), dtype=torch.float32, device="mps")
    st.pos_ver = st.pos._version
    plain = st.pos.clone()
    ref = x0.copy()
    v32 = st.vel.cpu().numpy().astype(np.float64)
    for _ in range(2000):
        compensated_drift(st, 0.7)
        plain.add_(st.vel, alpha=0.7)
        ref += 0.7 * v32
    got = st.pos.cpu().numpy().astype(np.float64) + st.pos_lo.cpu().numpy()
    assert np.abs(got - ref).max() < 1e-7  # (h vel rounds in float32: ~1e-8 over 2000 drifts)
    assert np.abs(plain.cpu().numpy() - ref).max() > 1e-5
    st.pos.mul_(1.0)  # moved by something else: the carried part goes
    compensated_drift(st, 0.0)
    assert not st.pos_lo.any()


def test_mps_segment_sums_fixed_order():
    """Segments on mps (no segment_reduce, atomic index_add_): gathered fixed-order sums equal index_add_ on the host
    to float32 rounding and repeat bit for bit; sorted, unsorted, empty and single groups, row and matrix values."""
    from turbomace._segsum import Segments

    rng = np.random.default_rng(1)
    for counts in ([300], [5, 0, 17, 300, 1, 0], [1000] + [3] * 40):
        S = len(counts)
        h = np.repeat(np.arange(S), counts)
        for order in (h, rng.permutation(h)):
            idx = torch.tensor(order, device="mps")
            plans = [Segments(idx, S), Segments.from_host(idx, order, S)]
            if order is h:
                plans.append(Segments(idx, S, offsets=torch.tensor(np.r_[0, np.cumsum(counts)], device="mps")))
            for v in (rng.normal(size=len(order)), rng.normal(size=(len(order), 3, 3))):
                ref = torch.zeros((S,) + v.shape[1:], dtype=torch.float64).index_add_(0, torch.tensor(order),
                                                                                    torch.tensor(v))
                x = torch.tensor(v, dtype=torch.float32, device="mps")
                for seg in plans:
                    a, b = seg.sum(x).cpu(), seg.sum(x).cpu()
                    assert torch.equal(a, b) and seg.deterministic
                    np.testing.assert_allclose(a.double().numpy(), ref.numpy(), atol=1e-4)
            assert plans[0].sum(torch.ones(len(order), dtype=torch.int64, device="mps")).cpu().tolist() == counts


def test_mps_cells_reach_the_search(tm):
    """mps float32 cells give the search the same graph as host cells (a one-step mps-to-float64 host conversion
    returns zeros in torch 2.14: the cells were read as singular)."""
    from turbomace.neighbors import metal_neighbor_list

    at = _structures(1)[0]
    pos = torch.tensor(at.positions, dtype=torch.float32, device="mps")
    sp = torch.tensor(tm.species_of(at.numbers), dtype=torch.int32, device="mps")
    sy = torch.zeros(len(at), dtype=torch.int32, device="mps")
    cell64 = torch.tensor(at.cell.array[None])
    cell32 = cell64.to(torch.float32).to("mps")
    pbc = torch.tensor([[True] * 3])
    edges = [tm.prepare_graph_search(pos, sp, sy, c, pbc, 1, next_graph_version()) for c in (cell64, cell32)]
    assert edges[0] == edges[1] > 0
    m64 = metal_neighbor_list(pos, cell64[0], pbc[0], 4.5, sy.long())
    m32 = metal_neighbor_list(pos, cell32[0], pbc[0], 4.5, sy.long())
    assert torch.equal(m64[0].cpu(), m32[0].cpu()) and torch.equal(m64[2].cpu(), m32[2].cpu())


def test_md_state_on_mps_outputs_and_runaway(tm, devices, monkeypatch):
    """Trajectory frames, the callback, stress columns and a structure that blows up beside a healthy one (dropped,
    the survivor requeued from before the failing step with its carried position rounding) on the mps state, against
    the host state."""
    from turbomace.md import MD, NVT, Bussi

    ok, wild = _structures(2, seed=4)
    # about 50 A per step: beyond the runaway speed (10 A per step) at the first check
    wild.set_velocities(np.random.default_rng(7).normal(scale=1000.0, size=(len(wild), 3)))
    frames = []
    md = MD(tm, ensemble=NVT(Bussi(50.0)), timestep=0.5, log_interval=5, trajectory_interval=10, seed=3,
            noise="hash", log_stress=True)

    def run():
        frames.clear()
        with pytest.warns(UserWarning, match="blew up"):
            return md.run([ok.copy(), wild.copy()], temperature=300, steps=30, structure_ids=[0, 1],
                          callback=lambda f: frames.append((f.step, f.indices, f.conserved.copy())))

    seen = []
    (h_ok, h_wild), (d_ok, d_wild) = _both(monkeypatch, devices, lambda: (run(), seen.append(list(frames)))[0])
    host_frames, frames = seen
    assert d_wild.failed and not d_ok.failed and d_ok.steps == 30
    np.testing.assert_allclose(d_ok.atoms.positions, h_ok.atoms.positions, atol=2e-4)
    assert d_ok.trajectory.dtype == np.float64 and d_ok.trajectory.shape == h_ok.trajectory.shape
    np.testing.assert_allclose(d_ok.trajectory, h_ok.trajectory, atol=2e-4)
    np.testing.assert_allclose(d_ok.log["stress"], h_ok.log["stress"], atol=1e-4)
    np.testing.assert_allclose(d_ok.log["conserved"], h_ok.log["conserved"], atol=2e-4)
    assert [f[:2] for f in frames] == [f[:2] for f in host_frames]
    for a, b in zip(frames, host_frames):
        np.testing.assert_allclose(a[2], b[2], atol=2e-4)


def test_relax_state_on_mps_plain_refills(tm, devices, monkeypatch):
    """The refill that harvests finished structures at once (TM_REFILL_FAST=0) on the mps state."""
    from turbomace.relax import FIRE, Relaxation

    monkeypatch.setenv("TM_REFILL_FAST", "0")
    ats = _structures(3, seed=6)
    relax = Relaxation(tm, optimizer=FIRE(), refill="eager", max_systems=2)
    host, dev = _both(monkeypatch, devices, lambda: relax.run([a.copy() for a in ats], fmax=1e-9, steps=6))
    for a, b in zip(host, dev):
        assert a.steps == b.steps == 6
        np.testing.assert_allclose(b.atoms.positions, a.atoms.positions, atol=2e-4)
        assert abs(b.energy - a.energy) < 2e-4
