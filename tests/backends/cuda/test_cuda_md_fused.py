"""The fused integrator kernels of the MD step graphs (cpp/src/cuda/cuda_md.cu, TM_MD_FUSED) against the torch kernels
they replace, stage by stage: every output bit for bit (the skin bound within a rounding of ``vector_norm``)."""

import numpy as np
import pytest
import torch

import turbomace._core as core
from support.devices import cuda_available

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (cuda_available() and hasattr(core, "md_pre")),
    reason="needs CUDA build and device")]

F64 = dict(dtype=torch.float64, device="cuda")


def _bits(a, b):
    return int((a.reshape(-1).contiguous().view(torch.int64) != b.reshape(-1).contiguous().view(torch.int64)).sum())


@pytest.mark.parametrize("mode", ["nve", "langevin", "langevin_com", "split", "langevin_split", "langevin_com_split"])
def test_fused_md_halves_match_torch(mode):
    from turbomace._segsum import Segments

    dev = torch.device("cuda")
    split = mode.endswith("split")
    if mode == "split" and (torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0)):
        pytest.skip("SM100 NVE split")
    counts = [4097] if split else [64, 60, 7, 1080, 135, 257, 1025, 4096]
    S, N = len(counts), sum(counts)
    offs = torch.tensor([0] + list(np.cumsum(counts)), dtype=torch.int64, device=dev)
    system = torch.repeat_interleave(torch.arange(S, device=dev), torch.tensor(counts, device=dev))
    g = torch.Generator(device=dev).manual_seed(5)
    rnd = lambda *shape: torch.randn(*shape, generator=g, **F64)  # noqa: E731
    mass = torch.rand(N, generator=g, **F64) * 10 + 1
    inv = 1.0 / mass
    seg = Segments(system, S, offsets=offs)
    total = seg.sum(mass)
    half, dt, c1 = 0.5 * 0.01018, 0.01018, float(np.exp(-0.01))
    kt = torch.rand(S, generator=g, **F64) * 0.05 + 0.01
    sigma = torch.sqrt((1 - c1 ** 2) * kt[system] * inv)[:, None].contiguous()
    stream = torch.cuda.current_stream().cuda_stream
    lang, com = mode.startswith("langevin"), mode.startswith("langevin_com")
    for _ in range(3):
        pos0, vel0, F, E, W = rnd(N, 3) * 5, rnd(N, 3) * 0.1, rnd(N, 3), rnd(S), rnd(S, 3, 3)
        noise = rnd(N, 3)
        anchor = pos0 + rnd(N, 3) * 0.01
        # second half kick and the step counter
        v = vel0.clone().add_(F * inv[:, None] * half)
        v2, ns = vel0.clone(), torch.zeros((), dtype=torch.int64, device=dev)
        core.md_post(N, half, v2.data_ptr(), F.data_ptr(), inv.data_ptr(), ns.data_ptr(), stream)
        assert _bits(v, v2) == 0 and int(ns) == 1
        # first half: snapshot, kick, drifts, noise, centre of mass, bound
        blobN = 9 * N + S + 9 * S
        blob = torch.zeros(blobN, **F64)
        ring = torch.zeros(3, blobN, **F64)
        slot = torch.ones(1, dtype=torch.int64, device=dev)
        pv, vv, Fv = (blob[i * 3 * N:(i + 1) * 3 * N].view(N, 3) for i in range(3))
        Ev, Wv = blob[9 * N:9 * N + S], blob[9 * N + S:].view(S, 3, 3)
        for dst, src in ((pv, pos0), (vv, vel0), (Fv, F), (Ev, E), (Wv, W)):
            dst.copy_(src)
        chk = torch.zeros(3, 2, **F64)
        extra = torch.zeros((), **F64)
        scratch = torch.zeros(5 * 17 if split else 2 * S, **F64)
        ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        a = core.MdPreArgs()
        a.n_atoms, a.n_systems, a.blob_numel, a.has_w = N, S, blobN, 1
        a.langevin, a.fix_com = int(lang), int(com)
        a.half, a.dt, a.c1 = half, dt, c1
        a.offsets = offs.data_ptr()
        a.pos, a.vel, a.forces, a.energy, a.virial = (t.data_ptr() for t in (pv, vv, Fv, Ev, Wv))
        a.ring, a.slot = ring.data_ptr(), slot.data_ptr()
        a.inv_mass, a.mass, a.total_mass = inv.data_ptr(), mass.data_ptr(), total.data_ptr()
        a.sigma, a.noise, a.anchor, a.extra = sigma.data_ptr(), noise.data_ptr(), anchor.data_ptr(), extra.data_ptr()
        a.chk, a.scratch, a.ticket = chk.data_ptr(), scratch.data_ptr(), ticket.data_ptr()
        if split:
            core.md_pre_split(a, 17, stream)
        else:
            core.md_pre(a, stream)
        p, v = pos0.clone(), vel0.clone()
        v.add_(F * inv[:, None] * half)
        if lang:
            p.add_(v * half)
            v.mul_(c1).add_(noise * sigma)
            if com:
                exact = v - (seg.sum(mass[:, None] * v) / total[:, None])[system]
                vs = v.clone()
                core.md_com(S, offs.data_ptr(), mass.data_ptr(), total.data_ptr(), v.data_ptr(), stream)
                torch.testing.assert_close(v, exact, rtol=0, atol=1e-15)
                if S == 1:  # a block per chunk of atoms: the same bits
                    many, sums = vs.clone(), torch.empty(3 * 17, **F64)
                    core.md_com_split(N, mass.data_ptr(), total.data_ptr(), many.data_ptr(), sums.data_ptr(), stream)
                    assert _bits(many, v) == 0
            p.add_(v * half)
        else:
            p.add_(v * dt)
        bound = 2.0 * torch.linalg.vector_norm(p - anchor, dim=-1).amax() + extra
        assert _bits(p, pv) == 0 and _bits(v, vv) == 0
        assert abs(float(chk[1, 0]) - float(bound)) <= 4e-16 * float(bound) and float(chk[1, 1]) == 0.0
        assert int(slot) == 2 and int(ticket) == 0
        assert _bits(ring[1, :3 * N], pos0) == 0 and _bits(ring[1, 3 * N:6 * N], vel0) == 0
        assert _bits(ring[1, 6 * N:9 * N], F) == 0 and _bits(ring[1, 9 * N:9 * N + S], E) == 0
        assert _bits(ring[1, 9 * N + S:], W) == 0
        # a non-finite force is reported through the probe
        Fv[-1, 1] = float("nan")
        slot.fill_(0)
        if split:
            core.md_pre_split(a, 17, stream)
        else:
            core.md_pre(a, stream)
        assert not np.isfinite(float(chk[0, 1]))


@pytest.mark.parametrize("fix_com", [False, True])
def test_single_nve_setup(fix_com, monkeypatch):
    """Single-system NVE keeps the CUDA masses and can use both fused halves."""
    from turbomace.md import NVE
    from turbomace.md._stepgraph import StepGraph
    from turbomace.md.driver import _Batch, _Item
    from turbomace.md.stepper import MDStepper

    if torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 single-system NVE")
    monkeypatch.setenv("TM_MD_FUSED", "1")
    n = 512
    masses = np.random.default_rng(896).uniform(1.0, 230.0, n)
    item = _Item(0, np.ones(n, dtype=int), np.zeros((n, 3)), np.zeros((n, 3)), masses,
                 20.0 * np.eye(3), np.ones(3, dtype=bool), 0.03, 3 * (n - int(fix_com)), com=fix_com)
    cfg = dict(fix_com=fix_com, dt=0.1, timestep=1.0, seed=1, hash_noise=False, ensemble=NVE())
    b = _Batch([item], torch.device("cuda"), lambda z: z - 1, cfg)
    assert _bits(b.inv_mass, 1.0 / b.mass) == 0
    assert _bits(b.total_mass, b.segments.sum(b.mass)) == 0
    assert b.system32.dtype == torch.int32
    assert torch.equal(b.system32, b.system.to(torch.int32))
    assert b.com_mask is None
    graph = StepGraph(b, MDStepper(cfg["ensemble"]), 4, 6.0)
    assert graph.fused_pre and graph.fused_post


def test_nve_checks_and_log():
    from types import SimpleNamespace

    from ase.units import GPa, kB
    from turbomace._segsum import Segments
    from turbomace.md import driver, integrators

    if torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 single-system NVE")
    n = 4097
    rng = torch.Generator(device="cuda").manual_seed(896)
    vel = torch.randn(n, 3, generator=rng, **F64)
    b = SimpleNamespace(vel=vel, pos=vel.clone(), mass=torch.rand(n, generator=rng, **F64),
                        n_atoms=n, energy=torch.tensor([2.5], **F64), dt=1., md_core=core,
                        volume=torch.tensor([72.], **F64), forces=vel.clone(),
                        W=torch.randn(1, 3, 3, generator=rng, **F64),
                        segments=Segments(torch.zeros(n, dtype=torch.long, device="cuda"), 1, sorted=True),
                        items=[SimpleNamespace(dof=3*n, kt=0.03)])
    row = driver._nve_row(b, {"kB": kB, "GPa": GPa})
    k = integrators.kinetic_energy(vel, b.mass, b.segments, 1)
    expected = torch.stack([b.energy, k, 2*k / (3*n*kB),
                            integrators.pressure(k, b.W.diagonal(dim1=1, dim2=2).sum(1), b.volume) / GPa,
                            b.volume, b.energy + k, torch.tensor([0.03], **F64) / kB], 1)
    torch.testing.assert_close(row, expected, rtol=2e-15, atol=1e-14)
    checks = torch.arange(34, **F64)
    status = driver._step_status(b, checks)
    np.testing.assert_array_equal(status[:-1], np.arange(34))
    assert status[-1] == pytest.approx(float(torch.linalg.vector_norm(vel, dim=1).amax()), rel=1e-15)
    vel.zero_()
    for x in (0., driver._RUNAWAY_STEP, driver._RUNAWAY_STEP + 1e-4, -np.inf, np.nan):
        vel[-1, 0] = x
        flags = driver._nve_flags(b, final=True)
        assert not flags[0].item()
        assert flags[1].item() == (not (abs(x) <= driver._RUNAWAY_STEP))
        if np.isnan(x):
            assert np.isnan(driver._step_status(b, checks)[-1])
    for t in (b.energy, b.forces[0, 0], b.forces[-1, -1]):
        for x in (torch.finfo(torch.float64).max, -np.inf, np.inf, np.nan):
            t.fill_(x)
            assert driver._bad_of(b).item() == (not np.isfinite(x))
        t.zero_()


def test_runs_share_the_memory_of_their_graphs(monkeypatch):
    """Runs whose step graphs hold torch's operations: the later ones allocate nothing, and all are the same run."""
    from support.helpers import make_model, sample_structures

    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD, NPT, CRescale, Langevin

    monkeypatch.setenv("TM_MD_GRAPH", "1")
    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda")
    atoms = [s for s in sample_structures() if s.pbc.all()][0]
    md = MD(tm, ensemble=NPT(Langevin(), CRescale()), timestep=0.2, seed=7, log_interval=10)
    held, runs = [], []
    for _ in range(5):
        out, stats = md.run([atoms], steps=40, temperature=300., return_stats=True)
        assert not out[0].failed and stats.graph_captures and stats.graph_steps
        runs.append(out[0].atoms.positions)
        held.append(torch.cuda.memory_reserved())
    assert held[1] == held[-1], held
    assert all(np.array_equal(runs[0], x) for x in runs)


def test_single_nve_native_sum_and_counters():
    """The compact path must preserve single-system reduction order and step numbering."""
    if torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 single-system NVE")
    gen = torch.Generator(device="cuda").manual_seed(896)
    with torch.cuda.stream(torch.cuda.Stream()):
        stream = torch.cuda.current_stream().cuda_stream
        slot = torch.full((1,), 77, dtype=torch.int64, device="cuda")
        current = torch.zeros((), dtype=torch.int64, device="cuda")
        core.md_begin(slot.data_ptr(), current.data_ptr(), 2**32 + 1, stream)
        assert slot.item() == 0 and current.item() == 2**32 + 1
        scratch = torch.empty(256, dtype=torch.uint8, device="cuda")
        for n in (1, 257, 512, 4097, 32768):
            v = torch.randn(n, generator=gen, **F64)
            offsets = torch.tensor([0, n], device="cuda", dtype=torch.int64)
            out = torch.empty(1, **F64)
            args = v.data_ptr(), offsets.data_ptr(), out.data_ptr(), scratch.data_ptr()
            assert not core.md_sum(*args, 0, stream)
            assert core.md_sum(*args, scratch.numel(), stream)
            expected = torch.segment_reduce(v, "sum", offsets=offsets, axis=0, unsafe=True)
            assert _bits(out, expected) == 0


def test_native_sum_without_offsets(monkeypatch):
    """The atomic tensor control has no segment offsets for CUB."""
    from turbomace import _segsum
    from turbomace.md import NVE
    from turbomace.md.driver import _Batch, _Item

    if torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 single-system NVE")
    monkeypatch.setenv("TM_MD_FUSED", "1")
    monkeypatch.setattr(_segsum, "_ENABLED", False)
    n = 512
    item = _Item(0, np.ones(n, dtype=int), np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n),
                 20.0 * np.eye(3), np.ones(3, dtype=bool), 0.03, 3 * n, com=False)
    cfg = dict(fix_com=False, dt=0.1, timestep=1.0, seed=1, hash_noise=False, ensemble=NVE())
    b = _Batch([item], torch.device("cuda"), lambda z: z - 1, cfg)
    assert b.md_reduction is None and b.total_mass.item() == n


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA graphs")
def test_md_stretch_periodic_images_and_distinct_atoms():
    # The second system has a single atom. Its self-image can move with
    # the cell, but a displacement of that atom cannot shorten the pair.
    cell = torch.eye(3, **F64).repeat(2, 1, 1) * 6.6
    inv = torch.linalg.inv(cell)
    system = torch.tensor([0, 0, 0, 1], device="cuda", dtype=torch.int64)
    pos = torch.tensor([[1., 0., 0.], [1.1, 0., 0.], [0.9, 0., 0.], [-3., 0., 0.]], **F64)
    anchor = torch.zeros_like(pos)
    out = torch.empty(2, **F64)

    def bound(current):
        core._md_stretch(4, 2, 6.5, pos.data_ptr(), anchor.data_ptr(), system.data_ptr(), inv.data_ptr(),
                         cell.data_ptr(), current.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream)
        return out.cpu().numpy()

    rot = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], **F64)
    rotated = cell @ rot
    np.testing.assert_allclose(bound(rotated), [.2, 0.], atol=1.e-9)
    rotated[1, 0, 1] = 5.9  # image absent at radius 6.5 now inside the cutoff 6
    assert bound(rotated)[1] > .5
    pos[0, 1] += 6.6  # one atom changed its image independently
    assert bound(cell)[0] > .5
    for x in (float("nan"), float("inf"), 1.e-10):
        bad = cell.clone()
        bad[0, 0, 0] = x
        assert not bound(bad)[0] < .5
    pos[0, 1] = float("nan")
    assert not bound(cell)[0] < .5
