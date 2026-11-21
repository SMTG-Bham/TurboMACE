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


@pytest.mark.parametrize("mode", ["nve", "langevin", "langevin_com"])
def test_fused_md_halves_match_torch(mode):
    from turbomace._segsum import Segments

    dev = torch.device("cuda")
    counts = [64, 60, 7, 135]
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
    lang, com = mode != "nve", mode == "langevin_com"
    for _ in range(3):
        pos0, vel0, F, E, W = rnd(N, 3) * 5, rnd(N, 3) * 0.1, rnd(N, 3), rnd(S), rnd(S, 3, 3)
        noise = rnd(N, 3)
        anchor = pos0 + rnd(N, 3) * 0.01
        # second half kick and the step counter
        v = vel0.clone().addcmul_(F, inv[:, None], value=half)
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
        scratch = torch.zeros(2 * S, **F64)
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
        core.md_pre(a, stream)
        p, v = pos0.clone(), vel0.clone()
        v.addcmul_(F, inv[:, None], value=half)
        if lang:
            p.add_(v, alpha=half)
            v.mul_(c1).addcmul_(noise, sigma)
            if com:
                v.sub_((seg.sum(mass[:, None] * v) / total[:, None])[system])
            p.add_(v, alpha=half)
        else:
            p.add_(v, alpha=dt)
        bound = 2.0 * torch.linalg.vector_norm(p - anchor, dim=-1).amax() + extra
        assert _bits(p, pv) == 0 and _bits(v, vv) == 0
        assert abs(float(chk[1, 0]) - float(bound)) <= 4e-16 * float(bound) and float(chk[1, 1]) == 0.0
        assert int(slot) == 2 and int(ticket) == 0
        assert _bits(ring[1, :3 * N], pos0) == 0 and _bits(ring[1, 3 * N:6 * N], vel0) == 0
        assert _bits(ring[1, 6 * N:9 * N], F) == 0 and _bits(ring[1, 9 * N:9 * N + S], E) == 0
        assert _bits(ring[1, 9 * N + S:], W) == 0
        # a non-finite force is reported through the probe
        Fv[3, 1] = float("nan")
        slot.fill_(0)
        core.md_pre(a, stream)
        assert not np.isfinite(float(chk[0, 1]))
