"""CUDA-graph replay of the integrator half of an MD step inside a speculative chunk (round 6, ``TM_MD_GRAPH``).

A small system's MD step is bound by the host: the integrator, the skin check and the chunk's snapshot are ~60
tiny kernels issued from Python (0.4-0.6 ms per step, against 0.04-0.1 ms of GPU time), next to the engine call
(itself a graph replay). :class:`StepGraph` captures the two halves of a step around the force evaluation:

* ``pre`` (graph): copy the state into the chunk's snapshot ring, ``before_forces`` (pre-step components, half kick,
  drift, the thermostat's noise), the skin bound and the probe of the evaluation before it into the check ring;
* ``post`` (graph): ``after_forces`` (half kick, post-step components) and the step counter.

The engine call runs in between as before; its outputs are copied into static buffers the graphs read. The kernels
are the ones the eager step launches, in the same order, on the same values (the step number is a device counter
instead of a Python integer, ``torch.randn`` draws from the batch's generator registered with the graphs), so the
trajectory is that of ``TM_MD_GRAPH=0``, bit for bit; only the host launches change. A run keeps the graphs per
batch. Anything the capture cannot take (a component not marked ``graph_safe``, an error while capturing) leaves the
driver on the eager chunk. A step alone (``k = 1``) uses the same graphs (``TM_MD_GRAPH_SINGLE``) and the engine writes its results straight into the
static buffers (``TM_STATIC_IO``).
"""

from __future__ import annotations

import torch

from .. import _graphed  # noqa: F401  (the step graphs' switch is TM_MD_GRAPH: md.driver._step_graph_on)

_F64 = torch.float64


class StepGraph:
    """The captured halves of a step of batch ``b`` (see the module docstring); ``K`` is the longest chunk."""

    def __init__(self, b, stepper, K: int, r_list: float):
        dev = b.pos.device
        self.b, self.stepper, self.K, self.r_list = b, stepper, K, r_list
        N, S = b.pos.shape[0], b.S
        z = lambda *shape, dt=_F64: torch.zeros(shape, dtype=dt, device=dev)  # noqa: E731
        # the state a step reads and a chunk may undo (positions, velocities, forces, energy, virial) lives in one
        # buffer, so a snapshot is one copy; the batch keeps views of it
        nW = 9 * S if b.W is not None else 0
        self.blob = z(9 * N + S + nW)
        o = 0
        views = []
        for shape in ((N, 3), (N, 3), (N, 3), (S,)) + (((S, 3, 3),) if nW else ()):
            n = 1
            for s in shape:
                n *= s
            views.append(self.blob[o:o + n].view(shape))
            o += n
        self.pos_v, self.vel_v, self.Fs, self.Es = views[:4]
        self.Ws = views[4] if nW else None
        self.outputs = (self.Es, self.Fs, self.Ws)  # the engine writes its results here directly (static IO)
        self.pos_v.copy_(b.pos)
        self.vel_v.copy_(b.vel)
        b.pos, b.vel = self.pos_v, self.vel_v
        self.ring = z(K, self.blob.numel())
        self.chk = z(K, 2)
        self.anchor, self.extra = z(N, 3), z()
        self.nstep, self.slot = z(dt=torch.int64), z(1, dt=torch.int64)
        self.nl_version = None
        self.pre_g = self.post_g = None
        self.pool = torch.cuda.graph_pool_handle()
        self._init_fused(b, stepper)

    def _init_fused(self, b, stepper):
        """TM_MD_FUSED: the halves as the fused kernels of ``cuda_md.cu`` when the ensemble is plain velocity Verlet
        (optionally with Langevin noise from the batch generator and centre-of-mass removal) on a batch without
        constraints, systems of at most ``_FUSED_MAX_ATOMS`` atoms; a half that has components of its own (the
        thermostats acting after the step) stays on the torch kernels."""
        self.fused_pre = self.fused_post = False
        self.args = None
        if not _fused_on() or b.constraints is not None or b.kt_schedule is not None:
            return  # (a moving target temperature, #127: the torch kernels recompute the noise scale each step)
        try:
            from .. import _core
            from .thermostats import Langevin
            from .component import Stage

            if not hasattr(_core, "md_pre"):
                return
            at = stepper.at
            mid = at[Stage.MID]
            pre_ok = not at[Stage.PRE_STEP] and not at[Stage.AFTER_KICK] and b.com_mask is None
            lang = None
            if mid:
                pre_ok = (pre_ok and len(mid) == 1 and type(mid[0][1]) is Langevin and not b.hash_noise
                          and b.gen is not None and stepper.split_drift)
                lang = mid[0][1] if pre_ok else None
            offs = b.segments.offsets
            counts = b.counts
            pre_ok = (pre_ok and offs is not None and b.segments.perm is None and len(counts) > 0
                      and max(counts) <= _FUSED_MAX_ATOMS)
            self.fused_post = not at[Stage.POST_STEP]
            if not pre_ok:
                return
            N, S = self.pos_v.shape[0], b.S
            a = _core.MdPreArgs()
            a.n_atoms, a.n_systems, a.blob_numel = N, S, self.blob.numel()
            a.has_w = int(self.Ws is not None)
            a.langevin, a.fix_com = int(lang is not None), int(bool(b.fix_com))
            a.half, a.dt = 0.5 * b.dt, b.dt
            self.noise = torch.zeros((N, 3), dtype=_F64, device=b.pos.device)
            self.scratch = torch.zeros(2 * S, dtype=_F64, device=b.pos.device)
            self.ticket = torch.zeros(1, dtype=torch.int32, device=b.pos.device)
            sigma = None
            if lang is not None:
                a.c1, sigma = lang.scales(b)
                a.sigma = sigma.data_ptr()
                a.noise = self.noise.data_ptr()
            a.offsets = offs.data_ptr()
            a.pos, a.vel, a.forces, a.energy = (t.data_ptr() for t in (self.pos_v, self.vel_v, self.Fs, self.Es))
            a.virial = self.Ws.data_ptr() if self.Ws is not None else 0
            a.ring, a.slot = self.ring.data_ptr(), self.slot.data_ptr()
            a.inv_mass, a.mass, a.total_mass = b.inv_mass.data_ptr(), b.mass.data_ptr(), b.total_mass.data_ptr()
            a.anchor, a.extra = self.anchor.data_ptr(), self.extra.data_ptr()
            a.chk, a.scratch, a.ticket = self.chk.data_ptr(), self.scratch.data_ptr(), self.ticket.data_ptr()
            self.args, self.lang = a, lang
            self.fused_pre = True
            self._keep = (offs, sigma, b.inv_mass, b.mass, b.total_mass)  # the pointers stay valid
        except Exception:  # not available in this build: the torch kernels
            self.fused_pre = self.fused_post = False
            self.args = None

    # ------------------------------------------------------------------ the bodies
    def _pre(self):
        if self.fused_pre:
            b = self.b
            b.nstep = self.nstep
            if self.lang is not None:
                self.noise.normal_(0.0, 1.0, generator=b.gen)
            _core_md_pre(self.args, torch.cuda.current_stream(b.pos.device).cuda_stream)
            return
        b, i = self.b, self.slot
        self.ring.index_copy_(0, i, self.blob[None])
        probe = self.Es.sum() + self.Fs.sum()
        b.nstep = self.nstep
        self.stepper.before_forces(b)
        bound = 2.0 * torch.linalg.vector_norm(b.pos - self.anchor, dim=-1).amax() + self.extra
        self.chk.index_copy_(0, i, torch.stack([bound, probe])[None])
        self.slot += 1

    def _post(self):
        b = self.b
        b.nstep = self.nstep
        if self.fused_post:
            from .. import _core

            _core.md_post(self.pos_v.shape[0], 0.5 * b.dt, self.vel_v.data_ptr(), self.Fs.data_ptr(),
                          b.inv_mass.data_ptr(), self.nstep.data_ptr(),
                          torch.cuda.current_stream(b.pos.device).cuda_stream)
            return
        self.stepper.after_forces(b)
        self.nstep += 1

    # ------------------------------------------------------------------ capture
    def _capture(self, body):
        b = self.b
        cur = torch.cuda.current_stream(b.pos.device)
        side = torch.cuda.Stream(b.pos.device)
        side.wait_stream(cur)
        g = torch.cuda.CUDAGraph()
        if b.gen is not None:
            g.register_generator_state(b.gen)
        with torch.cuda.stream(side):
            g.capture_begin(pool=self.pool, capture_error_mode="thread_local")
            try:
                body()
            finally:
                g.capture_end()
        cur.wait_stream(side)
        return g

    def _warm(self):
        """Run both halves eagerly once on a copy of the state (lazy kernels, cached constants, cuBLAS handles),
        then put the state, counters and the generator back."""
        b = self.b
        pos, vel = b.pos.clone(), b.vel.clone()
        gst = b.gen.get_state() if b.gen is not None else None
        self.slot.zero_()
        self.nstep.fill_(1)
        side = torch.cuda.Stream(b.pos.device)
        side.wait_stream(torch.cuda.current_stream(b.pos.device))
        with torch.cuda.stream(side):
            self._pre()
            self._post()
        torch.cuda.current_stream(b.pos.device).wait_stream(side)
        torch.cuda.synchronize(b.pos.device)
        b.pos.copy_(pos)
        b.vel.copy_(vel)
        if gst is not None:
            b.gen.set_state(gst)

    def ready(self):
        if self.pre_g is None:
            b = self.b
            gst = b.gen.get_state() if b.gen is not None else None
            self._warm()
            self.pre_g = self._capture(self._pre)
            self.post_g = self._capture(self._post)
            if gst is not None:
                b.gen.set_state(gst)

    # ------------------------------------------------------------------ per-chunk use
    def begin(self, b):
        """Make the batch's state the graphs' static buffers and start a chunk at step ``b.step``."""
        if b.forces is not self.Fs:
            self.Fs.copy_(b.forces)
            self.Es.copy_(b.energy)
            if self.Ws is not None:
                self.Ws.copy_(b.W)
            b.forces, b.energy = self.Fs, self.Es
            if self.Ws is not None:
                b.W = self.Ws
        if b.nl is not None and b.nl["version"] != self.nl_version:
            self._set_ref(b)
            self.nl_version = b.nl["version"]
        self.ready()
        self.slot.zero_()
        self.nstep.fill_(b.step + 1)

    def _set_ref(self, b):
        """The skin bound's reference for the current list: ``bound = 2 max|x - anchor| + extra`` (the values
        :func:`turbomace.neighbors.skin_bound` keeps for a fixed cell)."""
        ref = b.nl["ref"]
        if ref["mode"] == "strain":
            self.anchor.copy_(torch.einsum("ni,nij->nj", ref["frac"], b.cell[ref["system"]]))
            self.extra.zero_()  # the cell is the one of the reference (a fixed cell, see skin_bound): no strain term
        else:
            self.anchor.copy_(ref["pos"])
            self.extra.zero_()

    def pre(self):
        self.pre_g.replay()

    def post(self):
        self.post_g.replay()

    def checks(self, k):
        """The chunk's ``(bound, probe)`` pairs of its first ``k`` steps, flattened (device)."""
        return self.chk[:k].reshape(-1)

    def restore(self, b, j):
        """The state before step ``j`` of the chunk (it was snapshotted by that step's ``pre``)."""
        self.blob.copy_(self.ring[j])
        b.forces, b.energy = self.Fs, self.Es
        if self.Ws is not None:
            b.W = self.Ws


_FUSED_MAX_ATOMS = 1280  # one block per system in the fused pre kernel (neutral at 1080 atoms): longer systems keep the torch kernels


def _fused_on():
    """``TM_MD_FUSED``: the integrator halves of the step graphs as the fused kernels of ``cuda_md.cu`` (default on;
    ``0`` for the torch kernels, A/B; trajectories are the same bit for bit)."""
    import os

    return not os.environ.get("TM_MD_FUSED", "").strip().startswith("0")


def _core_md_pre(args, stream):
    from .. import _core

    _core.md_pre(args, stream)
