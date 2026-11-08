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
driver on the eager chunk.
"""

from __future__ import annotations

import torch

from .. import _graphed  # noqa: F401  (shares the module's TM_PY_GRAPH switch semantics: see enabled())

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

    # ------------------------------------------------------------------ the bodies
    def _pre(self):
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
            eps = torch.linalg.matrix_norm(torch.matmul(ref["cinv"], b.cell - ref["cell"])).amax()
            self.extra.copy_(eps * self.r_list)
        else:
            self.anchor.copy_(ref["pos"])
            self.extra.zero_()

    def pre(self):
        self.pre_g.replay()

    def post(self):
        self.post_g.replay()

    def after_eval(self, b):
        """Copy the engine's outputs into the static buffers the graphs read."""
        self.Es.copy_(b.energy)
        self.Fs.copy_(b.forces)
        b.energy, b.forces = self.Es, self.Fs
        if self.Ws is not None:
            self.Ws.copy_(b.W)
            b.W = self.Ws

    def checks(self, k):
        """The chunk's ``(bound, probe)`` pairs of its first ``k`` steps, flattened (device)."""
        return self.chk[:k].reshape(-1)

    def restore(self, b, j):
        """The state before step ``j`` of the chunk (it was snapshotted by that step's ``pre``)."""
        self.blob.copy_(self.ring[j])
        b.forces, b.energy = self.Fs, self.Es
        if self.Ws is not None:
            b.W = self.Ws
