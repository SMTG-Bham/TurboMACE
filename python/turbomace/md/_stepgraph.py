"""CUDA-graph replay of the integrator half of an MD step inside a speculative chunk (``TM_MD_GRAPH``).

A small system's MD step is bound by the host: the integrator, the skin check and the chunk's snapshot are ~60
tiny kernels issued from Python (host time well above the GPU time), next to the engine call
(itself a graph replay). :class:`StepGraph` captures the two halves of a step around the force evaluation:

* ``pre`` (graph): copy the state into the chunk's snapshot ring, ``before_forces`` (pre-step components, half kick,
  drift, the thermostat's noise), the skin bound and the probe of the evaluation before it into the check ring;
* ``post`` (graph): ``after_forces`` (half kick, post-step components) and the step counter.

The engine call runs in between as before; its outputs are copied into static buffers the graphs read. The kernels
are the ones the eager step launches, in the same order, on the same values (the step number is a device counter
instead of a Python integer, ``torch.randn`` draws from the batch's generator registered with the graphs), so the
integrator is unchanged. Selective stretch checks can change the neighbour rebuild steps and summation order.
A run keeps the graphs per batch. Anything the capture cannot take (a component not marked ``graph_safe``, an error while capturing) leaves the
driver on the eager chunk. A step alone (``k = 1``) uses the same graphs (``TM_MD_GRAPH_SINGLE``) and the engine writes its results straight into the
static buffers (``TM_STATIC_IO``).
"""

from __future__ import annotations

import os

import torch

from .. import _graphed  # capture(); the step graphs' switch is TM_MD_GRAPH (md.driver._step_graph_on)
from ..neighbors import carried_reference
from . import integrators as integ

_F64 = torch.float64


def md_backend(device):
    """Resolve raw MD entry points once per batch, before any graph capture."""
    if device.type != "cuda":
        return None
    if torch.version.hip is None:
        from .. import _core

        return _core
    if os.environ.get("TM_HIP_MD_FUSED") != "1" or not _fused_on():
        return None
    from .._hip_backend import check_tensor_runtime, load_backend

    backend = load_backend()
    if not getattr(backend, "has_experimental_md", False):
        return None
    check_tensor_runtime(backend, torch, device.index)
    return backend


class StepGraph:
    """The captured halves of a step of batch ``b`` (see the module docstring); ``K`` is the longest chunk."""

    def __init__(self, b, stepper, K: int, r_list: float):
        dev = b.pos.device
        self.b, self.stepper, self.K, self.r_list = b, stepper, K, r_list
        N, S = b.pos.shape[0], b.S
        z = lambda *shape, dt=_F64: torch.zeros(shape, dtype=dt, device=dev)  # noqa: E731
        # the state a step reads and a chunk may undo (positions, velocities, forces, energy, virial; with a barostat
        # the cell and volume; the components' float64 state) lives in one buffer, so a snapshot is one
        # copy; the batch keeps views of it. Components' state of other dtypes has a ring of its own.
        # a periodic batch always gets the virial buffer: MonteCarloBarostat asks for the virial at log steps only
        nW = 9 * S if (b.W is not None or b.any_periodic) else 0
        self.var_cell = bool(stepper.varies_cell)
        shapes = [(N, 3), (N, 3), (N, 3), (S,)] + ([(S, 3, 3)] if nW else [])
        if self.var_cell:
            shapes += [(S, 3, 3), (S,)]
        self.state_keys = [(k, name) for k, c in enumerate(b.comps) for name in sorted(c.state_tags)]
        f64_keys = [kn for kn in self.state_keys if b.comp_state[kn[0]][kn[1]].dtype == _F64]
        shapes += [tuple(b.comp_state[k][name].shape) for k, name in f64_keys]
        sizes = []
        for shape in shapes:
            n = 1
            for d in shape:
                n *= d
            sizes.append(n)
        self.blob = z(sum(sizes))
        views, o = [], 0
        for shape, n in zip(shapes, sizes):
            views.append(self.blob[o:o + n].view(shape))
            o += n
        self.pos_v, self.vel_v, self.Fs, self.Es = views[:4]
        i = 4
        self.Ws = None
        if nW:
            self.Ws, i = views[4], 5
        self.cell_v = self.vol_v = None
        if self.var_cell:
            self.cell_v, self.vol_v, i = views[i], views[i + 1], i + 2
        self.state_v = dict(zip(f64_keys, views[i:]))
        self.tail = 9 * N + S + nW  # the cell, volume and component state follow (the fused pre kernel's snapshot
        # copies the blob up to here; _pre copies the rest)
        for kn in self.state_keys:  # the other dtypes: own buffers and rings (snapshot with the blob)
            if kn not in self.state_v:
                t = b.comp_state[kn[0]][kn[1]]
                self.state_v[kn] = torch.zeros_like(t)
        self.other_keys = [kn for kn in self.state_keys if kn not in f64_keys]
        self.other_rings = {kn: torch.zeros((K,) + tuple(self.state_v[kn].shape), dtype=self.state_v[kn].dtype,
                                            device=dev) for kn in self.other_keys}
        self.outputs = (self.Es, self.Fs, self.Ws)  # the engine writes its results here directly (static IO)
        self.pos_v.copy_(b.pos)
        self.vel_v.copy_(b.vel)
        b.pos, b.vel = self.pos_v, self.vel_v
        self._bind_state(b)
        self.ring = z(K, self.blob.numel())
        self.chk = z(K, 2)
        self.anchor, self.extra = z(N, 3), z()
        # the virial that the drift's bond constraints add to the engine's, from the pre half to the post half
        bonds = self.var_cell and b.constraints is not None and b.constraints.has_bonds and not stepper.molecular
        self.shake = z(S, 3, 3) if bonds else None
        # whether the constraints add to the engine's virial: that of the bonds or of restraints between atoms
        self.adds_virial = bonds or (self.var_cell and b.constraints is not None and b.constraints.has_restraint_virial)
        if self.var_cell:  # the strain form of the skin bound (neighbors.skin_bound): the reference of the list
            self.frac, self.cinv, self.cell0 = z(N, 3), z(S, 3, 3), z(S, 3, 3)
            self.ref_sys = b.system
        self.nstep, self.slot = z(dt=torch.int64), z(1, dt=torch.int64)
        self.nl_version = None
        self.pre_g = self.post_g = self.idle_post_g = None
        self.pool = _graphed.run_pool(self, b.pos.device)
        self.core = b.md_backend
        self._init_fused(b, stepper)
        self._previous_event = None
        self._original_pre = None
        self._watch = (self.var_cell or not b.fix_com) and 0 < N <= 2048 and 0 < S <= 8
        self._pending = False

    def _init_fused(self, b, stepper):
        """TM_MD_FUSED: the halves as the fused kernels of ``cuda_md.cu`` when the ensemble is plain velocity Verlet
        (optionally with Langevin noise from the batch generator and centre-of-mass removal) on a batch without
        constraints other than fixed atoms, which get no force and no noise and so stay at rest. A larger single
        system is split across blocks (Langevin: :func:`split_blocks`, NVE: SM100 or opt-in HIP). The
        ordinary pre-step handles at most :func:`fused_max_atoms` per system. Halves with additional components use
        torch kernels."""
        self.fused_pre = self.fused_post = False
        self.args = None
        if self.core is None or not _fused_on() or b.kt_schedule is not None:
            return  # (a moving target temperature: the torch kernels recompute the noise scale each step)
        fixed = None if b.constraints is None else b.constraints.only_fixed()
        if b.constraints is not None and fixed is None:
            return
        try:
            from .thermostats import Langevin
            from .component import Stage

            if not hasattr(self.core, "md_pre"):
                return
            at = stepper.at
            mid = at[Stage.MID]
            # With projection disabled a zero COM mask has no effect on the dynamics.
            still = not any(it.com for it in b.items)
            uniform = b.com_mask is None or still or (torch.version.hip is not None and not b.fix_com)
            pre_ok = not at[Stage.PRE_STEP] and not at[Stage.AFTER_KICK] and uniform
            lang = None
            if mid:
                pre_ok = (pre_ok and len(mid) == 1 and type(mid[0][1]) is Langevin
                          and (not b.hash_noise or torch.version.hip is None) and stepper.split_drift and not mid[0][1].track_heat)
                lang = mid[0][1] if pre_ok else None
            offs = b.segments.offsets
            counts = b.counts
            # The split kernels snapshot disjoint slices of a single system and combine the maximum displacement once
            # at the end of a step.
            self.blocks = 1
            if lang is not None:
                self.blocks = split_blocks(b)
            elif getattr(b, "md_core", None) is not None and b.n_atoms > _FUSED_MAX_ATOMS:
                self.blocks = (b.n_atoms + 255) // 256
            pre_ok = (pre_ok and offs is not None and b.segments.perm is None and len(counts) > 0
                      and (self.blocks > 1 or max(counts) <= fused_max_atoms(b.pos.device)))
            self.fused_post = not at[Stage.POST_STEP]
            if not pre_ok:
                return
            N, S = self.pos_v.shape[0], b.S
            a = self.core.MdPreArgs()
            a.n_atoms, a.n_systems, a.blob_numel = N, S, self.blob.numel()
            a.has_w = int(self.Ws is not None)
            a.langevin, a.fix_com = int(lang is not None), int(bool(b.fix_com) and not still)
            a.half, a.dt = 0.5 * b.dt, b.dt
            self.noise = torch.zeros((N, 3), dtype=_F64, device=b.pos.device)
            self.scratch = torch.zeros(max(2 * S, 5 * self.blocks), dtype=_F64, device=b.pos.device)
            self.ticket = torch.zeros(1, dtype=torch.int32, device=b.pos.device)
            sigma = None
            if lang is not None:
                a.c1, sigma = lang.scales(b)
                if fixed is not None:
                    sigma = sigma.index_fill(0, fixed, 0.0)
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

    def _bind_state(self, b):
        """Make the batch's cell, volume and component state the static buffers (copied in when the batch holds
        others: the first chunk, or after an undo or a requeue rebound them)."""
        if self.var_cell:
            if b.cell is not self.cell_v:
                self.cell_v.copy_(b.cell)
                b.cell = self.cell_v
            if b.volume is not self.vol_v:
                self.vol_v.copy_(b.volume)
                b.volume = self.vol_v
            b.static_cell = True  # set_cell writes the volume in place
        for (k, name), v in self.state_v.items():
            t = b.comp_state[k][name]
            if t is not v:
                v.copy_(t)
                b.comp_state[k][name] = v

    def _settle_state(self, b):
        """After a half: state a component replaced (``cstate[name] = ...``) is copied into its static buffer and the
        buffer bound again, so the next replay reads it (captured as a copy kernel)."""
        if self.var_cell and b.volume is not self.vol_v:
            self.vol_v.copy_(b.volume)
            b.volume = self.vol_v
        for (k, name), v in self.state_v.items():
            t = b.comp_state[k][name]
            if t is not v:
                v.copy_(t)
                b.comp_state[k][name] = v

    def _cell_ref(self):
        """``anchor`` and ``extra`` of the bound at the current cell (a moving cell): the affine reference positions
        and the strain term, the values :func:`turbomace.neighbors.skin_bound` computes (the same kernels, so the same
        bound bit for bit)."""
        carried_reference(self.frac, self.ref_sys, self.cinv, self.cell0, self.b.cell, self.r_list,
                          out=(self.anchor, self.extra))

    # ------------------------------------------------------------------ the bodies
    def _pre(self):
        if self.fused_pre:
            b = self.b
            b.nstep = self.nstep
            if self.blob.numel() > self.tail:
                self.ring[:, self.tail:].index_copy_(0, self.slot, self.blob[None, self.tail:])
            for kn in self.other_keys:
                self.other_rings[kn].index_copy_(0, self.slot, self.state_v[kn][None])
            if self.lang is not None:
                if b.hash_noise:
                    integ.hashed_normals(b.keys, b.nstep, integ.langevin_stream(b.seed), out=self.noise)
                else:
                    self.noise.normal_(0.0, 1.0, generator=b.gen)
            stream = torch.cuda.current_stream(b.pos.device).cuda_stream
            if self.blocks > 1:
                self.core.md_pre_split(self.args, self.blocks, stream)
            else:
                self.core.md_pre(self.args, stream)
            return
        b, i = self.b, self.slot
        self.ring.index_copy_(0, i, self.blob[None])
        for kn in self.other_keys:
            self.other_rings[kn].index_copy_(0, i, self.state_v[kn][None])
        probe = self.Es.sum() + self.Fs.sum()
        b.nstep = self.nstep
        self.stepper.before_forces(b)
        if self.shake is not None:
            self.shake.copy_(b.w_shake)
        self._settle_state(b)
        if self.var_cell:  # a pre-step barostat may have moved the cell
            self._cell_ref()
        bound = 2.0 * torch.linalg.vector_norm(b.pos - self.anchor, dim=-1).amax() + self.extra
        self.chk.index_copy_(0, i, torch.stack([bound, probe])[None])
        self.slot += 1

    def _post(self):
        b = self.b
        b.nstep = self.nstep
        if b.native_bias is not None:
            b.native_bias.apply(b, self.nstep, self.Es, self.Fs, self.Ws)
        if b.constraints is not None:  # the engine has written unconstrained forces
            b.w_shake = self.shake
            if self.adds_virial:  # also where this step has no virial: a later one that is logged has
                b.W = self.Ws
            self.stepper.constrain_forces(b)
            if self.adds_virial:
                self.Ws.copy_(b.W)
                b.W = self.Ws
        if self.fused_post:
            self.core.md_post(self.pos_v.shape[0], 0.5 * b.dt, self.vel_v.data_ptr(), self.Fs.data_ptr(),
                              b.inv_mass.data_ptr(), self.nstep.data_ptr(),
                              torch.cuda.current_stream(b.pos.device).cuda_stream)
            return
        self.stepper.after_forces(b)
        self._settle_state(b)
        if self.var_cell and self.fused_pre:  # the fused pre reads anchor and extra: those of the moved cell
            self._cell_ref()
        self.nstep += 1

    # ------------------------------------------------------------------ capture
    def _tight_pre(self):
        # The ordinary pre half increments slot. Replace only the closing
        # bound for this slot, retaining its state snapshot and failure probe.
        from .. import _core

        self._pre()
        b = self.b
        cells = (self.cinv.data_ptr(), self.cell0.data_ptr(), b.cell.data_ptr()) if self.var_cell else (0, 0, 0)
        bounds = b.pos.new_empty(b.S)
        with torch.cuda.device(b.pos.device):
            _core._md_stretch(b.n_atoms, b.S, self.r_list, b.pos.data_ptr(), self.anchor.data_ptr(),
                              b.system.data_ptr(), *cells, bounds.data_ptr(), torch.cuda.current_stream().cuda_stream)
        self.chk[:, 0].index_copy_(0, self.slot - 1, bounds.amax().view(1))

    def _observe_stretch(self, step):
        # The driver has already read the failed step or rebuilt the list.
        previous, self._previous_event = self._previous_event, step
        if previous is not None and step - previous <= 16:
            if self._original_pre is None:
                self._pending = True
            else:
                # Persistent failures on the tighter check. Keep the ordinary
                # graph for the remaining chunks without capturing again.
                self.pre_g, self._original_pre = self._original_pre, None
                self._watch = False

    def _try_stretch(self, b):
        from .. import _core
        from .._env import env_off, env_set

        self._pending = self._watch = False
        if (env_off("TM_MD_STRETCH") or (env_set("TM_DETERMINISTIC") and not env_off("TM_DETERMINISTIC"))
                or not hasattr(_core, "_md_stretch") or torch.version.hip is not None
                or b.nl is None or (self.var_cell and b.nl["ref"]["mode"] != "strain")
                or b.pos.dtype != _F64 or b.system.dtype != torch.int64 or not b.system.is_contiguous()
                or not b.pos.is_contiguous() or not b.cell.is_contiguous()
                or not all(item.pbc.all() for item in b.items)):
            return
        if not self.var_cell:
            # Host metadata only. The fixed-cell kernel omits the cell
            # loads, so bound inverse roundoff before accepting this batch.
            import numpy as np

            try:
                if not all(np.linalg.cond(item.cell) <= 100. for item in b.items):
                    return
            except np.linalg.LinAlgError:
                return
        try:
            alternate = self._capture(self._tight_pre)
        except RuntimeError:
            return  # optional capture failed, retain the working graph
        self._original_pre, self.pre_g, self._watch = self.pre_g, alternate, True

    def _capture(self, body, noise=True):
        b = self.b
        # the batch's generator is registered: replays draw torch.randn noise as the eager step does. A replay first
        # sets its state with a kernel of its own, so a half that draws nothing (noise=False) goes without.
        return self.pool.capture(body, generator=b.gen if noise else None)

    def _begin_chunk(self, step):
        if self.fused_pre or getattr(self.b, "md_core", None) is not None:  # (the build has the kernels)
            with torch.cuda.device(self.slot.device):
                self.core.md_begin(self.slot.data_ptr(), self.nstep.data_ptr(), step,
                                   torch.cuda.current_stream().cuda_stream)
        else:
            self.slot.zero_()
            self.nstep.fill_(step)

    def _warm(self):
        """Run both halves eagerly once on a copy of the state (lazy kernels, cached constants, cuBLAS handles),
        then put the state, counters and the generator back."""
        b = self.b
        saved = self.blob.clone()  # cell, volume and component state too
        others = {kn: self.state_v[kn].clone() for kn in self.other_keys}
        gst = b.gen.get_state() if b.gen is not None else None
        self._begin_chunk(1)
        side = self.pool.side
        current = torch.cuda.current_stream(b.pos.device)
        side.wait_stream(current)
        try:
            with torch.cuda.stream(side):
                self._pre()
                self._post()
        finally:
            # Warm-up may fail after the pre half has already advanced
            # positions, component state and the random stream.
            current.wait_stream(side)
            torch.cuda.synchronize(b.pos.device)
            self.blob.copy_(saved)
            for kn, t in others.items():
                self.state_v[kn].copy_(t)
            self._restore_views(b)
            if hasattr(b.native_bias, "restore_grid"):
                b.native_bias.restore_grid()
            if gst is not None:
                b.gen.set_state(gst)

    def ready(self):
        if self.pre_g is None:
            b = self.b
            gst = b.gen.get_state() if b.gen is not None else None
            self._warm()
            try:
                self.pre_g = self._capture(self._pre, not self.fused_pre or self.lang is not None)
                self.post_g = self._capture(self._post, not self.fused_post or b.native_bias is not None)
                # Pace is known from the host loop, even during speculation. Capture
                # the ordinary step separately so it runs no kernel compression.
                bias = b.native_bias
                if hasattr(bias, "skip_deposit") and bias.spec.pace > 1:
                    bias.skip_deposit = True
                    try:
                        self.idle_post_g = self._capture(self._post)
                    finally:
                        bias.skip_deposit = False
            finally:
                self._restore_views(b)
                if gst is not None:
                    b.gen.set_state(gst)

    # ------------------------------------------------------------------ per-chunk use
    def begin(self, b):
        """Make the batch's state the graphs' static buffers and start a chunk at step ``b.step``."""
        if b.forces is not self.Fs:
            self.Fs.copy_(b.forces)
            self.Es.copy_(b.energy)
            if self.Ws is not None and b.W is not None:  # (no virial between the log steps of MonteCarloBarostat)
                self.Ws.copy_(b.W)
            b.forces, b.energy = self.Fs, self.Es
            if self.Ws is not None and b.W is not None:
                b.W = self.Ws
        self._bind_state(b)
        b.w_shake = self.shake  # for an evaluation at the end of the run
        self._start = b.step
        if b.nl is not None and b.nl["version"] != self.nl_version:
            self._set_ref(b)
            if self._watch and not self.var_cell and self.nl_version is not None:
                self._observe_stretch(b.step)
            self.nl_version = b.nl["version"]
        self.ready()
        if self._pending:
            self._try_stretch(b)
        if self.var_cell:  # after ready(): its warm-up runs the halves, whose post recomputes these from its own cell
            self._cell_ref()
        self._begin_chunk(b.step + 1)

    def _set_ref(self, b):
        """The skin bound's reference for the current list: ``bound = 2 max|x - anchor| + extra`` (the values
        :func:`turbomace.neighbors.skin_bound` keeps for a fixed cell)."""
        ref = b.nl["ref"]
        if self.var_cell:  # the reference the bound of each step starts from (_cell_ref)
            if ref["mode"] != "strain":
                raise ValueError("a moving cell needs the strain form of the skin bound (periodic, invertible cells)")
            self.frac.copy_(ref["frac"])
            self.cinv.copy_(ref["cinv"])
            self.cell0.copy_(ref["cell"])
            self.ref_sys = ref["system"]
        elif ref["mode"] == "strain":
            self.anchor.copy_(torch.einsum("ni,nij->nj", ref["frac"], b.cell[ref["system"]]))
            self.extra.zero_()  # the cell is the one of the reference (a fixed cell, see skin_bound): no strain term
        else:
            self.anchor.copy_(ref["pos"])
            self.extra.zero_()

    def pre(self):
        self.pre_g.replay()

    def post(self):
        if self.idle_post_g is not None and (self.b.step + 1) % self.b.native_bias.spec.pace:
            self.idle_post_g.replay()
        else:
            self.post_g.replay()

    def checks(self, k):
        """The chunk's ``(bound, probe)`` pairs of its first ``k`` steps, flattened (device)."""
        return self.chk[:k].reshape(-1)

    def restore(self, b, j):
        """The state before step ``j`` of the chunk (it was snapshotted by that step's ``pre``)."""
        if self._watch and self.var_cell:
            self._observe_stretch(self._start + j + 1)
        self.blob.copy_(self.ring[j])
        for kn in self.other_keys:
            self.state_v[kn].copy_(self.other_rings[kn][j])
        self._restore_views(b)

    def _restore_views(self, b):
        b.pos, b.vel = self.pos_v, self.vel_v
        b.forces, b.energy = self.Fs, self.Es
        if self.Ws is not None:
            b.W = self.Ws
        if self.var_cell:  # the views hold the restored values: rebind, no copy
            b.cell, b.volume = self.cell_v, self.vol_v
        for (k, name), v in self.state_v.items():
            b.comp_state[k][name] = v


# One block per system in the fused pre kernel: neutral at 1080 atoms on an A100. On a B200 it is 2 % of a step faster
# than the torch kernels at 2560 atoms and neutral at 5000. A larger single system uses split blocks.
_FUSED_MAX_ATOMS, _FUSED_MAX_ATOMS_SM100 = 1280, 4096


def split_blocks(b):
    """Blocks of the split kernels for the Langevin half step and the centre of mass of batch ``b``, which take 256 atoms
    of a single system each, or 1 where one block per system is used."""
    n = b.n_atoms
    if b.S != 1 or not hasattr(b.md_backend, "md_com_split"):
        return 1
    sm100 = torch.version.hip is None and torch.cuda.get_device_capability(b.pos.device) == (10, 0)
    return (n + 255) // 256 if n > (256 if sm100 else _FUSED_MAX_ATOMS) else 1


def fused_max_atoms(device):
    """The most atoms per system that the fused pre kernel handles in one block on ``device``."""
    sm100 = torch.version.hip is None and torch.cuda.get_device_capability(device) == (10, 0)
    return _FUSED_MAX_ATOMS_SM100 if sm100 else _FUSED_MAX_ATOMS


def _fused_on():
    """``TM_MD_FUSED``: the integrator halves of the step graphs as the fused kernels of ``cuda_md.cu`` (default on;
    ``0`` for the torch kernels, A/B; trajectories are the same bit for bit)."""
    return not os.environ.get("TM_MD_FUSED", "").strip().startswith("0")
