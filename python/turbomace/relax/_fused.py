"""The L-BFGS step of a batch of small systems as one CUDA kernel (``cpp/src/cuda/cuda_relax.cu``), with a fixed cell or
a variable one (:class:`~turbomace.relax.ExpCell`). Constraints that are linear projections (fixed atoms, planes and
symmetry, not bond lengths) act on the forces before the kernel: its steps are combinations of them and stay in the same
subspace.

A step is bound by the host at a few hundred atoms: the convergence bookkeeping, the optimiser's update with its graph
copies, the cell algebra, the skin bound and the live-atom count are 100 tiny launches or more. :class:`FusedStep` keeps
the batch and the optimiser's state in fixed buffers that one kernel, with one block per system, updates in place. It
takes the steps of :func:`~turbomace.relax.driver._advance_once`, of the optimiser
(:func:`~turbomace.relax.optimizers._lbfgs_compact`, :class:`~turbomace.relax.FIRE` or :class:`~turbomace.relax.FIRE2`)
and of the cell filter up to rounding, with the state in the same layout, so refills merge batches as before.
``TM_RELAX_FUSED=0``: the torch kernels (A/B).
"""

from __future__ import annotations

import torch

from .._env import env_off
from .cell import MAX_LOG_STRAIN, VOLUME_RANGE
from .filters import ExpCell, FrechetCell
from .optimizers import CURVATURE_EPS, FIRE, FIRE2, LBFGS, Layout, _lbfgs_lean

# The most atoms per system: one block handles a system, so a larger one uses too little of the GPU.
MAX_ATOMS = 8192

_STEPS = {cls: cls.step for cls in (LBFGS, FIRE, FIRE2)}  # the methods that the kernels stand in for


def _own_step(opt, steps=_STEPS):
    """Whether ``opt`` takes its class's original ``step``: one replaced on the class or the object has to be called."""
    return getattr(opt.step, "__func__", None) is steps.get(type(opt), opt)


def fused_step(b, opt, fmax, max_steps, list_cutoff, restraint_virial=False):
    """A :class:`FusedStep` for the batch ``b``, or ``None`` when its steps need the torch kernels."""
    from .. import _core

    seg = b.layout.segments
    if (not _supported(opt, b) or b.node_e is not None
            or (b.cons is not None and not _forces_suffice(b))
            or not b.s.is_cuda or b.s.dtype != torch.float64 or torch.version.hip is not None
            or not hasattr(_core, "relax_step") or not 0 < min(b.counts) or max(b.counts) > MAX_ATOMS
            or type(b.layout) is not Layout or seg.offsets is None
            or env_off("TM_RELAX_FUSED")):
        return None
    if type(b.cellf) not in (ExpCell, FrechetCell) if b.relax_cell else seg.perm is not None:
        return None
    return FusedStep(b, opt, fmax, max_steps, list_cutoff, restraint_virial)


def _forces_suffice(b):
    """Whether the constraints of ``b`` can act before the kernels, on the forces and the virial. (A masked cell
    gradient is averaged over the symmetry operations and masked again, which is not one projection.)"""
    return b.cons.linear_steps(b.relax_cell) and not (b.relax_cell and b.cons.has_cell and b.cellf.mask is not None)


def _supported(opt, b):
    """Whether the kernels take the steps of the optimiser ``opt``."""
    if not _own_step(opt):
        return False
    if type(opt) is LBFGS:
        return "rinv" in b.opt_state and opt.m <= 32 and not _lbfgs_lean(b.n_atoms)
    return not (opt._packed if type(opt) is FIRE else opt.abc)


class FusedStep:
    """The buffers and kernel arguments of one batch (a refill makes a new batch, and a new object)."""

    def __init__(self, b, opt, fmax, max_steps, list_cutoff, restraint_virial=False):
        from .. import _core

        N, S, dev = b.n_atoms, len(b.counts), b.s.device
        R = N + (3 * S if b.relax_cell else 0)
        z = lambda *shape, dt=torch.float64: torch.zeros(shape, dtype=dt, device=dev)  # noqa: E731
        own = ("s", "steps", "done", "converged", "failed", "energy", "forces")  # written in place from here on
        for name in own + (("x_cell", "stress") if b.relax_cell else ()):
            setattr(b, name, getattr(b, name).clone(memory_format=torch.contiguous_format))
        for k, t in b.opt_state.items():
            b.opt_state[k] = t.contiguous()
        self.b, self.version = b, None
        self.fixed = None if b.cons is None else b.cons.only_fixed()  # (their force is zero: one operation)
        self.restraint_virial = restraint_virial
        self.out = (z(S), z(N, 3), z(S, 3, 3) if b.relax_cell else None)  # the engine writes its results here
        self.anchor, self.work, self.status = None if b.relax_cell else z(N, 3), z(R, 3), z(2)
        self.scratch, self.ticket = z(3 * S), z(1, dt=torch.int32)
        a = self.args = _core.RelaxStepArgs()
        a.n_atoms, a.n_systems, a.n_rows, a.max_steps = N, S, R, int(max_steps)
        a.fmax, a.maxstep = float(fmax), float(opt.maxstep)
        if type(opt) is LBFGS:
            a.pairs, a.h0, a.curvature_eps = opt.m, opt.h0, CURVATURE_EPS
            state = a
        else:
            state = a.fire
            state.kind = 1 if type(opt) is FIRE else 2
            for name in ("n_min", "dtmax", "finc", "fdec", "astart", "fa", "dtmin", "initial_delay", "reevaluate"):
                if hasattr(opt, name):
                    setattr(state, name, type(getattr(state, name))(getattr(opt, name)))
        for name, t in b.opt_state.items():
            setattr(state, name, t.data_ptr())
        offsets = b.layout.segments.offsets.to(torch.int64)
        if b.relax_cell:  # (the plan's rows of a system: its atoms and three of the cell)
            offsets = offsets - 3 * torch.arange(S + 1, device=dev)
        self._offsets = offsets.contiguous()
        a.offsets = self._offsets.data_ptr()
        for name, t in (("x", b.s), ("last_energy", b.energy), ("last_forces", b.forces), ("steps", b.steps),
                        ("done", b.done), ("converged", b.converged), ("failed", b.failed),
                        ("work", self.work), ("status", self.status), ("scratch", self.scratch),
                        ("ticket", self.ticket)):
            setattr(a, name, t.data_ptr())
        #: the geometry to evaluate next: buffers the kernel writes, or the batch's own with a fixed cell
        self.pos, self.cell = b.s, b.ref_cell
        if b.relax_cell:
            self._variable_cell(b, opt, float(list_cutoff))
        else:
            a.anchor = self.anchor.data_ptr()
        self._run = _core.relax_step

    def _variable_cell(self, b, opt, list_cutoff):
        f, c = b.cellf, self.args.cell
        scale = f.row_scale(b.cf)
        f_def = f.deformation(b.x_cell, b.cf).contiguous()
        pos, cell = f.geometry(b.s, b.x_cell, b.ref_cell, b.cf, b.system)
        self.pos, self.cell = pos.contiguous(), cell.contiguous()
        one = torch.ones_like(b.cf)
        conv = scale / b.cf if f.cell_factor == "sqrt" else one  # as CellFilter._convergence and _step_scale
        limit = one if f.max_strain is None else (opt.maxstep / f.max_strain) / scale
        self._cell = dict(  # (keeps the arrays the pointers belong to)
            ref_cell=b.ref_cell.contiguous(), scale=scale.contiguous(), conv_scale=conv, step_scale=limit,
            x_cell=b.x_cell, stress=b.stress, f_def=f_def, cell=self.cell, pos=self.pos,
            rows=torch.zeros_like(self.work))
        if f.mask is not None:
            self._cell["mask"] = torch.as_tensor(f.mask, dtype=torch.float64, device=scale.device).contiguous()
        for name, t in self._cell.items():
            setattr(c, name, t.data_ptr())
        c.on, c.hydrostatic, c.constant_volume = 1, int(f.hydrostatic_strain), int(f.constant_volume)
        c.pressure, c.max_log_strain, c.list_cutoff = float(f.pressure), MAX_LOG_STRAIN, list_cutoff
        c.volume_low, c.volume_high = VOLUME_RANGE

    def _new_list(self, ref):
        """Point the skin bound (:func:`~turbomace.neighbors.skin_bound`) at the reference of a new neighbour list."""
        b, strain = self.b, ref["mode"] == "strain"
        if b.relax_cell:
            self._ref = [ref[k].contiguous() for k in ("frac", "cinv", "cell")] if strain else []
            c = self.args.cell
            c.frac, c.list_cinv, c.list_cell = [t.data_ptr() for t in self._ref] if strain else (0, 0, 0)
        elif strain:  # a fixed cell: 2 max |x - anchor|
            self.anchor.copy_(torch.einsum("ni,nij->nj", ref["frac"], b.ref_cell[ref["system"]]))
        else:
            self.anchor.copy_(ref["pos"])

    def step(self, res):
        """Convergence bookkeeping, one optimiser step and the new geometry for every live system, from the evaluation
        ``res``."""
        b = self.b
        if b.nl["version"] != self.version:
            self._new_list(b.nl["ref"])
            self.version = b.nl["version"]
        energy, forces = (t.to(torch.float64).contiguous() for t in (res["energy"], res["forces"]))
        virial = res["dE_dstrain"].to(torch.float64).contiguous() if b.relax_cell else None
        if self.fixed is not None:
            forces = forces.index_fill(0, self.fixed, 0.0)
        elif b.cons is not None:
            energy, forces, virial = b.cons.relax_forces(b, self.pos, self.cell, energy, forces, virial,
                                                         self.restraint_virial)
        self.args.energy, self.args.forces = energy.data_ptr(), forces.data_ptr()
        if b.relax_cell:
            self.args.cell.stress_virial = virial.data_ptr()
            # the group average of the cell's gradient, taken here because it commutes with a symmetric deformation
            symmetric = virial if b.cons is None else b.cons.cell(b, virial).contiguous()
            self.args.cell.virial = symmetric.data_ptr()
        with torch.cuda.device(b.s.device):
            self._run(self.args, torch.cuda.current_stream().cuda_stream)

    def read(self):
        """``(skin bound, live atoms)`` after the last step (the step's one host sync)."""
        return self.status.tolist()
