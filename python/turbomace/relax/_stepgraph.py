"""The relaxation step of a small batch as one CUDA graph: every optimiser and cell filter that reads nothing on the host,
where the kernels of :mod:`turbomace.relax._fused` do not apply.

A step of the torch path is the convergence bookkeeping, the optimiser's update, the cell algebra and the skin bound: 100
to more than 1,000 tiny kernels that the host launches one by one. :class:`GraphStep` keeps the batch and the optimiser's
state in fixed buffers and captures that step once (:func:`~turbomace.relax.driver._advance_once` itself, so the kernels
and the bits are the same). Later steps replay it with one launch. A refill makes a new batch, and a capture costs a few
steps, so the driver takes the first :data:`AFTER` steps of a batch directly. ``TM_RELAX_GRAPH=0``: never (A/B).
"""

from __future__ import annotations

import copy
import threading

import torch

from .. import _graphed
from .._driver_graph import optimizer_work_bytes
from .._env import env_off
from ..neighbors import skin_bound
from ._fused import _own_step
from .filters import ExpCell, FrechetCell, NoCell, StrainCell, UnitCell
from .linesearch import BFGSLineSearch, ConjugateGradient, LBFGSLineSearch
from .optimizers import BFGS, FIRE, FIRE2, LBFGS, CellAwareBFGS, GradientDescent, Layout, MDMin

AFTER = 4  # steps of a batch before the capture
_MAX_BYTES = 128 << 20  # the graph holds the step's temporaries; a larger step gains little from fewer launches
_MAX_ATOMS = 1 << 16
_STEPS = {cls: cls.step for cls in (BFGS, CellAwareBFGS, ConjugateGradient, BFGSLineSearch, FIRE, FIRE2, GradientDescent,
                                    LBFGS, LBFGSLineSearch, MDMin)}
_CELLS = (NoCell, ExpCell, FrechetCell, UnitCell, StrainCell)
# what each form of the skin bound reads (turbomace.neighbors.skin_bound)
_REFERENCE = {"strain": ("frac", "cinv", "cell"), "free": ("pos",), "cell_must_match": ("pos", "cell")}


def graph_step(b, opt, fmax, max_steps, list_cutoff, restraint_virial=False):
    """A :class:`GraphStep` for the batch ``b``, or ``None`` when its steps cannot be captured, are too large to gain from
    it, or the graph does not fit in the memory."""
    from .driver import _is_device_oom

    if (type(opt) not in _STEPS or not _own_step(opt, _STEPS) or getattr(opt, "_packed", False)
            or type(b.cellf) not in _CELLS or type(b.layout) is not Layout or b.node_e is not None or b.nl is None
            or not (b.cons is None or b.cons.graph_safe) or not b.s.is_cuda or torch.version.hip is not None
            or not 0 < min(b.counts) or b.n_atoms > _MAX_ATOMS or not _graphed._ENABLED or env_off("TM_RELAX_GRAPH")
            or optimizer_work_bytes(opt, b.layout.row_sys.shape[0], len(b.counts), b.layout.max_rows) > _MAX_BYTES):
        return None
    try:
        return GraphStep(b, opt, fmax, max_steps, list_cutoff, restraint_virial)
    except RuntimeError as exc:
        if not _is_device_oom("cuda", exc):
            raise
        return None


class GraphStep:
    """The buffers and the graph of one batch, used by the driver as a :class:`~turbomace.relax._fused.FusedStep`."""

    def __init__(self, b, opt, fmax, max_steps, list_cutoff, restraint_virial=False):
        from .driver import _ADVANCE_FIELDS

        S, N, dev = len(b.counts), b.n_atoms, b.s.device
        z = lambda *shape: torch.zeros(shape, dtype=b.s.dtype, device=dev)  # noqa: E731
        self.args = opt, float(fmax), int(max_steps), float(list_cutoff), restraint_virial
        self.fields = {k: getattr(b, k).clone(memory_format=torch.contiguous_format) for k in _ADVANCE_FIELDS
                       if getattr(b, k) is not None}
        self.state = {k: t.clone(memory_format=torch.contiguous_format) for k, t in b.opt_state.items()}
        self.twin = copy.copy(b)  # the batch that the graph works on: the buffers, and the index tensors of ``b``
        vars(self.twin).update(self.fields)
        if b.relax_cell and b.cellf.mask is not None:
            # A graph records the mask's address. Own a copy before capture so another run
            # cannot evict it, and leave the caller's NumPy filter alone.
            self.twin.cellf = copy.copy(b.cellf)
            self.twin.cellf.mask = torch.tensor(b.cellf.mask, dtype=b.s.dtype, device=dev)
        self.out = z(S), z(N, 3), z(S, 3, 3) if b.relax_cell else None  # the engine writes its results here
        self.status = z(2)
        #: the geometry to evaluate next
        self.pos, self.cell = self._geometry(self.twin)
        self.b, self.pool = b, _graphed.run_pool(self, dev)
        self._new_list()
        # the batch takes the buffers only now: a capture that runs out of memory leaves it as it was
        vars(b).update(self.fields)
        b.opt_state.update(self.state)

    def _geometry(self, b):
        from .driver import _geometry

        pos, cell = _geometry(b)
        return (pos.contiguous(), cell.contiguous()) if b.relax_cell else (pos, cell)

    def _new_list(self):
        """Take over the reference of a new neighbour list for the skin bound."""
        ref = self.b.nl["ref"]
        if self.b.relax_cell:
            mode, new = ref["mode"], {k: ref[k] for k in _REFERENCE[ref["mode"]]}
        else:  # a fixed cell: 2 max |x - anchor|
            mode, new = "free", {"pos": ref["pos"] if ref["mode"] != "strain" else
                                 torch.einsum("ni,nij->nj", ref["frac"], self.b.ref_cell[ref["system"]])}
        self.version = self.b.nl["version"]
        if mode != getattr(self, "mode", None):  # the first list (the form of the bound rarely changes)
            self.mode, self.ref = mode, {k: t.clone() for k, t in new.items()}
            warm, thread = self.pool.warm, threading.get_ident()
            self.graph = self.pool.capture(self._body, warm=None if thread in warm else lambda: self._advance(
                {k: t.clone() for k, t in self.state.items()}))
            warm.add(thread)
            return
        for k, t in new.items():
            self.ref[k].copy_(t)

    def _advance(self, state):
        """One step from the buffers, with the optimiser's state ``state``: pairs of a buffer and its new value."""
        from .driver import _advance_once

        opt, fmax, max_steps, list_cutoff, restraint_virial = self.args
        b = copy.copy(self.twin)
        b.opt_state = dict(state)
        res = dict(zip(("energy", "forces", "dE_dstrain"), self.out))
        _advance_once(b, res, self.pos, self.cell, opt, b.layout, fmax, max_steps, None, restraint_virial)
        new = [(t, getattr(b, k)) for k, t in self.fields.items()] + [(t, b.opt_state[k]) for k, t in state.items()]
        pos, cell = self._geometry(b)
        if b.relax_cell:
            new += [(self.pos, pos), (self.cell, cell)]
        bound = skin_bound(pos, cell, {"mode": self.mode, "system": b.system, **self.ref}, list_cutoff)
        new.append((self.status, torch.stack([bound, (~b.done).to(pos.dtype)[b.system].sum()])))
        return new

    def _body(self):
        new = [(t, v) for t, v in self._advance(self.state) if v is not t]
        # a value that is another buffer, or a part of one, is read before that buffer is written
        own = {t.untyped_storage().data_ptr() for t in (*self.fields.values(), *self.state.values())}
        new = [(t, v.clone() if v.untyped_storage().data_ptr() in own else v) for t, v in new]
        for t, v in new:
            t.copy_(v)

    def step(self, res):
        """Convergence bookkeeping, one optimiser step and the new geometry for every live system, from the evaluation
        ``res``."""
        if self.b.nl["version"] != self.version:
            self._new_list()
        for t, name in zip(self.out, ("energy", "forces", "dE_dstrain")):
            if t is not None and res[name].data_ptr() != t.data_ptr():
                t.copy_(res[name])
        self.graph.replay()

    def read(self):
        """``(skin bound, live atoms)`` after the last step (the step's one host sync)."""
        return self.status.tolist()
