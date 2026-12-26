"""Adapt the packed MD bias interface to ring-polymer centroids."""

import os
from types import SimpleNamespace

import numpy as np

from .bias import CentroidBias, original_walkers


class NativeCentroidBias(CentroidBias):
    """Evaluate a NativeBias, Metadynamics or OPES on device, once per walker."""

    on_device = True
    chunk_safe = True

    def __init__(self, bias):
        from ..md.bias import NativeBias
        from ..md.sampling import SamplingBias

        if not isinstance(bias, NativeBias):
            raise TypeError("expected NativeBias, Metadynamics or OPES")
        if getattr(bias, "grid_axes", None) is not None or hasattr(bias, "expansion"):
            raise ValueError("centroid sampling supports direct metadynamics and OPES")
        if bias.paths is not None:
            raise ValueError("native PIMD uses the PIMD log, omit colvar")
        self.bias = bias
        self.history = isinstance(bias, SamplingBias)
        self.batch = None

    def describe(self):
        if self.history:
            return dict(super().describe(), sampling=self.bias.signature())
        terms = []
        for term in self.bias.terms:
            fields = {k: np.asarray(v).tolist() for k, v in vars(term).items() if k != "cv"}
            terms.append(dict(fields, type=type(term).__name__, cv=term.cv.to_dict()))
        return dict(super().describe(), terms=terms)

    def setup(self, state, timestep_fs, restart=False, alive=None):
        import torch

        n, indices = original_walkers(1, state, alive, "native bias")
        self.bias.check_count(n)
        if self.history:
            groups = getattr(self.bias, "groups", ())
            self.group_size = max(map(len, groups), default=1)
            self.bias.rows.clear()
            self.bias.timestep = timestep_fs
        self._restoring = restart
        self._pending_step = None
        self.counter = torch.zeros((), dtype=torch.long, device=state.device)
        self._bind(state, indices)

    def _bind(self, state, indices):
        items = [SimpleNamespace(index=int(i), pbc=np.repeat(periodic, 3))
                 for i, periodic in zip(indices, state.pbc)]
        b = SimpleNamespace(items=items, S=state.W, offsets=state.offsets, system=state.walker,
                            pos=state.centroid(), cell=state.cells, step=state.step)
        b.comp_state = [self.bias.init_state(b)]
        self.bound = self.bias.bind(b)
        self.batch = b
        self.state = state
        self.graphs = {}
        self.side = None
        if self.history and state.q.is_cuda and not os.getenv("TM_PIMD_GRAPH", "").strip().startswith("0"):
            import torch

            if not torch.version.hip:
                self.side = torch.cuda.Stream(state.device)

    def rollback_tensors(self):
        # History is append-only. Restoring count also undoes versioned OPES merges.
        return tuple(self.batch.comp_state[-1].values())

    def checkpoint_tensors(self):
        tensors = dict(self.batch.comp_state[-1])
        if self.history:
            tensors["history"] = self.bound.data
        return tensors

    def _checkpoint_energy(self, state):
        # The stored kick came before commit. Evaluate the committed potential
        # independently at the checkpoint positions, without another deposit.
        if self.history:
            return self.bound.energy(state.centroid(), state.cells, state.step + 1)

    def _validate_checkpoint(self, state, arrays):
        if not self.history:
            return
        from .driver import _check_restored_bias

        step = state.step
        for j, item in enumerate(self.batch.items):
            row = {key: arrays["centroid_" + key][j] for key in self.bias.state_tags}
            count = int(row["count"])
            self.bias._check_history(item.index, step, row, arrays["centroid_history"][j, :count])
        if not np.array_equal(arrays["centroid_energy"], arrays["bias_energy"]):
            raise ValueError(f"inconsistent saved bias energy at step {step}")
        if "centroid_after" in arrays:  # absent from older checkpoints
            after = self._checkpoint_energy(state)
            saved = after.new_tensor(arrays["centroid_after"])
            _check_restored_bias(after, saved, step, state.walker_ids, allow_nan=False)
        self._restoring = False

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        if self.history and step // self.bias.pace * self.group_size > self.bias.capacity:
            raise ValueError("increase sampling capacity for this run")
        # A drop can bind a temporary survivor view before the driver replaces
        # the state. Never replay against the old position or cell buffers.
        if state.q is not self.state.q or state.cells is not self.state.cells:
            self.graphs.clear()
        self.state = state
        self._pending_step = step
        self.counter.fill_(step)
        if self.side is None or not step:
            return self._apply(step == 0)
        if "evaluate" not in self.graphs:
            from .._graphed import capture

            def evaluate():
                self._buffers = self._apply(False)

            self.graphs["evaluate"] = capture(evaluate, self.side, None)
        self.graphs["evaluate"].replay()
        # Log records may outlive this evaluation within a speculative chunk.
        energy, force, strain = self._buffers
        return energy.clone(), force, strain

    def _apply(self, initial):
        state = self.state
        b = self.batch
        b.pos, b.cell = state.centroid(), state.cells
        energy = b.pos.new_zeros(b.S)
        force = b.pos.new_zeros(b.pos.shape)
        strain = b.pos.new_zeros(b.cell.shape)
        options = {"defer": True} if self.history else {}
        self.bound.apply(b, self.counter, energy, force, strain, initial=initial, **options)
        return energy, force, strain

    def commit(self, step):
        if self.history and step:
            if self._pending_step != step:
                raise RuntimeError(f"repeated or out-of-order bias commit at step {step}")
            self._pending_step = None
            self.bound.skip_deposit = bool(step % self.bias.pace)
            # The two schedules read the same captured pending tensors. OPES
            # still updates adaptive statistics on non-deposition steps.
            if self.side is None or (self.bound.skip_deposit and not getattr(self.bias, "adaptive", False)):
                self.bound.commit()
            else:
                from .._graphed import capture

                key = "skip" if self.bound.skip_deposit else "deposit"
                if key not in self.graphs:
                    self.graphs[key] = capture(self.bound.commit, self.side, None)
                self.graphs[key].replay()
        self.batch.step = step

    def drop(self, walkers):
        # The driver drops failed walkers after evaluation, before commit. Rebuild
        # pending history on survivors so a failed walker cannot deposit into a group.
        keep = [i for i in range(self.batch.S) if i not in walkers]
        if not keep:
            self.batch = None
            return
        old = self.checkpoint_tensors()
        self._bind(self.state.select(keep), [self.batch.items[i].index for i in keep])
        for key, tensor in self.checkpoint_tensors().items():
            tensor.copy_(old[key][keep])
        if self.history:
            self.evaluate(self.state.step, self.state)

    def close(self):
        if self.batch is not None and self.history and not self._restoring:
            self.bound.save(self.batch)
            for item in self.batch.items:
                self.bias.write(item.index)
        self.graphs = {}
        self._buffers = self.side = None
        self.batch = self.bound = self.state = None
