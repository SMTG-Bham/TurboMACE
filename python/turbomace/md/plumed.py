"""A PLUMED bias on classical MD (``MD.run(..., bias=PlumedBias(...))``, #853).

The MD driver uses the same :class:`turbomace.pimd.PlumedBias` contexts as one-bead PIMD: one context per structure,
evaluated on the host at the structure's positions once per step and updated (PRINT rows, METAD hills) once per
accepted step.

- **Evaluation.** Every evaluation is exact and eager: a host bias turns off speculative chunks and step graphs, so a
  step costs one host round trip, which the PLUMED call needs anyway. The bias force is added to the model's before
  constraints project the forces, and ``dB/dstrain`` to the virial whenever the run computes it. ``ENERGY`` inputs
  get the model's energy, forces and virial, as in one-bead PIMD.
- **Commit once per accepted step.** A step that is taken again (a structure blew up and was dropped, or the batch
  went back to the state before the step) evaluates PLUMED again without updating it in between: PLUMED changes no
  state before ``update``, so no PRINT row or hill is written twice.
- **Logs and results.** The log's ``energy`` column is the potential without the bias, its ``bias`` column the bias
  energy, and ``conserved`` includes both. ``result.energy``, its forces and stress are those of the biased run
  (what moved the atoms); ``result.bias`` is the bias's part of ``result.energy``.
- **Scope.** Independent structures on one device under NVE, a thermostat, a continuous barostat (which reads the
  bias's virial and moves PLUMED's box) or ``MonteCarloBarostat`` (whose trial volumes include the bias), at constant
  target temperatures. Each structure keeps its own context across batches, so the run may split into batches
  (device memory, ``max_atoms``, ``max_systems``) and structures may finish as failed.
- **Replica exchange** swaps temperatures between structures that keep their own bias, so the acceptance reads each
  structure's biased energy: exact for managed inputs without METAD (static biases such as RESTRAINT). METAD and
  passthrough inputs are refused with exchange.
- **Continuation.** ``first_step`` needs ``PlumedBias(..., policy="passthrough", continuation=True)``: PLUMED restarts
  from its own files (``setRestart``, its RESTART behaviour), which must match step ``first_step``, and is evaluated
  there without a second update, so no PRINT row or hill is repeated.
- **Refused** before any PLUMED file is opened: other Monte Carlo moves, ``domains=``, ``MultiGPU``, HMA and ramps.
"""

import numpy as np
import torch


def check_run(md, bias, first_step, exchange):
    """Refuse what MD with PLUMED does not cover yet, before anything is opened."""
    from ..pimd.plumed import PlumedBias

    if type(bias) is not PlumedBias:  # (not its PIMD subclasses, such as umbrella windows)
        raise TypeError(f"MD bias must be a turbomace.pimd.PlumedBias, got {type(bias).__name__}")
    if first_step and not (bias.policy == "passthrough" and bias.continuation):
        raise ValueError("first_step with a PLUMED bias needs PlumedBias(..., policy='passthrough', continuation=True): "
                         "PLUMED then restarts from its own files (RESTART), which must match step first_step")
    if exchange is not None:
        # Temperature swaps keep each structure's own bias, so the acceptance (Sugita and Okamoto) reads each
        # structure's biased energy, which is exact for a bias that depends on the positions only. METAD (its
        # history and its well-tempering kBT) and untested passthrough inputs would follow the structure to a new
        # temperature, which is not the standard parallel-tempering metadynamics: refused.
        if bias.policy != "managed":
            raise NotImplementedError("replica exchange with a passthrough PLUMED input is not implemented (only "
                                      "managed inputs without METAD)")
        _, info = bias._validate()
        if any(d["metad"] for d in info):
            raise NotImplementedError("replica exchange with a METAD bias is not implemented: the history and its "
                                      "temperature would move with the structure (only static biases, such as "
                                      "RESTRAINT)")
    if md.domains is not None or type(md.model).__name__ == "MultiGPU":
        raise NotImplementedError("a PLUMED bias needs a single-device run (not domains= or MultiGPU)")
    if md.hma is not None:
        raise NotImplementedError("HMA with a PLUMED bias is not implemented")
    from .montecarlo import MonteCarloBarostat

    if any(getattr(c, "evaluates", False) and not isinstance(c, MonteCarloBarostat) for c in md.ensemble.components):
        raise NotImplementedError("a PLUMED bias with components that evaluate trial geometries (other than "
                                  "MonteCarloBarostat) is not implemented")


def check_structures(bias, structures, ramps):
    """The checks that need the structures and the resolved temperatures; validates the inputs."""
    if ramps:
        raise NotImplementedError("a PLUMED bias with a moving target temperature (Ramp) is not implemented")
    if len(bias.inputs) != len(structures):
        raise ValueError(f"PlumedBias has {len(bias.inputs)} inputs for {len(structures)} structures")
    for i, at in enumerate(structures):
        if at.pbc.any() and not at.pbc.all():
            raise ValueError(f"structure {i} is periodic in some directions only, which PLUMED's box cannot describe")
    bias.describe()  # the binding, the kernel and the inputs, before any file is opened


class _Host:
    """One structure of a batch as ``PlumedBias.setup`` reads a state: one walker, on the host."""

    def __init__(self, b, j, kB):
        o0, o1 = int(b.offsets[j]), int(b.offsets[j + 1])
        self.W, self.A = 1, o1 - o0
        self.offsets = np.array([0, self.A])
        # copies: on the CPU ``.cpu()`` shares memory, and the context keeps the cell array as its box buffer
        self.masses = b.mass[o0:o1].detach().cpu().clone()
        self.pbc = [bool(b.pbc[j].all())]
        self.device = torch.device("cpu")
        self.cells = b.cell[j:j + 1].detach().cpu().clone()
        self._kt = b.kt[j:j + 1].detach().cpu()
        self.temperature = self._kt / kB

    def kt(self):
        return self._kt


def _child(bias, i):
    """A single-structure bias for input ``i`` of ``bias`` (whose inputs were validated together)."""
    from ..pimd.plumed import PlumedBias

    c = PlumedBias([bias.inputs[i]], [bias.logs[i]], bias.kernel_path, policy=bias.policy,
                   continuation=bias.continuation, charges=None if bias.charges is None else [bias.charges[i]])
    c.versions = bias.versions
    return c


class Session:
    """The run's PLUMED contexts: one single-structure bias per structure, opened at its first batch and closed when
    the structure finishes as failed or the run ends. A batch evaluates its structures' contexts on the host from one
    copy of the positions and cells, and sends their energies, forces and virials back in one copy each."""

    def __init__(self, bias, n, timestep_fs, kB, first_step=0):
        self.timestep, self.kB = float(timestep_fs), kB
        self.biases = [_child(bias, i) for i in range(n)]
        self.restart = bool(first_step)
        for c in self.biases:  # a continuation: the earlier call updated PLUMED at first_step, so it is not again
            c.last_update = int(first_step) if first_step else None
        self.opened = [False] * n
        self.batch = []  # the structure indices of the current batch
        self.stale = False  # PLUMED's last calculation was at a trial geometry (trial_energy)

    def start(self, b, results):
        """A batch starts: open its structures' contexts; close those of structures that finished as failed."""
        for i, done in enumerate(results):
            if done is not None and self.opened[i]:
                self._discard(i)
                self.biases[i].close()
                self.opened[i] = False
        self.batch = [it.index for it in b.items]
        for j, i in enumerate(self.batch):
            if not self.opened[i]:
                self.biases[i].setup(_Host(b, j, self.kB), self.timestep, restart=self.restart)
                self.opened[i] = True

    def _discard(self, i):
        """Forget an evaluation that was not committed (its step is taken again): PLUMED changed nothing yet."""
        bias = self.biases[i]
        if bias.pending is not None:
            bias.discard_evaluation(bias.pending)

    def stage(self, b):
        """Copy the positions and cells to the host before the model is launched (they are final then), so that
        :meth:`apply` runs PLUMED on the host while the device computes the model's forces (#855)."""
        self.staged = (b.pos.detach().cpu().numpy().copy(),
                       b.cell.detach().cpu().numpy().copy() if b.any_periodic else None)

    def apply(self, b, step):
        """Add the bias at ``b.pos`` to the model's energy, forces and virial (``b.bias_energy`` keeps its energy).

        Each structure's context is called directly (``PlumedBias.evaluate`` for one walker, without its tensor
        wrapping): host buffers filled in place, one device copy each. The positions and cells are those
        :meth:`stage` copied before the model's launch; only ``ENERGY`` inputs wait for the model's results."""
        staged, self.staged = getattr(self, "staged", None), None
        if staged is None:
            self.stage(b)
            staged, self.staged = self.staged, None
        pos, cells = staged
        energy, forces, strain = np.zeros(b.S), np.zeros((b.n_atoms, 3)), np.zeros((b.S, 3, 3))
        for j, i in enumerate(self.batch):
            bias = self.biases[i]
            self._discard(i)
            ctx = bias.contexts[0]
            o0, o1 = int(b.offsets[j]), int(b.offsets[j + 1])
            if ctx.cell is not None:
                ctx.cell[...] = cells[j]
            ctx.model = self._model(b, j, o0, o1)
            try:
                energy[j] = ctx.calc(step, pos[o0:o1], False)
            except Exception as exc:
                if bias.policy != "passthrough" or isinstance(exc, NotImplementedError):
                    raise
                raise RuntimeError(f"PLUMED failed at step {step} on structure {i} ({bias.inputs[0]}): {exc} "
                                   f"(log: {bias.logs[0]})") from exc
            finally:
                ctx.model = None
            forces[o0:o1] = ctx.forces
            strain[j] = ctx.virial  # +dB/dstrain, the engine's convention
            bias.pending = int(step)
        self.stale = False
        B = torch.as_tensor(energy).to(b.energy.device, b.energy.dtype)
        b.bias_energy = B
        b.energy = b.energy + B
        b.forces = b.forces + torch.as_tensor(forces).to(b.forces.device, b.forces.dtype)
        if b.W is not None:
            b.W = b.W + torch.as_tensor(strain).to(b.W.device, b.W.dtype)

    @staticmethod
    def _model(b, j, o0, o1):
        """The model's energy, forces and dE/dstrain of structure ``j``, which PLUMED asks for only for ``ENERGY``."""
        def model():
            W = b.W
            return (float(b.energy[j]), b.forces[o0:o1].detach().cpu().numpy(),
                    None if W is None else W[j].detach().cpu().numpy())
        return model

    def _calc(self, b, pos, cell, step):
        """Each structure's bias energy at ``pos``/``cell`` (no model energy: ``ENERGY`` inputs raise), on the host."""
        pos = pos.detach().cpu().numpy()
        cells = cell.detach().cpu().numpy() if b.any_periodic else None
        energy = np.zeros(b.S)
        for j, i in enumerate(self.batch):
            ctx = self.biases[i].contexts[0]
            o0, o1 = int(b.offsets[j]), int(b.offsets[j + 1])
            if ctx.cell is not None:
                ctx.cell[...] = cells[j]
            ctx.model = None
            energy[j] = ctx.calc(step, pos[o0:o1], False)
        return energy

    def trial_energy(self, b, pos, cell, step):
        """The bias at a Monte Carlo trial geometry of step ``step`` (``performCalcNoUpdate``: no PLUMED state
        changes). PLUMED is calculated again at the accepted geometry before its update (:meth:`commit`)."""
        energy = self._calc(b, pos, cell, step)
        self.stale = True
        return torch.as_tensor(energy).to(b.energy.device, b.energy.dtype)

    def started(self, step):
        """After a batch's first evaluation: update PLUMED at a fresh start, not at a step it already has."""
        for i in self.batch:
            if self.biases[i].last_update == step:
                self._discard(i)
            else:
                self.biases[i].commit(step)

    def commit(self, step, b):
        if self.stale:  # a trial geometry was calculated last and no evaluation followed: the accepted one again
            self._calc(b, b.pos, b.cell, step)
            self.stale = False
        for i in self.batch:
            self.biases[i].commit(step)

    def close(self):
        for i, bias in enumerate(self.biases):
            if self.opened[i]:
                bias.close()
                self.opened[i] = False


__all__ = ["Session", "check_run", "check_structures"]
