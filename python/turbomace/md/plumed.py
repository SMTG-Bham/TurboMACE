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
- **Replica exchange** (managed inputs). Without METAD each structure keeps its own bias as temperatures swap, and the
  acceptance reads each structure's biased energy. With METAD the run is parallel-tempering metadynamics (Bussi et
  al., JACS 128, 13435 (2006)): input ``k`` belongs to the ``k``-th structure's starting temperature (its HILLS,
  COLVAR and well-tempering kBT), PLUMED is updated before the exchange, the acceptance adds each bias at the other
  replica's geometry, and an accepted swap moves the biases with the temperatures. Passthrough inputs are refused
  with exchange, and METAD with exchange under ``MonteCarloBarostat``.
- **Continuation.** ``first_step`` needs ``PlumedBias(..., policy="passthrough", continuation=True)``: PLUMED restarts
  from its own files (``setRestart``, its RESTART behaviour), which must match step ``first_step``, and is evaluated
  there without a second update, so no PRINT row or hill is repeated.
- **Ramps** (``Ramp`` target temperatures) only with managed inputs without METAD, whose bias does not depend on the
  temperature.
- **Refused** before any PLUMED file is opened (the MD guide gives each reason, #991): other Monte Carlo moves (their
  trial geometries would need PLUMED calculations without updates), ``domains=`` and ``MultiGPU`` (no gather and
  scatter of a structure for PLUMED), HMA (the biased or the unbiased potential: not settled), and a managed run's
  continuation (MD carries no PLUMED state to restore).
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
                         "PLUMED then restarts from its own files (RESTART), which must match step first_step; MD "
                         "keeps no PLUMED state to restore a managed input")
    if exchange is not None:
        # Without METAD each structure keeps its own bias as temperatures swap, and the acceptance (Sugita and
        # Okamoto) reads each structure's biased energy: exact for a bias of the positions only. With METAD each
        # bias stays at its temperature (parallel-tempering metadynamics, Bussi et al. 2006): the structures swap
        # their contexts and the acceptance includes each bias at the other replica's geometry (Session.cross).
        if bias.policy != "managed":
            raise NotImplementedError("replica exchange with a passthrough PLUMED input is not implemented (only "
                                      "managed inputs)")
        from .montecarlo import MonteCarloBarostat

        _, info = bias._validate()
        if any(d["metad"] for d in info) and isinstance(md.ensemble.barostat, MonteCarloBarostat):
            raise NotImplementedError("parallel-tempering metadynamics with MonteCarloBarostat is not implemented "
                                      "(PLUMED is updated at the exchange, before the barostat's trial volumes)")
    if md.domains is not None or type(md.model).__name__ == "MultiGPU":
        raise NotImplementedError("a PLUMED bias needs a single-device run (not domains= or MultiGPU): a structure "
                                  "split over ranks is not gathered for PLUMED, nor its bias forces scattered back")
    if md.hma is not None:
        raise NotImplementedError("HMA with a PLUMED bias is not implemented: its estimators assume the canonical "
                                  "distribution of the potential whose forces they use, and whether they should "
                                  "apply to the biased or the unbiased potential (reweighted) is not settled")
    from .montecarlo import MonteCarloBarostat

    if any(getattr(c, "evaluates", False) and not isinstance(c, MonteCarloBarostat) for c in md.ensemble.components):
        raise NotImplementedError("a PLUMED bias with components that evaluate trial geometries (other than "
                                  "MonteCarloBarostat) is not implemented")


def check_structures(bias, structures, ramps):
    """The checks that need the structures and the resolved temperatures; validates the inputs."""
    if len(bias.inputs) != len(structures):
        raise ValueError(f"PlumedBias has {len(bias.inputs)} inputs for {len(structures)} structures")
    if ramps and (bias.policy != "managed" or any(d["metad"] for d in bias._validate()[1])):
        # A static bias does not depend on the temperature; METAD's well-tempering kBT is set once, at setup, and a
        # passthrough input may read kBT (OPES, well-tempered METAD), so neither would follow a ramp.
        raise NotImplementedError("a PLUMED bias with a moving target temperature (Ramp) needs managed inputs "
                                  "without METAD (static biases such as RESTRAINT): PLUMED takes kBT once, at "
                                  "setup, so METAD and OPES would keep the starting temperature")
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
                   continuation=bias.continuation, charges=None if bias.charges is None else [bias.charges[i]],
                   backend=bias.backend)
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

    def discard_readout(self):
        """Drop the pending no-update calculation at the committed final geometry."""
        for i in self.batch:
            self._discard(i)

    def started(self, step):
        """After a batch's first evaluation: update PLUMED at a fresh start, not at a step it already has."""
        for i in self.batch:
            if self.biases[i].last_update == step:
                self._discard(i)
            else:
                self._commit(i, step)

    def cross(self, b, pairs, step):
        """Parallel-tempering metadynamics (Bussi et al., JACS 128, 13435 (2006)): for each pair ``(i, j)`` of batch
        rows, the bias of ``i``'s context at ``j``'s geometry and that of ``j``'s at ``i``'s, for the acceptance.

        PLUMED is first updated at the step's evaluated geometries (as an MD code updates it in its force call,
        before the exchange), so the trial calculations that follow change nothing and the step's commit is done."""
        for k in self.batch:
            self._commit(k, step)
        self.early = int(step)
        pos = b.pos.detach().cpu().numpy()
        cells = b.cell.detach().cpu().numpy() if b.any_periodic else None
        v_ij, v_ji = np.zeros(len(pairs)), np.zeros(len(pairs))
        for q, (i, j) in enumerate(pairs):
            oi, oj = (int(b.offsets[i]), int(b.offsets[i + 1])), (int(b.offsets[j]), int(b.offsets[j + 1]))
            if oi[1] - oi[0] != oj[1] - oj[0]:
                raise NotImplementedError("parallel-tempering metadynamics needs replicas with the same atoms")
            for out, a, (o0, o1), w in ((v_ij, i, oj, j), (v_ji, j, oi, i)):
                ctx = self.biases[self.batch[a]].contexts[0]
                if ctx.cell is not None:
                    ctx.cell[...] = cells[w]
                ctx.model = None
                out[q] = ctx.calc(step, pos[o0:o1], False)
        t = lambda v: torch.as_tensor(v).to(b.energy.device, b.energy.dtype)  # noqa: E731
        return t(v_ij), t(v_ji)

    def swap(self, pairs):
        """Accepted exchanges: each structure takes the bias (context, files, METAD history) of its new temperature."""
        for i, j in pairs:
            si, sj = self.batch[i], self.batch[j]
            self.biases[si], self.biases[sj] = self.biases[sj], self.biases[si]

    def commit(self, step, b):
        if getattr(self, "early", None) == step:  # cross() updated PLUMED at this step's evaluation already
            self.early = None
            return
        if self.stale:  # a trial geometry was calculated last and no evaluation followed: the accepted one again
            self._calc(b, b.pos, b.cell, step)
            self.stale = False
        for i in self.batch:
            self._commit(i, step)

    def _commit(self, i, step):
        """PLUMED's update of structure ``i`` at ``step`` (a stop request it raises is read by :meth:`stops`)."""
        self.biases[i].commit(step)

    def stops(self):
        """Rows of the batch whose PLUMED asked to stop at its last update (``COMMITTOR``, #850): the driver finishes
        them at this step and continues the others in a new batch."""
        return [j for j, i in enumerate(self.batch) if self.biases[i].stopped()]

    def close(self):
        for i, bias in enumerate(self.biases):
            if self.opened[i]:
                bias.close()
                self.opened[i] = False


__all__ = ["Session", "check_run", "check_structures"]
