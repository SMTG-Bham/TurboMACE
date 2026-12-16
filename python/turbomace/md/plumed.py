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
- **First slice.** Independent structures in one batch on one device, at fixed cells (NVE or a thermostat), with
  constant target temperatures, starting fresh. Barostats, Monte Carlo moves, replica exchange, ``domains=``,
  ``MultiGPU``, HMA, ramps, ``first_step`` and batches that split are refused before any PLUMED file is opened.
"""


def check_run(md, bias, first_step, exchange):
    """Refuse what the first slice does not cover, before anything is opened."""
    from ..pimd.plumed import PlumedBias

    if not isinstance(bias, PlumedBias):
        raise TypeError(f"MD bias must be a turbomace.pimd.PlumedBias, got {type(bias).__name__}")
    if first_step:
        raise ValueError("first_step with a PLUMED bias: a continued run needs PLUMED's history and its last forces, "
                         "which MD does not checkpoint yet; start the run afresh")
    if exchange is not None:
        raise NotImplementedError("replica exchange with a PLUMED bias is not implemented")
    if md.domains is not None or type(md.model).__name__ == "MultiGPU":
        raise NotImplementedError("a PLUMED bias needs a single-device run (not domains= or MultiGPU)")
    if md.hma is not None:
        raise NotImplementedError("HMA with a PLUMED bias is not implemented")
    if md.ensemble.barostat is not None:
        raise NotImplementedError("a PLUMED bias with a barostat is not tested yet: run at fixed cell (NVE or NVT)")
    if any(getattr(c, "evaluates", False) for c in md.ensemble.components):
        raise NotImplementedError("a PLUMED bias with components that evaluate trial geometries (Monte Carlo moves) "
                                  "is not implemented")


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


class _View:
    """The batch as the PIMD bias reads a state: one walker per structure, the positions as the centroids."""

    def __init__(self, b, kB):  # once per batch: no host sync per step beyond PLUMED's own copies
        self.b = b
        self.W, self.A = b.S, b.n_atoms
        self.offsets = b.offsets
        self.masses = b.mass
        self.pbc = b.pbc.reshape(b.S, -1).all(1).tolist()  # (a device tensor)
        self.device = b.pos.device
        self.temperature = b.kt / kB

    @property
    def cells(self):
        return self.b.cell

    def kt(self):
        return self.b.kt

    def centroid(self):
        return self.b.pos


class Session:
    """The run's PLUMED contexts, one per structure in input order, opened at the first batch."""

    def __init__(self, bias, n, timestep_fs, kB):
        self.bias, self.timestep, self.kB = bias, float(timestep_fs), kB
        self.walkers = list(range(n))  # structure index of each open context
        self.opened = False

    def start(self, b, results):
        """A batch starts: open the contexts, or drop those of structures that finished as failed."""
        idx = [it.index for it in b.items]
        if self.opened:
            gone = [w for w, i in enumerate(self.walkers) if i not in idx and results[i] is not None]
            if gone:
                self.discard()
                self.bias.drop(gone)
                self.walkers = [i for w, i in enumerate(self.walkers) if w not in gone]
        if idx != self.walkers:
            raise NotImplementedError(
                f"MD with a PLUMED bias runs every structure in one batch; this batch holds structures {idx} of "
                f"{self.walkers}. Raise max_atoms or max_systems (or give the device more memory)")
        self.view = _View(b, self.kB)
        if not self.opened:
            self.bias.setup(self.view, self.timestep, restart=False)
            self.opened = True

    def discard(self):
        """Forget an evaluation that was not committed (its step is taken again): PLUMED changed nothing yet."""
        if self.bias.pending is not None:
            self.bias.discard_evaluation(self.bias.pending)

    def apply(self, b, step):
        """Add the bias at ``b.pos`` to the model's energy, forces and virial (``b.bias_energy`` keeps its energy)."""
        self.discard()
        B, F, S = self.bias.evaluate_with_model(step, self.view, b.energy[None], b.forces[None],
                                                virial=None if b.W is None else b.W[None])
        b.bias_energy = B.to(b.energy.dtype)
        b.energy = b.energy + b.bias_energy
        b.forces = b.forces + F.to(b.forces.dtype)
        if b.W is not None:
            b.W = b.W + S.to(b.W.dtype)

    def started(self, step):
        """After a batch's first evaluation: update PLUMED at a fresh start, not at a step it already has."""
        if self.bias.last_update == step:
            self.discard()
        else:
            self.bias.commit(step)

    def commit(self, step):
        self.bias.commit(step)

    def close(self):
        if self.opened:
            self.bias.close()
            self.opened = False


__all__ = ["Session", "check_run", "check_structures"]
