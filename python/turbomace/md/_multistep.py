"""Forces of ``MD(model, fast_model=..., full_every=K)``: the impulse (r-RESPA) split inside ordinary velocity Verlet.

With ``F = F_fast + (F_model - F_fast)`` the impulse method kicks the velocities by ``K dt / 2 (F_model - F_fast)``
before and after every ``K`` inner steps of ``F_fast`` (Tuckerman, Berne and Martyna, J. Chem. Phys. 97, 1990 (1992)).
A velocity-Verlet step of the driver kicks by ``dt / 2`` times the force of the step before it and of its own, so the
same trajectory follows from the ordinary driver with the force

``F_fast + K (F_model - F_fast)`` at steps that are multiples of ``K``, and ``F_fast`` at the others.

Thermostats, constraints, batches, replays and step graphs therefore need no second code path. The force depends on
the number of the step alone, which the driver leaves on the batch (``batch.force_step``), so a step taken again or a
batch split and started again gets the same one.
"""

import os
from contextlib import contextmanager

import numpy as np

from .._evaluation import make_evaluator
from ..composition import SumModel, _SumEvaluator


def check_ensemble(ensemble):
    """Refuse components that use the force for anything but the kick, or that move the cell."""
    from .thermostats import Andersen, Berendsen, Bussi, Langevin, NoseHooverChain

    allowed = (Langevin, Bussi, Berendsen, Andersen, NoseHooverChain)
    bad = [type(c).__name__ for c in ensemble.components if type(c) not in allowed]
    if bad or ensemble.varies_cell:
        raise NotImplementedError(f"fast_model supports NVE and NVT with {', '.join(c.__name__ for c in allowed)} at a "
                                  f"fixed cell, not {', '.join(bad) or type(ensemble).__name__}")


def check_steps(every, **counts):
    """``counts`` (steps, first_step, log_interval) end or log at steps with a model evaluation."""
    for name, n in counts.items():
        if n % every:
            raise ValueError(f"{name} must be a multiple of full_every ({every}): energies and forces of the model "
                             "exist at those steps only")


def split_model(model, fast, every):
    """The potential of the run; a path or program is loaded on the device and in the precision of ``model``."""
    from ..model import resolve_potential
    from ..program import Program

    options = {}
    if isinstance(fast, (str, os.PathLike)) and _corrected(model):
        fast = Program.load(os.fspath(fast))
    if isinstance(fast, Program) and _corrected(model) and _same_program(model.program, fast):
        return CorrectionSplit(model, every)
    if isinstance(fast, (Program, str, os.PathLike)):
        options = dict(device=str(model.device), precision=getattr(model, "precision", "fp64"))
        if options["device"] == "cpu":
            options["num_threads"] = getattr(model, "num_threads", None)
    return SplitModel(model, resolve_potential(fast, "fast_model", needs=("compute_torch", "_batched_evaluator"),
                                               **options), every)


def _corrected(model):
    """Whether ``model`` is a loaded model on the CPU or CUDA with D2, D3 or D4."""
    return (getattr(getattr(model, "dispersion", None), "model", None) in ("d2", "d3", "d4") and hasattr(model, "program")
            and (model.device == "cpu" or getattr(model, "is_cuda", False)))


def _same_program(a, b):
    return (a is b or a.meta == b.meta and [op.to_json() for op in a.ops] == [op.to_json() for op in b.ops]
            and a.tensors.keys() == b.tensors.keys() and all(np.array_equal(a.tensors[k], b.tensors[k]) for k in a.tensors))


def _engines(model):
    """The loaded models inside a sum or a committee."""
    return [m for part in model.models for m in _engines(part)] if hasattr(model, "models") else [model]


class SplitModel(SumModel):
    """The potential of a multiple-time-step run. Only the MD driver can evaluate it (``batch.force_step``)."""

    def __init__(self, model, fast, every):
        # one engine holds one prepared graph, so no engine may serve both
        if {id(m) for m in _engines(model)} & {id(m) for m in _engines(fast)}:
            raise ValueError("fast_model must not be the model itself or one of its members: load it a second time")
        super().__init__(fast, model)
        self.models = fast, model  # a composite model stays one term
        self.every = int(every)

    def compute(self, *args, **kwargs):
        raise TypeError("a multiple-time-step potential has no energy of its own")

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        skin = r_list - self.r_max
        fast, full = (make_evaluator(m, structures, m.r_max + skin, stats, fixed_cell=fixed_cell) for m in self.models)
        return _SplitEvaluator([(self.models[0], 1, fast), (self.models[1], 1, full)], self.every, stats)


class _SplitEvaluator(_SumEvaluator):
    def __init__(self, terms, every, stats):
        super().__init__(terms)
        self.every, self.stats = every, stats

    def evaluate(self, batch, positions, cell, *, rebuild, virial, forces=True, node_energy=False,
                 out=None, cache=None, reserve=None, reserve_bytes=0):
        slots = self._slots(batch, positions, rebuild)
        rebuild = rebuild or batch.nl is None
        full_step = batch.force_step % self.every == 0
        fast, full = (evaluator for _, _, evaluator in self.terms)
        # always the same buffers: the engine captures its CUDA graph again when they change
        result = fast.evaluate(slots[0], positions, cell, rebuild=rebuild, virial=False, out=out)
        if full_step:
            model = full.evaluate(slots[1], positions, cell, rebuild=rebuild, virial=virial)
            self.stats.full_evaluations += 1
            fast_forces = result["forces"] if out is None else result["forces"].clone()
            # what the log and the result report, instead of the kick
            batch.split_forces = model["forces"], fast_forces
            if hasattr(slots[1], "force_dev"):  # a Committee
                batch.force_dev = slots[1].force_dev
            result = dict(model, forces=fast_forces + self.every * (model["forces"] - fast_forces))
            if out is not None:
                for key, dest in zip(("energy", "forces", "dE_dstrain"), out):
                    if key in result and dest is not None:
                        result[key] = dest.copy_(result[key])
        else:
            if rebuild:  # both lists start from the positions the skin is measured from
                full.build(slots[1], positions, cell)
            if virial:  # nothing reads it at these steps
                strain = out[2] if out is not None else positions.new_zeros(len(batch.counts), 3, 3)
                result = dict(result, dE_dstrain=strain)
        if rebuild:
            batch.nl = dict(ref=slots[0].nl["ref"], version=slots[0].nl["version"], components=slots)
        return result


class CorrectionSplit(SplitModel):
    """A model with a dispersion correction whose fast model is the same one without it: one engine and one list of
    neighbours serve both, and the steps with the correction evaluate the engine once."""

    def __init__(self, model, every):
        SumModel.__init__(self, model)
        self.models = model, model
        self.every = int(every)

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        model = self.models[0]
        evaluator = make_evaluator(model, structures, r_list, stats, fixed_cell=fixed_cell)
        return _CorrectionEvaluator([(model, 1, evaluator)], self.every, stats)


@contextmanager
def _without_correction(model):
    kept = model.dispersion, model._dispersion_state
    model.dispersion = model._dispersion_state = None
    try:
        yield
    finally:
        model.dispersion, model._dispersion_state = kept


class _CorrectionEvaluator(_SumEvaluator):
    def __init__(self, terms, every, stats):
        super().__init__(terms)
        self.every, self.stats = every, stats

    def evaluate(self, batch, positions, cell, *, rebuild, virial, forces=True, node_energy=False,
                 out=None, cache=None, reserve=None, reserve_bytes=0):
        slots = self._slots(batch, positions, rebuild)
        rebuild = rebuild or batch.nl is None
        (model, _, evaluator), slot = self.terms[0], slots[0]
        full_step = batch.force_step % self.every == 0
        with _without_correction(model):
            result = evaluator.evaluate(slot, positions, cell, rebuild=rebuild, virial=virial and full_step, out=out)
        if full_step:
            fast = result["forces"]
            energy, slow = (result[key].new_zeros(result[key].shape) for key in ("energy", "forces"))
            pbc, cells = evaluator.host_geometry(slot, cell, slot.nl)
            charges = None if evaluator.charges is None else evaluator.charges[[item.index for item in batch.items]]
            model._add_correction(positions.contiguous(), slot.species, slot.system32, len(slot.counts), slot.nl["version"],
                                  cell if cells is None else cells, pbc, charges, energy, slow,
                                  result["dE_dstrain"] if virial else None)
            self.stats.full_evaluations += 1
            batch.split_forces = fast + slow, fast.clone()
            # in place: ``out`` are the buffers of the captured steps
            result["energy"].add_(energy)
            fast.add_(slow, alpha=self.every)
        elif virial:  # nothing reads it at these steps
            strain = out[2] if out is not None else positions.new_zeros(len(batch.counts), 3, 3)
            result = dict(result, dE_dstrain=strain)
        if rebuild:
            batch.nl = dict(ref=slot.nl["ref"], version=slot.nl["version"], components=slots)
        return result


def fast_error(b):
    """Per system ``|F_model - F_fast| / |F_model|`` at the last model evaluation, mass weighted (0 without forces)."""
    model, fast = b.split_forces
    w = b.inv_mass[:, None]
    size = b.sum((model ** 2 * w).sum(1))
    return (b.sum(((model - fast) ** 2 * w).sum(1)) / size.where(size > 0, size.new_ones(()))).sqrt()


def model_forces(b):
    """The model's forces on the host at the last step (constraints projected, as in an ordinary run)."""
    forces = b.split_forces[0]
    if b.constraints is not None:
        forces = forces.clone()
        b.constraints.forces(b, b.pos, forces, b.energy.clone())
    return np.asarray(forces.cpu().numpy(), dtype=np.float64)
