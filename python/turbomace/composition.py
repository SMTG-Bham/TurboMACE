"""Add independent potentials on the same structures in inference, MD and relaxation."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from ._batching import _structure_list
from ._evaluation import make_evaluator
from ._memory import share_workspace


def _sum_outputs(parts, keys):
    """Accumulate into fresh arrays, never into an engine's reusable output buffers."""
    total = {}
    for result, count in parts:
        for key in keys:
            if key not in total:
                total[key] = result[key] * count
            elif count == 1:
                total[key] += result[key]
            else:
                total[key] += result[key] * count
    return total


def corrected(model):
    """Whether ``model`` is a loaded model on the CPU or CUDA with D2, D3 or D4."""
    return (getattr(getattr(model, "dispersion", None), "model", None) in ("d2", "d3", "d4") and hasattr(model, "program")
            and (model.device == "cpu" or getattr(model, "is_cuda", False)))


def same_program(a, b):
    """Whether two programs are the same model, with the same weights."""
    return (a is b or a.meta == b.meta and [op.to_json() for op in a.ops] == [op.to_json() for op in b.ops]
            and a.tensors.keys() == b.tensors.keys() and all(np.array_equal(a.tensors[k], b.tensors[k]) for k in a.tensors))


@contextmanager
def without_correction(*models):
    """The models without their dispersion correction, which the caller adds by :meth:`TurboMACE._add_correction`."""
    kept = [(model, model.dispersion, model._dispersion_state) for model in models]
    for model in models:
        model.dispersion = model._dispersion_state = None
    try:
        yield
    finally:
        for model, dispersion, state in kept:
            model.dispersion, model._dispersion_state = dispersion, state


class SumModel:
    """Sum the energies and their derivatives from loaded models on the same CPU or CUDA device.

    Each component owns its species mapping, input features, neighbour graph and cutoff.
    Only additive observables (energy, forces, stress and atomic energies) are returned.
    """

    supports_domains = False

    def __init__(self, *models):
        self.models = tuple(term for model in models
                            for term in (model.models if isinstance(model, SumModel) else (model,)))
        if not self.models:
            raise ValueError("SumModel needs at least one model")
        devices = {str(model.device) for model in self.models}
        if len(devices) != 1:
            raise ValueError("SumModel needs all models on the same device")
        self.device = devices.pop()
        self.is_cuda = self.device.startswith("cuda")
        if self.device != "cpu" and not self.is_cuda:
            raise NotImplementedError("SumModel supports CPU and CUDA")
        share_workspace(self.models)
        self.r_max = max(model.r_max for model in self.models)
        self.precision = "fp32" if all(getattr(m, "precision", None) in ("fp32", "mixed") for m in self.models) else "fp64"

    @staticmethod
    def species_of(numbers):
        return np.asarray(numbers, dtype=np.int32)

    def _terms(self):
        # Repeated use of a loaded engine must share its one resident neighbour graph.
        terms = {}
        for model in self.models:
            terms[id(model)] = (model, terms.get(id(model), (None, 0))[1] + 1)
        return terms.values()

    def compute(self, atoms_list, forces=True, stress=True, node_energy=False, max_atoms=None):
        """Sum additive properties for one ASE structure or an iterable, as in TurboMACE.compute."""
        structures, single = _structure_list(atoms_list)
        atoms = structures[0] if single else structures
        options = dict(forces=forces, stress=stress, node_energy=node_energy, max_atoms=max_atoms)
        parts = ((model.compute(atoms, **options), count) for model, count in self._terms())
        keys = ["energy"] + (["forces"] if forces else []) + (["stress"] if stress else [])
        return _sum_outputs(parts, keys + (["node_energy"] if node_energy else []))

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        skin = r_list - self.r_max
        terms = [(model, count, make_evaluator(model, structures, model.r_max + skin, stats, fixed_cell=fixed_cell))
                 for model, count in self._terms()]
        return _SumEvaluator(terms)


class _SumEvaluator:
    def __init__(self, terms):
        self.terms = terms

    def _slots(self, batch, positions, rebuild):
        """Each term's view of the batch: new ones (own topology and element indices) when the list is rebuilt."""
        import torch

        if rebuild or batch.nl is None:
            # Refill can replace or reorder the packed rows. Give each potential its own
            # topology and element indices, and keep the outer skin reference for the driver.
            numbers = np.concatenate([item.numbers for item in batch.items])
            return [SimpleNamespace(items=batch.items, counts=batch.counts, system=batch.system,
                                    system32=batch.system32, pbc=batch.pbc, n_atoms=batch.n_atoms,
                                    species=torch.as_tensor(model.species_of(numbers), dtype=torch.int32,
                                                            device=positions.device), nl=None)
                    for model, _, _ in self.terms]
        return batch.nl["components"]

    def build(self, batch, positions, cell):
        """Replace the neighbour graphs of all terms without evaluating a model."""
        slots = self._slots(batch, positions, True)
        for slot, (_, _, evaluator) in zip(slots, self.terms):
            evaluator.build(slot, positions, cell)
        batch.nl = dict(ref=slots[0].nl["ref"], version=slots[0].nl["version"], components=slots)

    def evaluate(self, batch, positions, cell, *, rebuild, virial, forces=True, node_energy=False,
                 out=None, cache=None, reserve=None, reserve_bytes=0):
        slots = self._slots(batch, positions, rebuild)
        rebuild = rebuild or batch.nl is None
        parts = ((evaluator.evaluate(slot, positions, cell, rebuild=rebuild, virial=virial,
                                     forces=forces, node_energy=node_energy), count)
                 for slot, (_, count, evaluator) in zip(slots, self.terms))
        keys = ["energy"] + (["forces"] if forces else []) + (["dE_dstrain"] if virial else [])
        result = _sum_outputs(parts, keys + (["node_energy"] if node_energy else []))
        if rebuild:
            batch.nl = dict(ref=slots[0].nl["ref"], version=slots[0].nl["version"], components=slots)
        if out is not None:
            for key, dest in zip(("energy", "forces", "dE_dstrain"), out):
                if key in result and dest is not None:
                    result[key] = dest.copy_(result[key])
        return result
