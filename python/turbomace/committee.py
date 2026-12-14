"""A committee of models: the mean, each member's value and the variance.

The members run back to back on one neighbour graph per structure set: the graph is built once at the largest
cutoff, and each member drops the edges beyond its own (the engines skip an edge past ``r_max``). In the MD and
relaxation drivers the committee is a potential like :class:`~turbomace.SumModel` (the drivers run on the mean), and
MD logs the largest force deviation of every structure in the column ``force_dev``.

When the members share everything but their readouts (the heads of one multi-head model, or models exported with the
same backbone weights), :func:`mean_model` (or :meth:`Committee.mean_model`) compiles their mean into one model that
evaluates the shared layers once: the mean energy, forces and stress in one pass, without member values or variances.
"""

import numpy as np

from ._batching import _structure_list
from .composition import _SumEvaluator, _sum_outputs
from ._evaluation import make_evaluator
from ._committee_mean import CommitteeMergeError, mean_program

__all__ = ["Committee", "CommitteeCalculator", "CommitteeMergeError", "mean_model", "mean_program"]

#: The additive outputs a committee averages (``compute``'s keys).
_KEYS = ("energy", "forces", "stress", "node_energy")
#: MACELES outputs, averaged when every member returns them (a committee of MACELES models).
_LES_KEYS = ("latent_charges", "les_energy", "les_node_energy")


class Committee:
    """Several models evaluated on the same structures, with their mean, per-member values and variance.

    Parameters
    ----------
    models : sequence of TurboMACE or str or path-like
        Two or more loaded models or ``.tmace`` paths, all on the same CPU or CUDA device. Paths are loaded with
        ``load_options``.
    max_force_dev : float, optional
        In the MD and relaxation drivers: a structure whose largest per-atom force deviation (eV/Angstrom, below)
        exceeds this value stops, as a failed structure, at its last step below it (an out-of-distribution guard
        for active learning). ``None`` (default) never stops.
    **load_options
        Options of :func:`turbomace.load` (``device``, ``precision``, ...) for the members given as paths, by the rule
        of :func:`~turbomace.model.as_model`.

    Notes
    -----
    For a property ``x`` :meth:`compute` returns ``x`` (the mean over the members), ``x_comm`` (the members'
    values, stacked on a new first axis) and ``x_var`` (the population variance over the members, ``ddof=0``),
    for the energy, forces, stress and per-atom energies, and, when every member is a MACELES model, for
    ``latent_charges``, ``les_energy`` and ``les_node_energy``; ``force_dev`` is the per-atom force deviation
    ``sqrt(sum_c var(F_c))`` (eV/Angstrom, shape ``(N,)``).
    """

    supports_domains = False

    def __init__(self, models, max_force_dev=None, **load_options):
        from .model import as_model

        models = list(models)
        if len(models) < 2:
            raise ValueError("a Committee needs at least two models")
        self.models = tuple(as_model(m, **load_options) for m in models)
        devices = {str(m.device) for m in self.models}
        if len(devices) != 1:
            raise ValueError(f"a Committee needs all models on one device, got {sorted(devices)}")
        self.device = devices.pop()
        self.is_cuda = self.device.startswith("cuda")
        if self.device != "cpu" and not self.is_cuda:
            raise NotImplementedError("a Committee runs on CPU and CUDA models")
        if any(getattr(m, "is_polar", False) for m in self.models):
            raise NotImplementedError("a Committee of polar models is not supported")
        if max_force_dev is not None:
            max_force_dev = float(max_force_dev)
            if not (np.isfinite(max_force_dev) and max_force_dev > 0):
                raise ValueError("max_force_dev must be positive and finite, or None")
        self.max_force_dev = max_force_dev
        self.r_max = max(m.r_max for m in self.models)
        self.precision = "fp32" if all(m.precision in ("fp32", "mixed") for m in self.models) else "fp64"

    def __len__(self):
        return len(self.models)

    @staticmethod
    def species_of(numbers):
        return np.asarray(numbers, dtype=np.int32)

    def compute(self, atoms_list, forces=True, stress=True, node_energy=False):
        """Evaluate every member on one or several structures; the shapes and units of :meth:`TurboMACE.compute`.

        Returns
        -------
        dict
            The means under the usual keys, the members' values under ``<key>_comm`` (members first), the population
            variances under ``<key>_var`` and, with ``forces``, the per-atom force deviation ``force_dev``.
        """
        from .model import _atoms_sequence
        from .neighbors import build_graph

        atoms_list, single = _atoms_sequence(atoms_list)
        graphs = {}  # one graph per species mapping and position format, at the largest cutoff of its members
        members = []
        for m in self.models:
            images = not m.is_cuda
            key = (tuple(int(z) for z in m.meta["atomic_numbers"]), images)
            if key not in graphs:
                cutoff = max(o.r_max for o in self.models
                             if (tuple(int(z) for z in o.meta["atomic_numbers"]), not o.is_cuda) == key)
                graphs[key] = build_graph(atoms_list, cutoff, m.species_of, images=images)
            g, cells, pbcs = graphs[key]
            members.append(m._compute_built(atoms_list, g, cells, pbcs, forces, stress, node_energy, single))
        out = {}
        for k in _KEYS + _LES_KEYS:
            if all(k in r for r in members):
                comm = np.stack([np.asarray(r[k], dtype=np.float64) for r in members])
                out[k] = comm.mean(0)
                out[k + "_comm"] = comm
                out[k + "_var"] = comm.var(0)
        if forces:
            out["force_dev"] = np.sqrt(out["forces_var"].sum(-1))
        if single:
            for k in ("energy", "energy_var", "les_energy", "les_energy_var"):
                if k in out:
                    out[k] = float(out[k])
        return out

    def mean_model(self, weights=None):
        """The members' mean as one model that evaluates their shared layers once (see :func:`mean_model`).

        The model gives the mean only: no member values, variances or force deviation, and ``max_force_dev`` does not
        apply to it. Use the committee itself when any of those is needed.

        Raises
        ------
        CommitteeMergeError
            If the members do not share everything but their readouts.
        """
        return mean_model(self.models, weights=weights)

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        skin = r_list - self.r_max
        terms = [(m, 1.0 / len(self.models), make_evaluator(m, structures, m.r_max + skin, stats,
                                                           fixed_cell=fixed_cell)) for m in self.models]
        return _CommitteeEvaluator(terms, self.max_force_dev)


class _CommitteeEvaluator(_SumEvaluator):
    """The drivers' evaluator: the members' mean (``SumModel``'s evaluator with weights ``1/n``), and per structure the
    largest per-atom force deviation, kept on the batch as ``force_dev`` for the MD log (no host sync)."""

    def __init__(self, terms, max_force_dev):
        super().__init__(terms)
        self.max_force_dev = max_force_dev

    def evaluate(self, batch, positions, cell, *, rebuild, virial, forces=True, node_energy=False,
                 out=None, cache=None, reserve=None, reserve_bytes=0):
        import torch

        slots = self._slots(batch, positions, rebuild)
        rebuild = rebuild or batch.nl is None
        parts = [(evaluator.evaluate(slot, positions, cell, rebuild=rebuild, virial=virial,
                                     forces=forces, node_energy=node_energy), weight)
                 for slot, (_, weight, evaluator) in zip(slots, self.terms)]
        keys = ["energy"] + (["forces"] if forces else []) + (["dE_dstrain"] if virial else [])
        result = _sum_outputs(parts, keys + (["node_energy"] if node_energy else []))
        if rebuild:
            batch.nl = dict(ref=slots[0].nl["ref"], version=slots[0].nl["version"], components=slots)
        if forces:
            f = torch.stack([r["forces"] for r, _ in parts])
            dev_atom = (f - f.mean(0)).square().mean(0).sum(-1).sqrt()
            system = batch.system.to(dev_atom.device).long()
            dev = torch.zeros(len(batch.counts), dtype=dev_atom.dtype, device=dev_atom.device)
            batch.force_dev = dev.scatter_reduce(0, system, dev_atom, reduce="amax", include_self=True)
            if self.max_force_dev is not None:  # stop the structure: the drivers treat it as failed
                result["energy"] = torch.where(batch.force_dev > self.max_force_dev,
                                               torch.full_like(result["energy"], float("nan")), result["energy"])
        if out is not None:
            for key, dest in zip(("energy", "forces", "dE_dstrain"), out):
                if key in result and dest is not None:
                    result[key] = dest.copy_(result[key])
        return result


_MODEL_OPTIONS = ("device", "precision", "radial", "spline_tol", "spline_mem_budget", "dispersion")


def mean_model(models, weights=None, **load_options):
    """The mean of a shared-trunk committee as one :class:`~turbomace.TurboMACE` model.

    The members' shared layers run once, and one readout per energy term computes the mean of their readouts exactly
    (:func:`mean_program`). The model is an ordinary model: MD, relaxations, the ASE calculator and
    :meth:`~turbomace.program.Program.save` (for LAMMPS) take it. It gives the mean energy and its derivatives only:
    no member values, variances or force deviation. A committee that is not eligible raises instead of falling back,
    so the members' own evaluation (:class:`Committee`) stays the path for independently trained models.

    Parameters
    ----------
    models : sequence of TurboMACE or Program or path-like
        Two or more members, or one multi-head model or program (its heads are the members).
    weights : sequence of float, optional
        The members' weights, summing to one (default: the mean).
    **load_options
        Options of :func:`turbomace.load`. Without them the model is loaded as the members were (device, precision,
        radial functions; the members must agree), or with :func:`turbomace.load`'s defaults for programs and paths.

    Returns
    -------
    TurboMACE

    Raises
    ------
    CommitteeMergeError
        If the members do not share everything but their readouts (the message names the first difference).
    """
    from .model import TurboMACE, load

    models = list(models) if not isinstance(models, (str, bytes)) and hasattr(models, "__iter__") else [models]
    loaded = [m for m in models if isinstance(m, TurboMACE)]
    if loaded and not load_options:
        options = [{k: getattr(m, k) for k in _MODEL_OPTIONS} for m in loaded]
        if any(o != options[0] for o in options):
            raise CommitteeMergeError("the members were loaded with different options (device, precision, radial, "
                                      "spline_tol, spline_mem_budget, dispersion): pass the mean model's options")
        load_options = options[0]
    programs = [m.program if isinstance(m, TurboMACE) else m for m in models]
    return load(mean_program(programs, weights=weights), **load_options)


def _results_from(res):
    """The ASE calculator's results from :meth:`Committee.compute` (one structure)."""
    from ase.stress import full_3x3_to_voigt_6_stress

    out = {"energy": res["energy"], "free_energy": res["energy"], "forces": res["forces"],
           "energy_comm": res["energy_comm"], "energy_var": res["energy_var"],
           "forces_comm": res["forces_comm"], "forces_var": res["forces_var"], "force_dev": res["force_dev"]}
    if "stress" in res:
        out["stress"] = full_3x3_to_voigt_6_stress(res["stress"])
        out["stress_comm"] = np.stack([full_3x3_to_voigt_6_stress(s) for s in res["stress_comm"]])
        out["stress_var"] = full_3x3_to_voigt_6_stress(res["stress_var"])
    if "node_energy" in res:
        out["energies"] = res["node_energy"]
        out["energies_comm"] = res["node_energy_comm"]
        out["energies_var"] = res["node_energy_var"]
    if "latent_charges" in res:  # a committee of MACELES models: the mean latent charges as ASE's charges
        out["charges"] = res["latent_charges"]
        out["charges_comm"] = res["latent_charges_comm"]
        out["charges_var"] = res["latent_charges_var"]
    return out


def CommitteeCalculator(committee, **kwargs):
    """An ASE calculator of a :class:`Committee` (``turbomace.committee.CommitteeCalculator(Committee([...]))``).

    ``results`` holds the means under ASE's names (``energy``, ``forces``, ``stress`` (when the cell spans a volume),
    ``energies`` when asked, and for a committee of MACELES models the latent ``charges``), each member's
    values under ``<name>_comm`` and the population variances under ``<name>_var``, and the per-atom force deviation
    ``force_dev``. ``kwargs`` are ASE's own calculator keywords.
    """
    from ase.calculators.calculator import Calculator, all_changes

    from ._stress import stress_volume

    les = all(getattr(m, "is_les", False) for m in getattr(committee, "models", ()))

    class _CommitteeCalculator(Calculator):
        implemented_properties = ["energy", "free_energy", "forces", "stress", "energies"] + (["charges"] if les else [])

        def __init__(self):
            super().__init__(**kwargs)
            self.committee = committee

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            stress = stress_volume(self.atoms.cell.array, self.atoms.pbc) > 0
            res = self.committee.compute(self.atoms, forces=True, stress=stress,
                                         node_energy="energies" in properties)
            self.results.update(_results_from(res))

    if not isinstance(committee, Committee):
        raise TypeError("CommitteeCalculator takes a turbomace.committee.Committee")
    return _CommitteeCalculator()
