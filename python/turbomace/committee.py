"""A committee of models: the mean, each member's value and the variance.

The members run back to back. On the CPU, and in the MD and relaxation drivers, they use one neighbour graph per
structure set: it is built once at the largest cutoff, and each member drops the edges beyond its own (the engines skip
an edge past ``r_max``). :meth:`Committee.compute` on CUDA lets each member search on the GPU. In the MD and
relaxation drivers the committee is a potential like :class:`~turbomace.SumModel` (the drivers run on the mean), and
MD logs the largest force deviation of every structure in the column ``force_dev``.

When the members share everything but their readouts (the heads of one multi-head model, or models exported with the
same backbone weights), :func:`mean_model` (or :meth:`Committee.mean_model`) compiles their mean into one model that
evaluates the shared layers once: the mean energy, forces and stress in one pass, without member values or variances.
"""

import numpy as np

from .composition import _SumEvaluator, _sum_outputs, without_correction
from ._evaluation import make_evaluator
from ._committee_mean import CommitteeMergeError, mean_program
from ._memory import share_workspace

__all__ = ["Committee", "CommitteeCalculator", "CommitteeMergeError", "mean_model", "mean_program"]

#: The additive outputs a committee averages (``compute``'s keys).
_KEYS = ("energy", "forces", "stress", "node_energy")
#: MACELES outputs, averaged when every member returns them (a committee of MACELES models).
_LES_KEYS = ("latent_charges", "les_energy", "les_node_energy")


def _same_correction(models):
    """Whether all ``models`` have the same D2, D3 or D4 correction, in the same precision."""
    kinds = [(m.dispersion, m._dispersion_state._context_options)
             for m in models if getattr(getattr(m, "dispersion", None), "model", None) in ("d2", "d3", "d4")]
    return len(kinds) == len(models) and all(kind == kinds[0] for kind in kinds)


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
    affine : bool, optional
        Evaluate a certified affine basis of final readouts when available. Full-rank or unsupported
        committees use direct evaluation. Force-deviation stopping decisions always use direct members.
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

    def __init__(self, models, max_force_dev=None, *, affine=False, **load_options):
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
        share_workspace(self.models)
        self.r_max = max(m.r_max for m in self.models)
        self.precision = "fp32" if all(m.precision in ("fp32", "mixed") for m in self.models) else "fp64"

        from ._committee_affine import model_basis

        self._basis = model_basis(self.models) if affine else None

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

        def graph(m):
            images = not m.is_cuda
            key = (tuple(int(z) for z in m.meta["atomic_numbers"]), images)
            if key not in graphs:
                cutoff = max(o.r_max for o in self.models
                             if (tuple(int(z) for z in o.meta["atomic_numbers"]), not o.is_cuda) == key)
                graphs[key] = build_graph(atoms_list, cutoff, m.species_of, images=images)
            return graphs[key]

        def evaluate(m):
            if m.is_cuda:  # as its own compute(), which searches on the GPU or keeps a list. Otherwise one list for all
                return m._compute(atoms_list[0] if single else atoms_list, forces, stress, node_energy,
                                  host_graph=lambda: graph(m))
            return m._compute_built(atoms_list, *graph(m), forces, stress, node_energy, single)

        shared = self.models if _same_correction(self.models) else ()
        with without_correction(*shared):
            members, basis = self._members(evaluate)
        if shared and atoms_list:  # once for all members
            correction = self.models[0]._compute_correction(atoms_list, forces, stress, node_energy, single)
            members = [{k: r[k] + correction[k] if k in correction else r[k] for k in r} for r in members]

        out = {}
        for k in _KEYS + _LES_KEYS:
            if all(k in r for r in members):
                comm = np.stack([np.asarray(r[k], dtype=np.float64) for r in members])
                if basis is not None:
                    selected = comm
                    comm = selected[0] + np.tensordot(basis[1], selected - selected[0], axes=1)
                    comm[basis[0]] = selected
                    offsets = comm - comm[0]
                    out[k] = comm[0] + offsets.mean(0)
                    out[k + "_var"] = offsets.var(0)
                else:
                    out[k] = comm.mean(0)
                    out[k + "_var"] = comm.var(0)
                out[k + "_comm"] = comm
        if forces:
            out["force_dev"] = np.sqrt(out["forces_var"].sum(-1))
        if single:
            for k in ("energy", "energy_var", "les_energy", "les_energy_var"):
                if k in out:
                    out[k] = float(out[k])
        return out

    def _members(self, evaluate):
        """The results of all members, or of the members of the affine basis, and that basis or ``None``."""
        basis = self._basis if self.max_force_dev is None else None
        if basis is None:
            members = [evaluate(m) for m in self.models]
        else:
            members = [evaluate(self.models[i]) for i in basis[0]]
            # If subtracting absolute energies loses half the available digits or more,
            # differences between members may be dominated by native summation roundoff.
            # Recover the remaining members directly, reusing the graph and selected results.
            unit = np.finfo(np.float32 if self.precision == "fp32" else np.float64).eps
            unstable = False
            for key in ("energy", "node_energy"):
                if len(members) > 1 and key in members[0]:
                    values = np.stack([m[key] for m in members])
                    unstable |= bool(np.any(np.ptp(values, axis=0) < np.sqrt(unit) * np.abs(values[0])))
            if unstable or any(not np.isfinite(value).all() for member in members for value in member.values()):
                known = dict(zip(basis[0], members))
                members = [known[i] if i in known else evaluate(m) for i, m in enumerate(self.models)]
                basis = None
        return members, basis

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
        # Native force and accumulation rounding is geometry-dependent. Preserve the exact
        # reference decision for any configured stopping threshold, including equality.
        basis = self._basis if self.max_force_dev is None else None
        if basis is None:
            models, weights = self.models, np.full(len(self), 1.0 / len(self))
        else:
            models = [self.models[i] for i in basis[0]]
            weights = basis[1].mean(0)
        terms = [(m, float(w), make_evaluator(m, structures, m.r_max + skin, stats, fixed_cell=fixed_cell))
                 for m, w in zip(models, weights)]
        return _CommitteeEvaluator(terms, self.max_force_dev, None if basis is None else basis[1])


class _CommitteeEvaluator(_SumEvaluator):
    """Mean potential and maximum population force deviation per structure."""

    def __init__(self, terms, max_force_dev, coefficients=None):
        super().__init__(terms)
        self.max_force_dev = max_force_dev
        self.covariance = None
        if coefficients is not None:
            import torch

            centred = coefficients - coefficients.mean(0)
            self.covariance = torch.as_tensor(centred.T @ centred / len(coefficients),
                                              device=terms[0][0].device, dtype=torch.float64)

    def evaluate(self, batch, positions, cell, *, rebuild, virial, forces=True, node_energy=False,
                 out=None, cache=None, reserve=None, reserve_bytes=0):
        import torch

        slots = self._slots(batch, positions, rebuild)
        rebuild = rebuild or batch.nl is None
        models = [model for model, _, _ in self.terms]
        shared = models if _same_correction(models) else ()
        with without_correction(*shared):
            parts = [(evaluator.evaluate(slot, positions, cell, rebuild=rebuild, virial=virial,
                                         forces=forces, node_energy=node_energy), weight)
                     for slot, (_, weight, evaluator) in zip(slots, self.terms)]
        keys = ["energy"] + (["forces"] if forces else []) + (["dE_dstrain"] if virial else [])
        if node_energy:
            keys.append("node_energy")
        if self.covariance is None:
            result = _sum_outputs(parts, keys)
        else:
            result = {}
            for key in keys:
                anchor = parts[0][0][key]
                correction = sum(weight * (part[key].double() - anchor.double()) for part, weight in parts[1:])
                result[key] = (anchor.double() + correction).to(anchor.dtype)
        if shared:  # once for the mean, as it cancels in the deviations
            evaluator, slot = self.terms[0][2], slots[0]
            pbc, cells = evaluator.host_geometry(slot, cell, slot.nl)
            charges = None if evaluator.charges is None else evaluator.charges[[item.index for item in batch.items]]
            models[0]._add_correction(positions.contiguous(), slot.species, slot.system32, len(slot.counts), slot.nl["version"],
                                      cell if cells is None else cells, pbc, charges,
                                      *(result.get(key) for key in ("energy", "forces", "dE_dstrain", "node_energy")))
        if rebuild:
            batch.nl = dict(ref=slots[0].nl["ref"], version=slots[0].nl["version"], components=slots)
        if forces:
            f = torch.stack([r["forces"] for r, _ in parts])
            if self.covariance is None:
                dev_atom = (f - f.mean(0)).square().mean(0).sum(-1).sqrt()
            else:
                delta = f.double() - f[0].double()
                variance = torch.einsum("iac,ij,jac->a", delta, self.covariance, delta)
                dev_atom = variance.clamp_min(0).sqrt().to(f.dtype)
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


_MODEL_OPTIONS = ("device", "precision", "radial", "spline_tol", "dispersion")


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
        options = [dict({k: getattr(m, k) for k in _MODEL_OPTIONS}, spline_mem_budget=m._spline_budget_option)
                   for m in loaded]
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
    from ase.calculators.calculator import all_changes

    from ._stress import stress_volume
    from .ase import _Calculator

    les = all(getattr(m, "is_les", False) for m in getattr(committee, "models", ()))

    class _CommitteeCalculator(_Calculator):
        implemented_properties = ["energy", "free_energy", "forces", "stress", "energies"] + (["charges"] if les else [])

        def __init__(self, committee, **kwargs):  # (a class is freed only by a collection, so it must not hold them)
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
    return _CommitteeCalculator(committee, **kwargs)
