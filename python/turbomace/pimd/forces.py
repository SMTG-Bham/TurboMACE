"""Physical forces on every bead of every walker from one model.

A force request is the ring-polymer positions ``q`` ``[P, A, 3]``; the reply is ``energy [P, W]``, ``forces
[P, A, 3]`` (minus the gradient of the energy, eV/Angstrom) and, on request, ``dE_dstrain [P, W, 3, 3]`` (the
engine's strain derivative, ``+dE/d(strain)``; the virial in the ``sum r (x) F`` convention is its negative), all
float64 on the model's device (the CPU for a Metal model) in request order. Each (bead, walker) pair is one system
of the engine (rows ``s A + a`` of ``q.view(P * A, 3)``, system ``s W + walker[a]``), so the model never couples
beads or walkers, and its batching, tiling and memory management are used unchanged.

The systems are evaluated in microbatches: consecutive runs of whole systems under the atom budget ``max_atoms``.
By default one microbatch holds everything, so the engine owns its graph between rebuilds (it tiles a call that
does not fit in memory by itself), and only an out-of-memory error splits it. Each microbatch keeps a Verlet-skin
neighbour list; all are rebuilt together when any of them could have missed a pair
(:func:`turbomace.neighbors.skin_bound`). An out-of-memory error
on CUDA or HIP halves the microbatch and evaluates the same coordinates again. The retry uses no random
numbers and leaves the bias and sampler state unchanged.

Model inputs are wrapped per ring polymer: at each rebuild every atom gets the lattice translation that brings its
centroid into the cell, and all of its beads are shifted by it (``state.image``). The paths in ``q`` stay
continuous, so springs and centroids never need a minimum image.

``TM_PIMD_CENTROID=1`` builds candidate pairs once per walker at the centroid, with the radius enlarged by twice
the largest bead spread, then replicates them over the beads. The ordinary per-bead displacement bound remains
valid: every pair inside the Verlet radius at rebuild is present. Extra candidates can increase inference work,
so this is opt-in; large bead spreads and large/regenerated graphs keep the per-bead search.
"""

from __future__ import annotations

import os

import numpy as np

from .._batching import _is_device_oom
from .._driver_graph import build_graph, graph_inputs
from .._threads import omp_threads
from .normal_modes import contract, contraction, expand_forces

__all__ = ["BeadForces", "ContractedForces", "Contraction"]


def _bead_device(tm):
    """Resolve the state device before allocating any bead or propagator tensors."""
    import torch

    if getattr(tm, "is_hip", False):
        from .._hip_sim import require_opt_in, simulation_device

        require_opt_in("TM_HIP_PIMD", "path-integral runs on HIP models")
        return simulation_device(tm, torch, "path-integral sampling")
    return torch.device(tm.device) if getattr(tm, "is_cuda", False) else torch.device("cpu")


def _has_dipole(model):
    return bool(getattr(model, "is_polar", False) or getattr(model, "is_field", False))


def bead_inputs(model, structures):
    """Model inputs for a bead adapter, in walker order (including charge, spin, field and embeddings)."""
    from ..embedding import driver_features, select_features
    from ..polar import system_inputs

    kw = system_inputs(structures, dispersion=getattr(model, "dispersion", None),
                       polar=_has_dipole(model))
    return dict(charges=kw.get("total_charges"), spins=kw.get("total_spins"), fields=kw.get("external_fields"),
                features=select_features(driver_features(model, structures), slice(None)))


def bead_input_identity(model, atoms):
    """Identify the actual charges, spins, fields, head and embedding inputs of one walker."""
    from .config import array_digest

    inputs = bead_inputs(model, [atoms])
    features = inputs.pop("features") or {}
    record = {k: array_digest(v) for k, v in inputs.items() if v is not None}
    record.update({f"feature.{k}": array_digest(v) for k, v in features.items()})
    return record


def _check_shape(result, name, expected):
    """Check metadata before tensor assignment can broadcast an incomplete response."""
    shape = getattr(result.get(name), "shape", None)
    if shape != expected:
        raise RuntimeError(f"BeadForces expected {name} of shape {expected}, got {shape}")


class BeadForces:
    """Force adapter of a path-integral run.

    Parameters
    ----------
    model : TurboMACE, str or os.PathLike
        A loaded model or a ``.tmace`` path (loaded on the CPU), or a duck-typed stand-in with ``compute_torch``.
    state : RingPolymerState
        The run's state (its layout, species, cells and periodicity; positions are read at each call).
    skin : float
        Verlet skin (Angstrom); the lists hold pairs up to ``r_max + skin``.
    max_atoms : int, optional
        Atoms per microbatch (default: all bead systems in one call; the engine tiles large calls itself and an
        out-of-memory error halves the microbatch).
    charges : sequence of float, optional
        Total charge of every walker for D4 or polar electrostatics.
    spins, fields : array_like, optional
        Spin multiplicities and external fields, one row per walker. MACEField returns one
        total dipole per bead system (available as ``field_dipoles [P,W,3]``). PolarMACE fills
        ``bead_charges [P,A]`` and ``bead_dipoles [P,A,3]`` (atomic dipoles, e Angstrom).
    features : dict of str to array_like, optional
        Joint-embedding features (e.g. ``total_charge``, ``total_spin``) with one row per walker, or one row per
        atom of the walkers (state order) for a per-atom feature
        (:func:`turbomace.embedding.driver_features`). Every bead of a walker gets its walker's row. Required for a
        model with a joint embedding whose walkers are not at the default charge and spin.
    fixed_cell : bool
        The cells never change (default). ``False`` for a barostat: the lists keep integer images, whose
        Cartesian shifts follow the cells at every call, the skin bound adds the strain since the last rebuild, and
        :meth:`set_cells` updates the cells; the shared centroid lists are not used.
    """

    def __init__(self, model, state, skin: float = 1.0, max_atoms=None, charges=None, features=None,
                 fixed_cell: bool = True, spins=None, fields=None):
        import torch

        from ..model import resolve_potential

        tm = resolve_potential(model, "BeadForces", needs=(("compute_torch", "engine"),))
        self.tm = tm
        self.device = _bead_device(tm)
        # ROCm PyTorch uses cuda:N but owns an independent graph and allocator.
        # Metal uses float64 host tensors and explicit edges through unified memory.
        self.kind = ("hip" if getattr(tm, "is_hip", False) else "cuda" if tm.is_cuda
                     else "metal" if getattr(tm, "is_metal", False) else "cpu")
        if state.device != self.device:
            raise ValueError(f"the state is on {state.device}, the model on {self.device}")
        if not (np.isfinite(skin) and skin >= 0):
            raise ValueError(f"skin must be non-negative and finite, got {skin!r}")
        self.skin = float(skin)
        self.r_list = float(tm.r_max) + self.skin
        self.fixed_cell = bool(fixed_cell)
        self.centroid_lists = os.environ.get("TM_PIMD_CENTROID", "") == "1" and self.fixed_cell
        self._centroid = None
        P, A, W = state.P, state.A, state.W
        self.P, self.A, self.W, self.S = P, A, W, P * W
        dev = self.device
        species = torch.as_tensor(tm.species_of(state.numbers), dtype=torch.int32, device=dev)
        self.species = species.repeat(P)
        self.system = (torch.arange(P, device=dev)[:, None] * W + state.walker[None, :]).reshape(-1)
        self.cells = state.cells.repeat(P, 1, 1).contiguous()
        self.pbc = torch.as_tensor(np.repeat(np.tile(state.pbc, P)[:, None], 3, axis=1), device=dev)
        self.walker_pbc = torch.as_tensor(state.pbc, device=dev)
        self.sys_rows = np.concatenate([[0], np.cumsum(np.tile(state.counts(), P))])
        # The sampling driver records dipoles for either family. Only PolarMACE
        # needs per-atom multipoles and the continuous-path term q_i r_i.
        self.polar = _has_dipole(tm)
        self.field_only = self.polar and not getattr(tm, "is_polar", False)
        # MACELES: every bead system's cell and periodic flags reach the latent Ewald op (charge, spin and
        # field are not inputs of the model)
        self.les = bool(getattr(tm, "is_les", False))
        self.system_inputs = {}
        if self.polar:
            from ..polar import check_inputs

            vals = check_inputs(W, charges, spins, fields)
            self.system_inputs = dict(total_charges=np.tile(vals["total_charge"], P),
                                      total_spins=np.tile(vals["total_spin"], P),
                                      external_fields=np.tile(vals["external_field"], (P, 1)))
            if self.field_only:
                self.field_dipoles = state.q.new_empty((P, W, 3))
            else:
                self.bead_charges = torch.empty_like(state.q[..., 0], memory_format=torch.contiguous_format)
                self.bead_dipoles = torch.empty_like(state.q)
        elif charges is not None:
            self.system_inputs["total_charges"] = np.tile(np.asarray(charges, dtype=np.float64), P)
        # system s = p W + w is bead p of walker w: tiling the walker rows over the beads gives each bead its walker's;
        # a per-atom feature has one row per atom of the walkers (state order), and row p A + a is bead p's
        from ..embedding import per_atom_names

        self.per_atom = per_atom_names(getattr(tm, "program", None))
        self.features = {}
        for k, v in (features or {}).items():
            v = np.asarray(v, dtype=np.float64)
            rows = A if k in self.per_atom else W
            if v.shape[:1] != (rows,):
                what = "atom of the walkers" if k in self.per_atom else "walker"
                raise ValueError(f"feature '{k}' needs one row per {what} ({rows}), got shape {v.shape}")
            self.features[k] = np.tile(v, (P,) + (1,) * (v.ndim - 1))
        self.budget = int(max_atoms) if max_atoms else P * A
        self.parts = [self._part(a, b) for a, b in self._partition(0, self.S)]
        self.retries = 0
        self.rebuilds = 0
        f64 = dict(dtype=torch.float64, device=dev)
        # persistent outputs: every call writes into the same buffers (captured CUDA graphs read them in place)
        self.energy = torch.zeros(self.S, **f64)
        self.forces = torch.zeros((P * A, 3), **f64)
        self.strain = None
        elements = sorted({int(v) for v in tm.species_of(np.unique(state.numbers))})
        tm.engine.set_present_elements(elements)

    # ------------------------------------------------------------------ microbatches
    def _partition(self, s0, s1):
        """Consecutive runs of whole systems, each under the atom budget (at least one system each)."""
        out, a = [], s0
        while a < s1:
            b = a + 1
            while b < s1 and self.sys_rows[b + 1] - self.sys_rows[a] <= self.budget:
                b += 1
            out.append((a, b))
            a = b
        return out

    def _part(self, s0, s1):
        r0, r1 = int(self.sys_rows[s0]), int(self.sys_rows[s1])
        sys = (self.system[r0:r1] - s0).contiguous()
        return {"s": (s0, s1), "r": (r0, r1), "species": self.species[r0:r1].contiguous(), "system": sys,
                "system32": sys.to(dtype=self.species.dtype), "cells": self.cells[s0:s1].contiguous(),
                "pbc": self.pbc[s0:s1].contiguous(), "graph": None}

    @property
    def n_parts(self) -> int:
        return len(self.parts)

    def set_cells(self, cells):
        """Take the walkers' cells ``[W, 3, 3]`` (a barostat's) into every bead system, in place: the
        microbatches hold views of this buffer."""
        if self.fixed_cell:
            raise RuntimeError("this adapter was built for fixed cells")
        self.cells.copy_(cells.repeat(self.P, 1, 1))

    # ------------------------------------------------------------------ model inputs
    def wrap(self, state):
        """Choose ``state.image``: the lattice translation that brings each atom's centroid into its cell."""
        import torch

        if not state.pbc.any():
            return
        per = self.walker_pbc[:, None, None]
        cells = torch.where(per, state.cells, torch.eye(3, dtype=state.cells.dtype, device=self.device))
        cinv = torch.linalg.inv(cells)[state.walker]  # isolated walkers (any cell, even zero) get no image
        frac = torch.einsum("ai,aij->aj", state.centroid(), cinv)
        image = torch.floor(frac).to(torch.int64)
        state.image = torch.where(self.walker_pbc[state.walker][:, None], image, torch.zeros_like(image))

    def inputs(self, state):
        """Model input positions ``[P A, 3]``: every bead of atom ``a`` shifted by ``-image[a] . cell``."""
        import torch

        x = state.q
        if state.pbc.any():
            shift = torch.einsum("ai,aij->aj", state.image.to(x.dtype), state.cells[state.walker])
            x = x - shift[None]
        return x.reshape(self.P * self.A, 3)

    def skin_bound(self, state):
        """Largest closing of a pair left out of any microbatch's list (0-d tensor; ``inf`` without lists).
        The lists are complete while it is below the skin. No device synchronisation."""
        import torch

        from ..neighbors import skin_bound

        if any(p["graph"] is None for p in self.parts):
            return torch.full((), float("inf"), dtype=torch.float64, device=self.device)
        x = self.inputs(state)
        bounds = [skin_bound(x[p["r"][0]:p["r"][1]], p["cells"], p["graph"]["ref"], self.r_list,
                             fixed_cell=self.fixed_cell) for p in self.parts]
        return torch.stack(bounds).amax()

    def rebuild(self, state, wrap: bool = True):
        """Re-wrap the model inputs (unless ``wrap`` is false: a restart keeps the saved images) and rebuild every
        microbatch's neighbour list."""
        if wrap:
            self.wrap(state)
        x = self.inputs(state)
        for p in self.parts:
            p["graph"] = None
        self._centroid = None
        self._centroid = self._centroid_list(state, x)
        i = 0
        while i < len(self.parts):
            try:
                self._build(self.parts[i], x)
            except RuntimeError as exc:
                if self.kind != "hip" or not self._split_oom(i, exc):
                    raise
                continue
            i += 1
        self.rebuilds += 1

    def _split_oom(self, i, exc):
        """Replace only the failed interval, preserving bead-major output offsets."""
        import torch

        s0, s1 = self.parts[i]["s"]
        if s1 - s0 == 1 or not _is_device_oom(self.kind, exc):
            return False
        if self.kind == "hip":
            from .._hip_sim import release_for_retry

            release_for_retry(self.tm)
        self.parts[i]["graph"] = None
        torch.cuda.empty_cache()
        mid = (s0 + s1) // 2
        self.parts[i:i + 1] = [self._part(s0, mid), self._part(mid, s1)]
        self.budget = max(1, min(self.budget, int(self.sys_rows[mid] - self.sys_rows[s0])))
        self.retries += 1
        return True

    def _centroid_list(self, state, x):
        """One candidate search per walker. Large spreads and counts-only-sized calls use per-bead searches.

        The triangle inequality adds twice the largest bead displacement to the search radius. Every pair within
        the ordinary Verlet radius is therefore included, so the existing per-bead displacement bound covers both
        centroid motion and growing bead spread without changing the rebuild rule.
        """
        import torch

        from .._driver_graph import _regen_cells
        from ..neighbors import batched_neighbor_list

        if (not self.centroid_lists or self.P < 2 or not self.A or self.P * self.A >= 1 << 20
                or _regen_cells(self.tm, 0)):  # (regen_edges = 1)
            return None
        q = x.view(self.P, self.A, 3)
        centre = q.mean(0)
        spread = float(torch.linalg.vector_norm(q - centre[None], dim=-1).amax())
        if not np.isfinite(spread) or 2 * spread > self.r_list / 2:
            return None
        # Round the bound outwards, including the norm/centroid arithmetic at the radius boundary.
        cutoff = np.nextafter(self.r_list + 2 * spread + 1e-12 * max(1.0, self.r_list), np.inf)
        try:
            with omp_threads(self.tm):  # a CPU model's num_threads
                return batched_neighbor_list(centre, state.cells, self.pbc[:self.W], cutoff, state.walker, self.W,
                                             compact=True, trusted_system=True)
        except RuntimeError as exc:
            # Two centroids may coincide even though no actual bead pair does. Let the ordinary search decide.
            if "coincident atoms" not in str(exc):
                raise
            return None

    def _shared_graph(self, p, x):
        """Replicate centroid candidates into a microbatch; the model masks pairs beyond its cutoff."""
        import torch

        from .._graph_version import next_graph_version

        (s0, s1), (r0, r1) = p["s"], p["r"]
        sender, receiver, system, images = self._centroid
        first, last = s0 // self.W, (s1 - 1) // self.W
        beads = torch.arange(first, last + 1, dtype=torch.int32, device=self.device)[:, None]
        snd = (sender[None] + beads * self.A - r0).reshape(-1)
        rcv = (receiver[None] + beads * self.A - r0).reshape(-1)
        esys = (system[None] + beads * self.W - s0).reshape(-1)
        images = images.to(torch.int32).repeat(last - first + 1, 1)
        if s0 % self.W or s1 % self.W:
            keep = (esys >= 0) & (esys < s1 - s0)
            snd, rcv, esys, images = snd[keep], rcv[keep], esys[keep], images[keep]
        pos = x[r0:r1]
        return {"version": next_graph_version(), "sender": snd, "receiver": rcv,
                "esys": esys, "shifts_idx": images, "fixed_cell": True,
                # Cells are fixed; direct Cartesian displacements also cover periodic bead paths because
                # all beads of an atom keep the same image translation until the next rebuild.
                "ref": {"mode": "free", "pos": pos.clone()}}

    def _build(self, p, x):
        (s0, s1), (r0, r1) = p["s"], p["r"]
        if self._centroid is not None:
            p["graph"] = self._shared_graph(p, x)
            return
        p["graph"] = build_graph(self.tm, x[r0:r1].contiguous(), p["cells"], p["pbc"], p["system"], s1 - s0,
                                 self.r_list, fixed_cell=self.fixed_cell, own=len(self.parts) == 1)

    # ------------------------------------------------------------------ evaluation
    def _call(self, p, x, virial):
        (s0, s1), (r0, r1) = p["s"], p["r"]
        n = s1 - s0
        edges, kw = graph_inputs(self.tm, p["graph"], p["species"], p["system32"], p["cells"], n,
                                 own=len(self.parts) == 1)
        if self.polar or self.les or getattr(self.tm, "dispersion", None) is not None:
            kw.update(cells=p["cells"], pbc=p["pbc"])
            kw.update({k: v[s0:s1] for k, v in self.system_inputs.items()})
        if self.features:
            kw["features"] = {k: v[r0:r1] if k in self.per_atom else v[s0:s1] for k, v in self.features.items()}
        res = self.tm.compute_torch(x[r0:r1].contiguous(), p["species"], p["system32"], *edges, n,
                                    p["graph"]["version"], forces=True, virial=virial, **kw)
        _check_shape(res, "energy", (n,))
        _check_shape(res, "forces", (r1 - r0, 3))
        if virial:
            _check_shape(res, "dE_dstrain", (n, 3, 3))
        if self.field_only:
            _check_shape(res, "dipole", (n, 3))
        elif self.polar:
            _check_shape(res, "charges", (r1 - r0,))
            _check_shape(res, "dipoles", (r1 - r0, 3))
        return res

    def __call__(self, state, virial: bool = False, rebuild: bool = False):
        """Evaluate the model on every bead; ``rebuild`` forces new neighbour lists (they are also built when
        missing). Returns ``(energy [P, W], forces [P, A, 3], dE_dstrain [P, W, 3, 3] or None)``: views of the
        adapter's own buffers, overwritten by the next call."""
        import torch

        if rebuild or any(p["graph"] is None for p in self.parts):
            self.rebuild(state)
        x = self.inputs(state)
        energy, forces = self.energy, self.forces
        if virial and self.strain is None:
            self.strain = torch.zeros((self.S, 3, 3), dtype=torch.float64, device=self.device)
        W = self.strain if virial else None
        i = 0
        while i < len(self.parts):
            p = self.parts[i]
            try:
                if p["graph"] is None:  # a split interval now needs its own explicit edges
                    self._build(p, x)
                res = self._call(p, x, virial)
            except Exception as exc:  # noqa: BLE001 - only allocation failures are retried
                if not self._split_oom(i, exc):
                    raise
                continue
            (s0, s1), (r0, r1) = p["s"], p["r"]
            if self.field_only:
                self.field_dipoles.view(-1, 3)[s0:s1] = res["dipole"]
            elif self.polar:
                self.bead_charges.view(-1)[r0:r1] = res["charges"]
                self.bead_dipoles.view(-1, 3)[r0:r1] = res["dipoles"]
            energy[s0:s1] = res["energy"]
            forces[r0:r1] = res["forces"]
            if virial:
                W[s0:s1] = res["dE_dstrain"]
            i += 1
        return (energy.view(self.P, self.W), forces.view(self.P, self.A, 3),
                None if W is None else W.view(self.P, self.W, 3, 3))


    def centroid_dipole(self, state, beads=slice(None)):
        """Mean of the selected bead total dipoles in e Angstrom on the continuous path's polarization branch."""
        if self.field_only:
            return self.field_dipoles[beads].mean(0)
        moments = (self.bead_dipoles[beads] + self.bead_charges[beads, :, None] * state.q[beads]).mean(0)
        # Separate reductions give the same ordering for a walker alone or beside other walkers.
        import torch

        return torch.stack([moments[a:b].sum(0) for a, b in zip(state.offsets[:-1], state.offsets[1:])])


class Contraction:
    """Ring-polymer contraction of a slowly varying correction (Markland and Manolopoulos, J. Chem. Phys. 129,
    024105 (2008)).

    ``pimd(structures, model, ..., contraction=Contraction(full, beads=P2))`` splits the potential as
    ``V_full = V_model + (V_full - V_model)``: ``model`` (for example MACE alone) is evaluated on all ``P`` beads and
    the difference (for example the D3/D4 dispersion of ``full``, the same MACE with ``dispersion=``) on ``P2``
    contracted beads, the path's ``P2`` lowest normal modes (:func:`~turbomace.pimd.normal_modes.contraction`). The
    contracted potential ``sum_s V_model(q_s) + (P/P2) sum_s' dV(q'_s')`` has exact forces, so ``H_P`` stays
    conserved; ``P2 = P`` is the uncontracted ``full`` (to rounding), ``P2 = 1`` evaluates the difference at the
    centroid. Fixed-cell runs; with ``pimd(..., log_stress=True)`` the strain derivative of the difference on the
    ``P2`` beads is added like its energy (the contraction is linear in the positions, so it commutes with a strain).

    ``interval=M`` applies the difference at every ``M``-th step only, with ``M`` times its force (multiple time
    stepping; Tuckerman, Berne and Martyna, J. Chem. Phys. 97, 1990 (1992)). The steps between call ``model`` alone.
    Energies, pressures and logged forces hold the difference once, at the steps that evaluate it, so ``steps`` and the
    intervals of the log, of the trajectory and of replica exchange must be multiples of ``M``. ``M`` timesteps must
    stay well below half a period of the fastest motion that the difference acts on: 4.5 fs for an O-H stretch.

    Parameters
    ----------
    full : TurboMACE, Dispersion, str or os.PathLike
        The model whose difference from ``model`` is contracted, on the same device. A path inherits the base
        precision, radial mode, spline tolerance and table budget. Pass a loaded model to choose other settings.
        A :class:`~turbomace.Dispersion` is the difference itself, on the CPU or CUDA: ``model`` loaded a second time
        with this correction gives the same results, but takes more memory.
    beads : int
        ``P2``, between 1 and the run's ``P``.
    interval : int
        ``M``: steps between two evaluations of the difference (default 1, every step).
    """

    def __init__(self, full, beads: int, interval: int = 1):
        for name, value in (("beads", beads), ("interval", interval)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        self.full = full
        self.beads = int(beads)
        self.interval = int(interval)

    def to_dict(self):
        """Stage-manifest arguments. The sampling checkpoint also verifies the full program and its inputs."""
        return {"type": "Contraction", "beads": self.beads, **self._every()}

    def _every(self):
        """The interval as a record, empty for every step as in checkpoints from before there was one."""
        return {} if self.interval == 1 else {"interval": self.interval}

    def describe(self, base, full, structures) -> dict:
        """Record both sides of the correction for checkpoint validation."""
        from .._batching import _dispersion_charges
        from ..embedding import driver_features, select_features
        from .config import array_digest, dispersion_identity, model_identity

        record = {"beads": self.beads, **self._every(), "full": model_identity(full)}
        for role, model in (("base", base), ("full", full)):
            inputs = select_features(driver_features(model, structures), slice(None)) or {}
            if inputs:
                record[role + "_features"] = {k: array_digest(v) for k, v in inputs.items()}
            if _has_dipole(model):
                from ..polar import inputs_from_atoms

                record[role + "_polar"] = {k: array_digest(v) for k, v in inputs_from_atoms(structures).items()}
            disp = dispersion_identity(model)
            if disp is not None:
                charges = _dispersion_charges(model, structures)
                record[role + "_dispersion"] = dict(disp, charges=None if charges is None else array_digest(charges))
        return record


def _twin(tm):
    """A second instance of ``tm`` (its own engine and graph), or ``tm`` itself for a stand-in without a program."""
    program = getattr(tm, "program", None)
    if program is None:
        return tm
    from ..model import load

    return load(program, device=tm.device, precision=tm.precision, radial=tm.radial, spline_tol=tm.spline_tol,
                spline_mem_budget=getattr(tm, "_spline_budget_option", None), dispersion=tm.dispersion)


def _adds_correction(model, full):
    """Whether ``full`` is ``model`` with the D2, D3 or D4 correction that :class:`_CorrectionForces` evaluates alone."""
    from ..composition import corrected, same_program

    settings = ("device", "precision", "radial", "spline_tol", "_spline_budget_option")
    return (corrected(full) and hasattr(model, "program") and getattr(model, "dispersion", None) is None
            and all(getattr(model, k, None) == getattr(full, k, None) for k in settings) and same_program(model.program, full.program))


class _CorrectionForces(BeadForces):
    """The dispersion correction of ``model`` alone. It finds its own pairs at every call, so no list goes stale."""

    def __init__(self, model, state, **options):
        super().__init__(model, state, **options)
        self.polar = self.field_only = self.centroid_lists = False

    def skin_bound(self, state):
        import torch

        return torch.zeros((), dtype=torch.float64, device=self.device)

    def _build(self, p, x):
        from .._graph_version import next_graph_version

        p["graph"] = dict(version=next_graph_version(), cells=p["cells"].cpu().numpy(), pbc=p["pbc"].cpu().numpy())

    def _call(self, p, x, virial):
        import torch

        (s0, s1), (r0, r1), graph = p["s"], p["r"], p["graph"]
        shapes = dict(energy=(s1 - s0,), forces=(r1 - r0, 3), **(dict(dE_dstrain=(s1 - s0, 3, 3)) if virial else {}))
        out = {k: torch.zeros(v, dtype=torch.float64, device=self.device) for k, v in shapes.items()}
        charges = self.system_inputs.get("total_charges")
        self.tm._add_correction(x[r0:r1].contiguous(), p["species"], p["system32"], s1 - s0, graph["version"], graph["cells"],
                                graph["pbc"], None if charges is None else charges[s0:s1], *out.values())
        return out


class ContractedForces:
    """Force adapter of a contracted run (:class:`Contraction`): the interface of :class:`BeadForces`.

    ``model`` on the ``P`` beads (its own adapter); ``full`` and a twin of ``model`` on the ``P2`` contracted beads
    (a second state of ``P2`` beads that follows the run's positions), their energy and force differences mapped
    back with :func:`~turbomace.pimd.normal_modes.expand_forces`. Each bead's energy gets the mean contracted
    difference, so the bead sum is the contracted potential. Neighbour lists of all three are rebuilt together.
    On the full ring there is no transform. Both levels read the same positions and return the full model's
    own bead observables at a correction step.

    Where ``full`` is ``model`` with a dispersion correction, the contracted beads evaluate the correction alone,
    without the twin and the network of ``full``.

    With ``interval`` above 1 a call that names its ``step`` evaluates the difference at multiples of it only, and
    ``kicks`` holds the forces of the integrator: those of ``model`` plus ``interval`` times the difference, or plus
    nothing. The returned energies and forces have the difference once, or not at all between those steps."""

    def __init__(self, model, full, state, beads: int, skin: float = 1.0, max_atoms=None,
                 base_inputs=None, full_inputs=None, interval: int = 1):
        import dataclasses

        import torch

        if not 1 <= int(beads) <= state.P:
            raise ValueError(f"contraction beads must be between 1 and the run's beads ({state.P}), got {beads}")
        options = dict(skin=skin, max_atoms=max_atoms)
        self.main = BeadForces(model, state, **options, **(base_inputs or {}))
        self.P, self.P2 = state.P, int(beads)
        self.blocks = list(zip(state.offsets[:-1], state.offsets[1:]))
        self.T, self.st2 = None, state
        if self.P2 != self.P:
            self.T = torch.as_tensor(contraction(self.P, self.P2), dtype=torch.float64, device=state.device)
            q2 = contract(self.T, state.q, self.blocks)
            self.st2 = dataclasses.replace(state, q=q2, p=torch.zeros_like(q2), extra={},
                                           image=None if state.image is None else state.image.clone())
        alone = _adds_correction(self.main.tm, full)
        self.full = (_CorrectionForces if alone else BeadForces)(full, self.st2, **options, **(full_inputs or {}))
        # On all beads the difference is to the values of ``main`` itself.
        self.fast = (None if alone else self.main if self.P2 == self.P else
                     BeadForces(_twin(self.main.tm), self.st2, **options, **(base_inputs or {})))
        self.levels = (self.main, self.full) + (() if self.fast in (None, self.main) else (self.fast,))
        self.polar = self.main.polar or self.full.polar
        self.energy, self.forces = self.main.energy, self.main.forces  # the driver's views (rewritten each call)
        self.interval = int(interval)
        self.kicks = self.forces if self.interval == 1 else torch.zeros_like(self.forces)

    @property
    def rebuilds(self):
        return self.main.rebuilds

    @property
    def retries(self):
        return sum(level.retries for level in self.levels)

    @property
    def n_parts(self):
        return sum(level.n_parts for level in self.levels)

    def centroid_dipole(self, state):
        """Dipole consistent with the split potential: base on P beads, plus full minus base on P2."""
        if self.fast is None:  # dispersion has none
            return self.main.centroid_dipole(state)
        dipole = self.main.centroid_dipole(state) - self.fast.centroid_dipole(self.st2) if self.main.polar else 0
        return dipole + self.full.centroid_dipole(self.st2) if self.full.polar else dipole

    def _follow(self, state):
        if self.T is None:
            self.st2 = state
        else:
            self.st2.q.copy_(contract(self.T, state.q, self.blocks))

    def skin_bound(self, state):
        import torch

        self._follow(state)
        return torch.stack([self.main.skin_bound(state)] + [level.skin_bound(self.st2)
                                                            for level in self.levels[1:]]).amax()

    def rebuild(self, state, wrap: bool = True):
        self.main.rebuild(state, wrap=wrap)
        self._follow(state)
        # Contraction preserves each centroid, including its saved periodic image on restart.
        self.st2.image = state.image
        for level in self.levels[1:]:
            level.rebuild(self.st2, wrap=False)

    def __call__(self, state, virial: bool = False, rebuild: bool = False, step=None):
        """Energies, forces and strain derivative of ``state``. ``step`` is the step they are for: between two
        multiples of ``interval`` they leave the difference out. Without it they are the full values, and ``kicks``
        does not change."""
        if rebuild or any(p["graph"] is None for level in self.levels for p in level.parts):
            self.rebuild(state)
        energy, forces, strain = self.main(state, virial=virial)
        kicks = self.kicks.view_as(forces) if self.interval > 1 and step is not None else None
        if kicks is not None:
            kicks.copy_(forces)
            if step % self.interval:
                return energy, forces, strain
        self._follow(state)
        e_full, f_full, w_full = self.full(self.st2, virial=virial)
        if self.fast is None:  # the correction alone
            change = f_full if self.T is None else expand_forces(self.T, f_full, self.blocks)
            if kicks is not None:
                kicks.add_(change * self.interval)
            forces.add_(change)
            energy.add_(e_full if self.T is None else e_full.mean(0, keepdim=True))
            if virial:
                strain.add_(w_full if self.T is None else w_full.mean(0, keepdim=True))
            return energy, forces, strain
        if self.T is None:
            # Only the integrator needs the scaled difference. Avoid cancellation in the observables.
            if kicks is not None:
                kicks.add_((f_full - forces) * self.interval)
            energy.copy_(e_full)
            forces.copy_(f_full)
            if virial:
                strain.copy_(w_full)
            return energy, forces, strain
        e_fast, f_fast, w_fast = self.fast(self.st2, virial=virial)
        change = expand_forces(self.T, f_full - f_fast, self.blocks)
        if kicks is not None:
            kicks.add_(change * self.interval)
        forces.add_(change)
        energy.add_((e_full - e_fast).sum(0, keepdim=True) / self.P2)  # [P, W] += the mean difference per walker
        if virial:  # the contraction is linear in the bead positions, so it commutes with a strain
            strain.add_((w_full - w_fast).sum(0, keepdim=True) / self.P2)
        return energy, forces, strain


def resolve_contraction(model, setting, beads):
    """``(full, P2, interval)`` of a contraction on the same device, with the base model's path-loading defaults."""
    from ..dispersion import Dispersion
    from ..model import load

    if setting is None:
        return None
    if not isinstance(setting, Contraction):
        raise TypeError(f"contraction must be a turbomace.pimd.forces.Contraction, got {setting!r}")
    if setting.beads > beads:
        raise ValueError(f"contraction beads ({setting.beads}) must not exceed beads ({beads})")
    full = setting.full
    if isinstance(full, Dispersion):
        if (not hasattr(model, "_with_dispersion") or getattr(model, "dispersion", None) is not None
                or not (model.device == "cpu" or model.is_cuda)):
            raise ValueError("a contraction of a Dispersion needs a loaded model without one, on the CPU or CUDA")
        return model._with_dispersion(full), setting.beads, setting.interval
    if not hasattr(full, "compute_torch"):
        full = load(full, device=model.device, precision=getattr(model, "precision", "fp64"),
                    radial=getattr(model, "radial", "spline"), spline_tol=getattr(model, "spline_tol", 1e-7),
                    spline_mem_budget=getattr(model, "_spline_budget_option", None))
    if str(full.device) != str(model.device):
        raise ValueError("the contraction's full model must be on the run's device")
    return full, setting.beads, setting.interval


def path_forces(model, state, structures, correction=None, *, skin=1.0, max_atoms=None, fixed_cell=True):
    """The same Trotter/Eco force and energy adapter for integration and scaled-path estimators."""
    if correction is not None:
        full, count, interval = correction
        shared = getattr(full, "engine", None) is getattr(model, "engine", state)  # a correction on the engine of ``model``
        if (count < state.P or interval > 1 or shared) and full is not model:
            return ContractedForces(model, full, state, count, skin=skin, max_atoms=max_atoms, interval=interval,
                                    base_inputs=bead_inputs(model, structures),
                                    full_inputs=bead_inputs(full, structures))
        model = full
    return BeadForces(model, state, skin=skin, max_atoms=max_atoms, fixed_cell=fixed_cell,
                      **bead_inputs(model, structures))
