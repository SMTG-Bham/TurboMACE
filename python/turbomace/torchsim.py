"""torch-sim ModelInterface backed by the TurboMACE engine.

Neighbour lists are built at ``r_max + skin`` (on the GPU by
:func:`turbomace.neighbors.cuda_neighbor_list`, on the host by TurboMACE's C++ list, as in the ASE calculator)
and reused while atoms remain within the Verlet skin, also under a changing cell (the
strain-aware bound of :func:`turbomace.neighbors.skin_bound`). A change of the PBC flags
rebuilds the list. Edges beyond ``r_max`` contribute exactly zero, so reuse is exact.

The loaded model sets the engine precision. The adapter casts outputs to its requested ``dtype``.
On the Apple GPU (``device="mps"``, a Metal model) the state tensors are float32 and are
read in place by the engine; the neighbour list, the skin test and a configured D3/D4 dispersion correction run on
the host in float64. Energies are in eV, forces in eV/Angstrom and stresses in eV/Angstrom^3.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ._graph_version import next_graph_version
from ._hip_backend import canonical_device
from .embedding import system_value
from .model import TurboMACE, resolve_potential
from .neighbors import (check_skin, cuda_neighbor_list, packed_skin, resolve_skin, skin_bound, skin_reference,
                        torchsim_neighbor_list)
from .polar import KEYS as POLAR_KEYS
from .polar import OPEN_CELLS, open_cell, open_cell_applies

try:
    from torch_sim.models.interface import ModelInterface
    from torch_sim.neighbors import torchsim_nl
    from torch_sim.transforms import compute_cell_shifts
except ImportError as exc:  # pragma: no cover
    raise ImportError("turbomace.torchsim needs torch-sim-atomistic") from exc


def _with_open_cell(tm: TurboMACE, value: Optional[str]) -> TurboMACE:
    """``tm``, or a model built from its program with ``polar_open_cell=value`` and ``tm``'s settings when that
    changes anything (a polar program with ``pbc_handling`` ``"pbc"`` or ``"slab"`` and another choice). The
    given model is not changed. ``elements`` only prepares the engine in advance, so it is not needed here."""
    if value is None or not open_cell_applies(tm.program) or open_cell(tm.program) == value:
        return tm
    return TurboMACE(tm.program, device=tm.device, radial=tm.radial, spline_tol=tm.spline_tol,
                     precision=tm.precision, dispersion=tm.dispersion, spline_mem_budget=tm._spline_budget_option,
                     num_threads=tm.num_threads or None, polar_open_cell=value)


class TorchSimModel(ModelInterface):
    """Wrap a TurboMACE model as a torch-sim ``ModelInterface``.

    The neighbour list is built for the cutoff ``r_max + skin`` and cached. On each call the
    cached list is reused unless one of the following holds, in which case it is rebuilt:

    * there is no cache yet, or ``skin <= 0`` (always rebuild);
    * the number of atoms or systems, or the shape of ``pbc``, changed;
    * the atomic numbers or the system indices changed;
    * the ``pbc`` flags changed;
    * the strain-aware displacement bound ``2u + eps (r_max + skin)`` reaches ``skin``, where
      ``u`` is the largest displacement relative to the affinely deformed reference positions
      and ``eps`` the cell strain since the last rebuild (:func:`turbomace.neighbors.skin_bound`).

    Parameters
    ----------
    model : TurboMACE or str or path-like
        A loaded :class:`~turbomace.model.TurboMACE`, or the path of a ``.tmace`` file that is
        loaded with ``device`` and the load options below.
    device : torch.device, optional
        Device of the torch-sim state. For a model given as a path it is also the device the
        model is loaded on (``"mps"``: the Metal device, in float32 unless ``precision`` says
        otherwise); a loaded model must be on it (``"cuda"`` matches any CUDA device). Defaults to
        the model's device. With ``TM_HIP_TORCHSIM=1``, use ``"hip:N"`` for the model
        and ROCm PyTorch's ``"cuda:N"`` for state tensors. Both names resolve to the
        same card in a ROCm PyTorch process.
    dtype : torch.dtype, optional
        Floating dtype of the returned energy, forces and stress (default ``torch.float64``).
        Use ``torch.float32`` on Metal. On CPU and CUDA, the loaded model sets the calculation precision.
    compute_forces : bool, optional
        Return forces (default ``True``). Can be changed later through the property of the same
        name.
    compute_stress : bool, optional
        Return the stress (default ``True``). Can be changed later through the property of the
        same name.
    skin : float or "auto", optional
        Verlet skin in Angstrom added to ``r_max`` when building the neighbour list. ``0`` disables
        reuse. The default ``"auto"`` takes the skin from the atoms of each call, as the ASE
        calculator and the drivers do (:func:`~turbomace.neighbors.resolve_skin`: 1.0 on a CUDA model
        under 1024 atoms, else 0.5); a call whose skin differs from the last one rebuilds the list. Periodic
        batches use up to 2.0 where the engine reads only the edges inside the cutoff
        (:func:`~turbomace.neighbors.packed_skin`).
    radial, spline_tol, precision, dispersion, elements, spline_mem_budget, num_threads, head : optional
        The other options of :func:`turbomace.load` (``head``: one head of a multi-head file), by the rule of
        :func:`~turbomace.model.as_model`: they configure a model loaded from a path, and for
        a loaded model a value that differs from its configuration raises ``ValueError``.
    neighbor_list_fn : callable, optional
        Neighbour list function with the signature of ``torch_sim.neighbors.torchsim_nl``:
        ``fn(positions, cell, pbc, cutoff, system_idx) -> (mapping, system_mapping,
        shifts_idx)``. Defaults to the list of ``neighbor_backend``'s default. torch-sim's
        ``torchsim_nl`` can be passed here, but in torch-sim 0.5 its pure-torch fallback (used without
        vesin's torch module or a working nvalchemiops) leaves out every periodic image of a system that is
        periodic in some directions only, such as a slab.
    neighbor_backend : str, optional
        Select the neighbour list by the ASE calculator's names instead: ``"native"`` (C++ on the
        host), ``"vesin"`` or ``"cuda"`` (the GPU cell list; CUDA models only); see
        :func:`~turbomace.neighbors.torchsim_neighbor_list`. The default, as in the ASE calculator, is
        ``"cuda"`` on a CUDA model, ``"hip"`` on HIP and ``"native"`` otherwise.
        HIP requires its built-in search. Use only one of ``neighbor_backend`` and ``neighbor_list_fn``.
    per_atom_energies : bool, optional
        Also return per-atom energies as ``"energies"`` (default ``False``). torch-sim's name, as in its pair
        potential models.
    per_atom_stresses : bool, optional
        Also return per-atom stresses as ``"stresses"`` (default ``False``; torch-sim's name). CPU, CUDA and
        Metal support this for models without polar terms, latent Ewald terms or a dispersion correction.
    polar_open_cell : str, optional
        Polar models exported with ``pbc_handling`` ``"pbc"`` or ``"slab"``: the cell of the k-space sum of an open
        structure (no periodic flag), as for :func:`~turbomace.model.load`. ``"given"`` (default) uses the state's
        cell, as mace-torch's torch-sim model does (and runs on CUDA); ``"box"`` is mace-torch's box around the
        atoms, as mace-torch's ASE calculator and TurboMACE's ``compute`` and ASE calculator use by default (also
        on CUDA, where it reads the atoms' extent back and runs without a CUDA graph); ``None`` keeps the model's own choice. A model given as a path is loaded with it. A loaded
        model whose choice differs is not changed: the adapter wraps a new model built from its program with the
        same settings (a second engine, with its own memory on the device). Other models ignore it.

    Attributes
    ----------
    tm : TurboMACE
        The wrapped model (the one given, or a model built from its program when ``polar_open_cell`` differs).
    skin : float
        Verlet skin in Angstrom (with ``"auto"``: that of the last call, the device's small-call
        value before the first).
    r_max : float
        Model cutoff in Angstrom.
    nl_fn : callable
        The neighbour list function in use.
    per_atom_energies, per_atom_stresses : bool
        The options of the same names.

    Raises
    ------
    ValueError
        If the device type differs from the model's device type, if ``skin`` is not ``"auto"`` or a
        finite non-negative number, if a load option conflicts with an already loaded model, if
        ``neighbor_backend`` is unknown (or ``"cuda"`` on another device), if both
        ``neighbor_backend`` and ``neighbor_list_fn`` are given, or if ``per_atom_stresses`` is asked of a polar
        model, a MACELES model or one with a dispersion correction, or if ``polar_open_cell`` is not ``"given"``, ``"box"`` or
        ``None``. On a call, with torch-sim's ``torchsim_nl`` passed as
        ``neighbor_list_fn``, for a structure periodic in some directions only whose cell is singular (ASE's slab cell
        ``[a, b, 0]``): that list gave wrong pairs for it.
    NotImplementedError
        For HIP without opt-in or a compatible extension, or for unsupported HIP options.
        HIP requires a single-head short-range model without dispersion or per-atom stresses.
    TypeError
        If ``model`` is not a TurboMACE model or a path (``SumModel``, ``Electrostatics`` and ``MultiGPU`` run in
        ``MD`` and ``Relaxation``, not in this adapter).
    ImportError
        When the module is imported, if ``torch-sim-atomistic`` is not installed.
    """

    def __init__(self, model, device: Optional[torch.device] = None,
                 dtype: torch.dtype = torch.float64, compute_forces: bool = True,
                 compute_stress: bool = True, skin="auto", radial: Optional[str] = None,
                 spline_tol: Optional[float] = None, neighbor_list_fn=None, dispersion=None,
                 neighbor_backend: Optional[str] = None, precision: Optional[str] = None, elements=None,
                 spline_mem_budget: Optional[int] = None, num_threads: Optional[int] = None,
                 per_atom_energies: bool = False, per_atom_stresses: bool = False,
                 polar_open_cell: Optional[str] = "given", head=None):
        super().__init__()
        if polar_open_cell is not None and polar_open_cell not in OPEN_CELLS:
            raise ValueError(f"polar_open_cell must be one of {OPEN_CELLS} or None, got {polar_open_cell!r}")
        requested = None if device is None else canonical_device(str(device))
        hip = getattr(model, "is_hip", False) or (requested or "").partition(":")[0] == "hip"
        if hip:
            from ._hip_sim import require_opt_in

            require_opt_in("TM_HIP_TORCHSIM", "TorchSimModel")
        elif requested is not None:
            requested = str(torch.device(device))
        # one rule for paths and loaded models; "mps" loads a path for Metal, in float32 by default. A path
        # is loaded with polar_open_cell; a loaded model with another choice is wrapped as a copy
        self.tm = _with_open_cell(resolve_potential(
            model, "TorchSimModel", radial=radial, spline_tol=spline_tol,
            device=requested, dispersion=dispersion, precision=precision,
            elements=elements, spline_mem_budget=spline_mem_budget, num_threads=num_threads, head=head,
            polar_open_cell=None if isinstance(model, TurboMACE) else polar_open_cell), polar_open_cell)
        self._hip = getattr(self.tm, "is_hip", False)
        if self._hip:
            from ._hip_sim import require_opt_in, simulation_device

            if not hip:
                require_opt_in("TM_HIP_TORCHSIM", "TorchSimModel")
            if neighbor_list_fn is not None or neighbor_backend not in (None, "hip"):
                raise ValueError("HIP TorchSimModel requires its built-in HIP neighbour search")
            tm_device = self._device = simulation_device(self.tm, torch, "TorchSimModel")
        else:
            # Torch's name for the Metal device is mps. Gaudi takes host tensors.
            tm_device = (torch.device("mps") if self.tm.is_metal else torch.device("cpu") if self.tm.device == "hpu"
                         else torch.device(self.tm.device))
            self._device = torch.device(device or tm_device)
        if self._device.type != tm_device.type:
            raise ValueError(f"model loaded on {self.tm.device}, torch-sim device {self._device}")
        if self._device.type == "mps" and dtype != torch.float32:
            raise ValueError("on the mps device dtype must be torch.float32 (Apple GPUs have no float64)")
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_stress = compute_stress
        self.per_atom_energies = bool(per_atom_energies)
        self.per_atom_stresses = bool(per_atom_stresses)
        if self.per_atom_stresses:
            self.tm._check_atom_virial()  # HIP, polar models and dispersion raise here, not at the first step
        self._polar = bool(getattr(self.tm, "is_polar", False))
        self._les = bool(getattr(self.tm, "is_les", False))  # MACELES: the cells and pbc reach the engine
        self._memory_scales_with = "n_atoms_x_density"
        check_skin(skin)
        self._auto_skin = isinstance(skin, str)  # "auto": resolved from the atoms of each call
        self.skin = self._usual_skin = resolve_skin(skin, 0, self._device.type == "cuda")
        self.r_max = self.tm.r_max
        if self._hip:
            neighbor_backend = "hip"
        elif neighbor_backend == "hip":
            raise ValueError("neighbor_backend='hip' requires a HIP model")
        if neighbor_backend is not None:
            if neighbor_list_fn is not None:
                raise ValueError("give neighbor_backend or neighbor_list_fn, not both")
            if neighbor_backend == "cuda" and self._device.type != "cuda":
                raise ValueError(f"neighbor_backend='cuda' needs a CUDA model, not {self._device.type}")
            neighbor_list_fn = torchsim_neighbor_list(neighbor_backend)
        if neighbor_list_fn is None:  # the ASE calculator's default backend
            neighbor_list_fn = torchsim_neighbor_list("cuda" if self._device.type == "cuda" else "native")
        self.nl_fn = neighbor_list_fn
        # A CUDA engine keeps the list and its integer images, as in the MD driver, so no call passes edge arrays.
        self._engine_list = self._device.type == "cuda" and not self._hip
        self._cache = None

    # ------------------------------------------------------------ properties
    @property
    def compute_stress(self) -> bool:
        """bool: Whether :meth:`forward` returns the stress."""
        return self._compute_stress

    @compute_stress.setter
    def compute_stress(self, value: bool) -> None:
        self._compute_stress = bool(value)

    @property
    def compute_forces(self) -> bool:
        """bool: Whether :meth:`forward` returns the forces."""
        return self._compute_forces

    @compute_forces.setter
    def compute_forces(self, value: bool) -> None:
        self._compute_forces = bool(value)

    # ------------------------------------------------------------ neighbours
    def _needs_rebuild(self, pos, cell, pbc, numbers, system) -> bool:
        c = self._cache
        if (c is None or self.skin <= 0 or c["n"] != pos.shape[0]
                or c["S"] != cell.shape[0] or pbc.shape != c["pbc"].shape):
            return True
        if self._engine_list and (self.tm._prepared is None or self.tm._prepared[0] != c["version"]):
            return True  # another user of the model gave the engine its own list
        if (numbers.device != c["numbers"].device or system.device != c["system"].device
                or pbc.device != c["pbc"].device):
            return True
        # The periodic flags are three booleans: compare them by value, on the host if they live there.
        if pbc.device.type == "cpu":
            if bool((pbc != c["pbc"]).any()):
                return True
            pbc_changed = None
        else:
            pbc_changed = (pbc != c["pbc"]).any()
        # The cell and the positions are always compared by value (never by storage identity or
        # version counter, which miss writes through .data or a numpy view). The strain-aware rule
        # 2u + eps (r_max + skin) < skin is shared with the relaxer (neighbors.skin_bound).
        bound = skin_bound(pos, cell, c["ref"], self.r_max + self.skin)
        # Species and membership can also change through unversioned views.
        # Combine their value checks with the skin predicate before the device sync.
        rebuild = ~(bound < self.skin) | (numbers != c["numbers"]).any() | (system != c["system"]).any()
        if pbc_changed is not None:
            rebuild = rebuild | pbc_changed
        return bool(rebuild)  # One device predicate synchronization on the reuse path.

    def _stress_rows(self, c, vol):
        """Per system (or one value for the batch): whether it has a stress (``_stress.stress_volume``)."""
        rows = vol > 1e-10
        # periodic_rows lives on the device of the cell it was built from, which on Metal (mps state) need not be the
        # volume's
        return rows & c["periodic_rows"].to(rows.device) if self._polar else rows

    @staticmethod
    def _refuse_open_singular(cell, pbc):
        """Raise ``ValueError`` for a partially periodic structure whose cell is singular (a slab's zero c vector):
        torch-sim's ``torchsim_nl`` gave wrong energies for such cells in our tests (and the right ones with a proper
        vector), while TurboMACE's own searches accept them. Called on rebuilds with a periodic singular cell only
        (skin reference mode ``cell_must_match``)."""
        c = cell.detach().cpu().to(torch.float64).reshape(-1, 3, 3)  # two steps on mps: see neighbors.py
        p = torch.as_tensor(pbc).detach().to("cpu").reshape(-1, 3).bool().expand(c.shape[0], 3)
        singular = ~(torch.linalg.det(c).abs() > 1e-12)
        open_ = p.any(1) & ~p.all(1) & singular & torch.isfinite(c).all((1, 2))
        if bool(open_.any()):
            raise ValueError(
                f"system(s) {open_.nonzero().flatten().tolist()} are periodic in some directions only and their cell "
                "is singular (a zero or dependent vector along a non-periodic direction, as in ASE's slab cells "
                "[a, b, 0]): torch-sim's torchsim_nl does not handle such cells. Give each non-periodic "
                "direction a non-zero cell vector independent of the periodic ones, or pass a neighbor_list_fn "
                "that handles such cells")

    def _packed_skin(self, cell, pbc, system, numbers):
        """The wide automatic skin of this batch (:func:`~turbomace.neighbors.packed_skin`), or zero."""
        n, S = system.shape[0], cell.shape[0]
        if not self._engine_list or not 8 <= n <= 65536:
            return 0.0
        host = torch.cat([cell.reshape(-1), pbc.to(cell).reshape(-1),
                          torch.bincount(system, minlength=S).to(cell.dtype)]).cpu().numpy()
        return packed_skin(self.tm, n, host[:9 * S].reshape(S, 3, 3), host[9 * S:-S],
                           atoms=np.maximum(host[-S:], 1), numbers=numbers.cpu().numpy())

    def _rebuild(self, pos, cell, pbc, numbers, system):
        from .neighbors import batched_neighbor_list

        if self._auto_skin:
            self.skin = max(self._usual_skin, self._packed_skin(cell, pbc, system, numbers))
        cutoff = torch.tensor(self.r_max + self.skin, dtype=pos.dtype)
        if self._hip:
            from ._hip_sim import species_indices

            # Validate system membership in the search before indexing the reference cells.
            i, j, sys_map, shifts_idx = batched_neighbor_list(
                pos, cell, pbc, cutoff, system, cell.shape[0], compact=True, with_system=False)
            mapping = i, j
            species = species_indices(self.tm, numbers)
            ref = skin_reference(pos, cell, pbc, system.clone())
        else:
            ref = skin_reference(pos, cell, pbc, system.clone())
            if ref["mode"] == "cell_must_match" and self.nl_fn is torchsim_nl:
                self._refuse_open_singular(cell, pbc)
            if self.nl_fn is cuda_neighbor_list:  # the same search, without widening its int32 arrays
                i, j, sys_map, shifts_idx = batched_neighbor_list(
                    pos, cell, pbc, cutoff, system, cell.shape[0], compact=True, with_system=False)
                mapping = i, j
            else:
                mapping, sys_map, shifts_idx = self.nl_fn(pos, cell, pbc, cutoff, system)
            species = torch.from_numpy(self.tm.species_of(numbers.cpu().numpy())).to(pos.device)
        # torch-sim: dr = pos[m1] - pos[m0] + shift  ->  receiver = m1, sender = m0
        c = {
            "n": pos.shape[0], "S": cell.shape[0], "numbers": numbers.clone(),
            "system": ref["system"], "pos": ref["pos"], "cell": ref["cell"],
            "pbc": pbc.clone(), "mode": ref["mode"], "ref": ref,
            "system32": system.to(torch.int32).contiguous(),
            "periodic": bool(torch.as_tensor(pbc).all()),
            # per-system "periodic along all three axes", on the cell's device; (1,) for one pbc for the whole batch
            "periodic_rows": torch.as_tensor(pbc).reshape(-1, 3).all(-1).to(cell.device),
            "sender": mapping[0].to(torch.int32).contiguous(),
            "receiver": mapping[1].to(torch.int32).contiguous(),
            "sys_map": sys_map, "shifts_idx": shifts_idx.to(pos.dtype if self._device.type == "mps" else torch.int32),
            "species": species,
            "version": next_graph_version(),
        }
        if self._engine_list:
            self.tm.prepare_graph(species, c["system32"], c.pop("sender"), c.pop("receiver"),
                                  c.pop("shifts_idx").contiguous(), c["S"], c["version"], positions=pos)
            del c["sys_map"]
        self._cache = c
        if self._device.type == "mps":  # the engine reads these in place; the list itself is built on the host
            for k in ("species", "system32", "sender", "receiver"):
                c["dev_" + k] = c[k].to(self._device)

    def _features(self, state):
        from .embedding import program_heads

        spec = self.tm.program.meta.get("embedding")
        heads = bool(program_heads(self.tm.program))
        if not spec and not heads:
            return None
        out = {}
        if heads:  # several heads in one program: one head per system, required
            # torch-sim keeps a per-system extra (state.system_extras["head"]) through its split, slicing, pop,
            # concatenation and state conversions, and state.head reads it; a plain attribute is dropped by them.
            # A state without a head is refused rather than given the default head, so a head lost on the way
            # (an autobatcher's split and concatenation of a state that carried a plain attribute) cannot pass
            # silently.
            v = system_value(state, ("head",))
            if v is None:
                raise ValueError(
                    f"this model has several heads {program_heads(self.tm.program)}: set the head of every system "
                    "as state.system_extras['head'] = torch.tensor([program-head index per system]) (torch-sim 0.6 "
                    "or later; kept through torch-sim's split and concatenation), or as a plain state.head attribute "
                    "(torch-sim 0.5, which has no per-system extras; dropped by its split and concatenation)")
            out["head"] = v
        for f in (spec or {}).get("features", ()):
            name = f["name"]
            # torch-sim names (charge / spin), possibly in extras; an attribute that is None counts as absent
            v = system_value(state, (name, name.replace("total_", "")))
            if v is not None:
                out[name] = v
        return out

    # ------------------------------------------------------------ forward
    def forward(self, state, **_):
        """Evaluate energies, and optionally forces and stresses, of a torch-sim state.

        Parameters
        ----------
        state : torch_sim.state.SimState
            State with ``positions`` (shape ``(N, 3)``), ``row_vector_cell`` (``(S, 3, 3)`` or
            ``(3, 3)``), ``pbc``, ``atomic_numbers`` and ``system_idx``. For models with a joint
            embedding, ``charge`` and ``spin`` (or ``total_charge`` and ``total_spin``)
            attributes are used if present; otherwise the defaults apply. A polar model also reads an
            optional ``external_field`` attribute, shape ``(S, 3)`` (or ``(3,)``, applied to every
            system), in the units of :mod:`turbomace.polar`; a missing field is zero. Models without
            polar inputs do not use it. A program with several heads (``export_model(..., heads=...)``)
            needs the head of every system: ``state.system_extras["head"]``, an integer tensor of program-head
            indices (``program.meta["program_heads"]``), which torch-sim keeps through its split, slicing and
            concatenation (autobatching). A plain ``state.head`` attribute (indices or head names) is read too,
            but torch-sim drops it when it copies the state.
        **_
            Ignored.

        Returns
        -------
        dict of str to torch.Tensor
            Tensors of dtype ``dtype`` on the device of ``state``:

            ``"energy"``
                Shape ``(S,)``, eV.
            ``"forces"``
                Shape ``(N, 3)``, eV/Angstrom (only if ``compute_forces``).
            ``"stress"``
                Shape ``(S, 3, 3)``, eV/Angstrom^3 (only if ``compute_stress``): the virial over the cell volume
                for any cell spanning a positive volume, slabs and molecules in a box included. Zero for a
                singular cell, and for a polar model's system that is not periodic in all three directions (per
                system, also in a batch of mixed periodicity).
            ``"energies"``
                Shape ``(N,)``, eV (only if ``per_atom_energies``): per-atom energies, summing to ``"energy"``
                per system.
            ``"stresses"``
                Shape ``(N, 3, 3)``, eV/Angstrom^3 (only if ``per_atom_stresses``): each atom's virial share
                (:meth:`~turbomace.model.TurboMACE.compute`'s ``"atom_virial"``) divided by its system's cell
                volume, so the atoms of a system sum to its ``"stress"`` (ASE's per-atom stress). Zero where
                ``"stress"`` is.
            ``"charges"``, ``"dipoles"``, ``"dipole"``, ``"spins"``, ``"spin_charge_density"``
                Polar models only, on every call (the engine reads them back anyway): atomic charges ``(N,)`` in e,
                atomic dipoles ``(N, 3)``, the total dipole ``sum_i (q_i r_i + p_i)`` of each system ``(S, 3)``
                in e Angstrom and the spin outputs, as :meth:`~turbomace.model.TurboMACE.compute` returns them.
            ``"latent_charges"``, ``"les_energy"``, ``"les_node_energy"``
                MACELES models only: the latent charges ``(N,)``, the long-range energy of each system
                ``(S,)`` in eV and, with ``per_atom_energies``, its per-atom split ``(N,)``, as
                :meth:`~turbomace.model.TurboMACE.compute` returns them. A system periodic along some axes only raises
                ``ValueError``.

        Raises
        ------
        ValueError
            If the state contains an element the model does not support, the model needs an
            input feature that is missing, or a model with several heads gets a state without a head.
        RuntimeError
            From the default neighbour lists, if a system periodic in all three directions has a singular cell, as
            in ``compute()``. A slab or wire with a zero vector along an open direction is searched.
        """
        mps = self._device.type == "mps"
        # On mps the neighbour list, the Verlet-skin test and the cell shifts are handled on the host in
        # float64 (unified memory); the engine then reads the float32 MPS tensors in place.
        host = (lambda t: t.detach().cpu()) if mps else (lambda t: t.detach())  # noqa: E731
        pos = host(state.positions).to(torch.float64).contiguous()
        cell = host(state.row_vector_cell).to(torch.float64)
        if cell.ndim == 2:
            cell = cell.unsqueeze(0)
        pbc = host(torch.as_tensor(state.pbc, dtype=torch.bool))
        numbers = host(state.atomic_numbers)
        system = host(state.system_idx).to(torch.int64)
        if self._hip:
            if any(x.device != self._device for x in (pos, cell, numbers, system)):
                raise ValueError(f"HIP TorchSimModel needs positions, cell, numbers and system_idx on {self._device}")
            if numbers.shape != (len(pos),) or system.shape != (len(pos),):
                raise ValueError("atomic_numbers and system_idx must have one entry per atom")
            cell = cell.contiguous()
        if self._auto_skin:  # the skin for this call's size; a different one drops the stored list
            skin = resolve_skin("auto", pos.shape[0], self._device.type == "cuda")
            if skin != self._usual_skin:
                self.skin = self._usual_skin = skin
                self._cache = None
        if self._needs_rebuild(pos, cell, pbc, numbers, system):
            self._rebuild(pos, cell, pbc, numbers, system)
        c = self._cache
        if mps:
            shifts = compute_cell_shifts(cell, c["shifts_idx"], c["sys_map"]).contiguous()
            dispersion_inputs = {}
        else:
            # Keep lattice images compact across cell changes. The engine forms
            # current Cartesian shifts without allocating an E x 3 double tensor.
            shifts, cell = c.get("shifts_idx"), cell.contiguous()
            dispersion_inputs = {"cells": cell}
        charge = system_value(state, POLAR_KEYS["total_charge"])  # total_charge, else charge
        if self.tm.dispersion is not None:
            dispersion_inputs = {"cells": cell, "pbc": pbc}
            if self.tm.dispersion.model == "d4":
                dispersion_inputs["total_charges"] = charge
        if getattr(self.tm, "is_polar", False):  # charge and spin multiplicity per system from the state
            spin = system_value(state, POLAR_KEYS["total_spin"])  # total_spin, else spin
            # as mace-torch's torch-sim model: state.spin is the multiplicity, used as given (torch-sim < 0.6's
            # atoms_to_state defaults it to 0; absent, the engine takes 1), with the same warning when every system
            # has 0
            if (spin is not None and not getattr(self, "_warned_spin", False)
                    and bool((torch.as_tensor(spin) == 0).all())):
                import warnings

                from ._warn import TurboMACEWarning

                warnings.warn("polar model with total_spin = 0 for every system: the spin multiplicity of a singlet "
                              "is 1; set state.spin = torch.ones(...) if this is unintentional", TurboMACEWarning,
                              stacklevel=2)
                self._warned_spin = True
            # uniform external field per system, as the polar API takes it; absent means zero
            field = system_value(state, POLAR_KEYS["external_field"])
            dispersion_inputs.update(cells=cell, pbc=pbc, total_charges=charge, total_spins=spin,
                                     external_fields=field)
        elif self._les:  # MACELES: its latent Ewald op reads each system's cell and periodic flags
            dispersion_inputs.update(cells=cell, pbc=pbc)
        if mps:
            res = self.tm.compute_torch(
                state.positions.detach().to(torch.float32).contiguous(), c["dev_species"],
                c["dev_system32"], c["dev_sender"], c["dev_receiver"],
                shifts.to(device=self._device, dtype=torch.float32), int(cell.shape[0]), c["version"],
                forces=self._compute_forces, virial=self._compute_stress,
                features=self._features(state), node_energy=self.per_atom_energies,
                atom_virial=self.per_atom_stresses, **dispersion_inputs)  # host float64 cell and pbc
            cell = cell.to(device=self._device, dtype=torch.float32)
        else:
            res = self.tm.compute_torch(pos, c["species"], c["system32"],
                                        c.get("sender"), c.get("receiver"), shifts,
                                        int(cell.shape[0]), c["version"],
                                        forces=self._compute_forces, virial=self._compute_stress,
                                        features=self._features(state), node_energy=self.per_atom_energies,
                                        atom_virial=self.per_atom_stresses, **dispersion_inputs)
        out = {"energy": res["energy"].to(self._dtype)}
        if self._compute_forces:
            out["forces"] = res["forces"].to(self._dtype)
        if self._compute_stress:
            # per system: the virial over the cell volume for any cell with a positive volume, zero for a
            # singular cell; polar models only for systems periodic along all three axes (also within a mixed
            # batch). A fully periodic batch (the only kind torch-sim's SimState makes) takes no mask: the
            # per-step device ops stay those of the batch-wide rule.
            vol = torch.linalg.det(cell).abs()
            st = res["dE_dstrain"] / vol.clamp_min(1e-12).view(-1, 1, 1)
            if not c["periodic"]:
                st = torch.where(self._stress_rows(c, vol).view(-1, 1, 1), st, torch.zeros_like(st))
            out["stress"] = st.to(self._dtype)
        if self.per_atom_energies:  #
            out["energies"] = res["node_energy"].to(self._dtype)
        if self.per_atom_stresses:  # each atom's virial share over its system's volume, as the stress above
            vol = torch.linalg.det(cell).abs().clamp_min(1e-12)
            sa = res["atom_virial"] / vol[system].view(-1, 1, 1)
            if not c["periodic"]:
                rows = self._stress_rows(c, vol)
                rows = rows if rows.numel() == 1 else rows[system]
                sa = torch.where(rows.view(-1, 1, 1), sa, torch.zeros_like(sa))
            out["stresses"] = sa.to(self._dtype)
        if self._polar:  # the polar outputs the engine call has read back already, named as compute() names them
            for k in ("charges", "dipoles", "dipole", "spins", "spin_charge_density"):
                v = res.get(k)
                if v is not None:
                    out[k] = v.to(self._dtype)
        elif self._les:  # MACELES: the latent charges and the long-range energy, as compute() names them
            for k in ("latent_charges", "les_energy", "les_node_energy"):
                v = res.get(k)
                if v is not None:
                    out[k] = v.to(self._dtype)
        return out
