"""torch-sim ModelInterface backed by the TurboMACE engine.

Neighbour lists are built with torch-sim's ``torchsim_nl`` at ``r_max + skin``
and reused while atoms remain within the Verlet skin at a fixed cell and PBC.
Any cell or PBC change rebuilds the list, including newly reachable periodic
images. Edges beyond ``r_max`` contribute exactly zero, so reuse is exact.

Positions and cell are evaluated in float64; the returned tensors are cast to the ``dtype`` of
the model. Energies are in eV, forces in eV/Angstrom and stresses in eV/Angstrom^3.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .model import TurboMACE, as_model

try:
    from torch_sim.models.interface import ModelInterface
    from torch_sim.neighbors import torchsim_nl
    from torch_sim.transforms import compute_cell_shifts
except ImportError as exc:  # pragma: no cover
    raise ImportError("turbomace.torchsim needs torch-sim-atomistic") from exc

_version = iter(range(1, 1 << 62))


class TorchSimModel(ModelInterface):
    """Wrap a TurboMACE model as a torch-sim ``ModelInterface``.

    The neighbour list is built for the cutoff ``r_max + skin`` and cached. On each call the
    cached list is reused unless one of the following holds, in which case it is rebuilt:

    * there is no cache yet, or ``skin <= 0`` (always rebuild);
    * the number of atoms or systems, or the shape of ``pbc``, changed;
    * the atomic numbers or the system indices changed;
    * the cell or the ``pbc`` flags changed in any way (even slightly, because newly reachable
      periodic images cannot be bounded by the old shifts);
    * twice the largest atomic displacement since the last rebuild is at least ``skin``.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        A loaded :class:`~turbomace.model.TurboMACE`, or the path of a ``.tmace`` file that is
        loaded with ``radial``, ``spline_tol`` and ``device``.
    device : torch.device, optional
        Device of the torch-sim state. For a model given as a path it is also the device the
        model is loaded on; for a loaded model it is not applied and, if omitted, the model's
        device is used. Defaults to the model's device.
    dtype : torch.dtype, optional
        Floating dtype of the returned energy, forces and stress (default ``torch.float64``).
        The calculation itself is always float64.
    compute_forces : bool, optional
        Return forces (default ``True``). Can be changed later through the property of the same
        name.
    compute_stress : bool, optional
        Return the stress (default ``True``). Can be changed later through the property of the
        same name.
    skin : float, optional
        Verlet skin in Angstrom added to ``r_max`` when building the neighbour list (default
        ``0.5``). ``0`` disables reuse.
    radial : str, optional
        ``"spline"`` or ``"exact"``, as for :func:`~turbomace.model.as_model`.
    spline_tol : float, optional
        Spline tolerance, as for :func:`~turbomace.model.as_model`.
    neighbor_list_fn : callable, optional
        Neighbour list function with the signature of ``torch_sim.neighbors.torchsim_nl``:
        ``fn(positions, cell, pbc, cutoff, system_idx) -> (mapping, system_mapping,
        shifts_idx)``. Defaults to ``torchsim_nl``.

    Attributes
    ----------
    tm : TurboMACE
        The wrapped model.
    skin : float
        Verlet skin in Angstrom.
    r_max : float
        Model cutoff in Angstrom.
    nl_fn : callable
        The neighbour list function in use.

    Raises
    ------
    ValueError
        If the device type differs from the model's device type, if ``skin`` is negative or not
        finite, or if ``radial`` or ``spline_tol`` conflicts with an already loaded model.
    ImportError
        When the module is imported, if ``torch-sim-atomistic`` is not installed.
    """

    def __init__(self, model, device: Optional[torch.device] = None,
                 dtype: torch.dtype = torch.float64, compute_forces: bool = True,
                 compute_stress: bool = True, skin: float = 0.5, radial: Optional[str] = None,
                 spline_tol: Optional[float] = None, neighbor_list_fn=None):
        super().__init__()
        self.tm = as_model(model, radial=radial, spline_tol=spline_tol,
                           device=None if device is None or isinstance(model, TurboMACE)
                           else str(torch.device(device)))
        self._device = torch.device(device or self.tm.device)
        if self._device.type != torch.device(self.tm.device).type:
            raise ValueError(f"model loaded on {self.tm.device}, torch-sim device {self._device}")
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        self.skin = float(skin)
        if not np.isfinite(self.skin) or self.skin < 0:
            raise ValueError("skin must be finite and non-negative")
        self.r_max = self.tm.r_max
        self.nl_fn = neighbor_list_fn or torchsim_nl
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
    @staticmethod
    def _key(tensor):
        # Retain the tensor so a freed allocation cannot be reused with the same
        # address/version and mistaken for unchanged input.
        return tensor, tensor._version, tensor.stride()

    @staticmethod
    def _unchanged(a, snapshot, key) -> bool:
        return (a.data_ptr() == key[0].data_ptr() and a._version == key[1]
                and a.shape == snapshot.shape and a.stride() == key[2]
                and a.dtype == snapshot.dtype and a.device == snapshot.device)

    @classmethod
    def _same(cls, a, b, key) -> bool:
        """Skip the device comparison when storage and its version are unchanged."""
        return cls._unchanged(a, b, key) or torch.equal(a, b)

    def _needs_rebuild(self, pos, cell, pbc, numbers, system) -> bool:
        c = self._cache
        if (c is None or self.skin <= 0 or c["n"] != pos.shape[0]
                or c["S"] != cell.shape[0] or pbc.shape != c["pbc"].shape):
            return True
        if not (self._same(numbers, c["numbers"], c["numbers_key"])
                and self._same(system, c["system"], c["system_key"])):
            return True
        # At fixed cell a pair distance changes by at most twice the largest
        # displacement. Old image shifts cannot bound newly reachable images
        # after cell deformation, so any cell change requires rebuilding.
        rebuild = ((2.0 * torch.linalg.vector_norm(pos - c["pos"], dim=-1).amax()) >= self.skin
                   if pos.shape[0] else torch.zeros((), dtype=torch.bool, device=pos.device))
        if not self._unchanged(cell, c["cell"], c["cell_key"]):
            rebuild = rebuild | (cell != c["cell"]).any()
        if not self._unchanged(pbc, c["pbc"], c["pbc_key"]):
            rebuild = rebuild | (pbc != c["pbc"].to(pbc.device)).any().to(pos.device)
        return bool(rebuild)  # One device predicate synchronization on the reuse path.

    def _rebuild(self, pos, cell, pbc, numbers, system):
        cutoff = torch.tensor(self.r_max + self.skin, dtype=pos.dtype)
        mapping, sys_map, shifts_idx = self.nl_fn(pos, cell, pbc, cutoff, system)
        # torch-sim: dr = pos[m1] - pos[m0] + shift  ->  receiver = m1, sender = m0
        self._cache = {
            "n": pos.shape[0], "S": cell.shape[0], "numbers": numbers.clone(),
            "system": system.clone(), "pos": pos.clone(), "cell": cell.clone(),
            "pbc": pbc.clone(), "cell_key": self._key(cell), "pbc_key": self._key(pbc),
            "numbers_key": self._key(numbers), "system_key": self._key(system),
            "system32": system.to(torch.int32).contiguous(),
            "periodic": bool(torch.as_tensor(pbc).all()),
            "sender": mapping[0].to(torch.int32).contiguous(),
            "receiver": mapping[1].to(torch.int32).contiguous(),
            "sys_map": sys_map, "shifts_idx": shifts_idx.to(pos.dtype),
            "species": torch.from_numpy(self.tm.species_of(numbers.cpu().numpy())).to(pos.device),
            "version": next(_version),
        }

    def _features(self, state):
        spec = self.tm.program.meta.get("embedding")
        if not spec:
            return None
        out = {}
        for f in spec["features"]:
            name = f["name"]
            v = getattr(state, name, None)
            if v is None:  # torch-sim names (charge / spin), possibly in extras
                v = getattr(state, name.replace("total_", ""), None)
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
            attributes are used if present; otherwise the defaults apply.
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
                Shape ``(S, 3, 3)``, eV/Angstrom^3 (only if ``compute_stress``). Zero unless
                periodic boundary conditions are enabled in all directions.

        Raises
        ------
        ValueError
            If the state contains an element the model does not support, or the model needs an
            input feature that is missing.
        """
        pos = state.positions.detach().to(torch.float64).contiguous()
        cell = state.row_vector_cell.detach().to(torch.float64)
        if cell.ndim == 2:
            cell = cell.unsqueeze(0)
        pbc = torch.as_tensor(state.pbc, dtype=torch.bool).detach()
        numbers = state.atomic_numbers.detach()
        system = state.system_idx.detach().to(torch.int64)
        if self._needs_rebuild(pos, cell, pbc, numbers, system):
            self._rebuild(pos, cell, pbc, numbers, system)
        c = self._cache
        shifts = compute_cell_shifts(cell, c["shifts_idx"], c["sys_map"]).contiguous()
        res = self.tm.compute_torch(pos, c["species"], c["system32"],
                                    c["sender"], c["receiver"], shifts,
                                    int(cell.shape[0]), c["version"],
                                    forces=self._compute_forces, virial=self._compute_stress,
                                    features=self._features(state))
        out = {"energy": res["energy"].to(self._dtype)}
        if self._compute_forces:
            out["forces"] = res["forces"].to(self._dtype)
        if self._compute_stress:
            vol = torch.linalg.det(cell).abs()
            periodic = c["periodic"]
            st = res["dE_dstrain"] / vol.clamp_min(1e-12).view(-1, 1, 1)
            out["stress"] = (st if periodic else torch.zeros_like(st)).to(self._dtype)
        return out
