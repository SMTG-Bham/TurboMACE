"""torch-sim ModelInterface backed by the TurboMACE engine.

Neighbour lists are built with torch-sim's ``torchsim_nl`` at ``r_max + skin``
and reused while atoms remain within the Verlet skin at a fixed cell and PBC.
Any cell or PBC change rebuilds the list, including newly reachable periodic
images. Edges beyond ``r_max`` contribute exactly zero, so reuse is exact.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .model import TurboMACE, load

try:
    from torch_sim.models.interface import ModelInterface
    from torch_sim.neighbors import torchsim_nl
    from torch_sim.transforms import compute_cell_shifts
except ImportError as exc:  # pragma: no cover
    raise ImportError("turbomace.torchsim needs torch-sim-atomistic") from exc

_version = iter(range(1, 1 << 62))


class TorchSimModel(ModelInterface):
    def __init__(self, model, device: Optional[torch.device] = None,
                 dtype: torch.dtype = torch.float64, compute_forces: bool = True,
                 compute_stress: bool = True, skin: float = 0.5, radial: str = "spline",
                 spline_tol: float = 1e-7, neighbor_list_fn=None):
        super().__init__()
        self.tm = model if isinstance(model, TurboMACE) else load(model, radial=radial,
                                                                  spline_tol=spline_tol)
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
        return self._compute_stress

    @compute_stress.setter
    def compute_stress(self, value: bool) -> None:
        self._compute_stress = bool(value)

    @property
    def compute_forces(self) -> bool:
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
