"""Atoms stored across ranks (#39): every rank holds only the atoms its domain owns.

Built per rank from a unit cell and repetitions (:meth:`DistributedAtoms.from_unit_cell`, nothing global is
ever held), or selected from a structure every rank has (:meth:`DistributedAtoms.from_replicated`, for tests
and moderate sizes). Positions are kept wrapped into the cell with integer image counters (unwrapped =
wrapped + image @ cell). A rattle drawn from each atom's global id does not depend on the decomposition.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DistributedAtoms"]


def _hash_normal(ids, seed: int, dim: int = 3):
    """Standard normal numbers from a counter-based hash of (id, seed): the same for an atom on any rank."""
    import torch

    out = []
    for k in range(2 * dim):
        x = ids.to(torch.int64) * 0x2545F491 + (seed * 2 * dim + k) * 0x632BE5AB + 0x9E3779B9
        for _ in range(3):  # xorshift-multiply rounds on 63 bits
            x = x ^ (x >> 29)
            x = (x * 0x5851F42D4C957F2D) & 0x7FFFFFFFFFFFFFFF
            x = x ^ (x >> 31)
        out.append(((x >> 11).to(torch.float64) + 0.5) / float(1 << 52))
    u = torch.stack(out, dim=1)
    r = torch.sqrt(-2.0 * torch.log(u[:, :dim]))
    return r * torch.cos(2.0 * np.pi * u[:, dim:])


class DistributedAtoms:
    """This rank's atoms of a periodic structure split over a :class:`~turbomace.dd.grid.Grid`."""

    def __init__(self, grid, rank: int, ids, positions, numbers, masses, image=None, velocities=None):
        import torch

        self.grid, self.rank = grid, rank
        self.ids, self.numbers, self.masses = ids, numbers, masses
        self.positions = positions
        self.image = image if image is not None else torch.zeros_like(positions, dtype=torch.int64)
        self.velocities = velocities
        self.wrap()

    @property
    def device(self):
        return self.positions.device

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def frac(self):
        import torch

        return self.positions @ torch.as_tensor(self.grid.cinv, dtype=self.positions.dtype, device=self.device)

    def wrap(self):
        """Wrap positions into the cell, counting the periods crossed in ``image``."""
        import torch

        f = self.frac()
        k = torch.floor(f)
        if bool((k != 0).any()):
            cell = torch.as_tensor(self.grid.cell, dtype=self.positions.dtype, device=self.device)
            self.positions = self.positions - k @ cell
            self.image = self.image + k.to(torch.int64)

    @classmethod
    def from_unit_cell(cls, unit, reps, grid, rank: int, device, rattle: float = 0.0, seed: int = 0):
        """The atoms of ``unit * reps`` (an ``ase.Atoms`` unit cell) that ``rank`` owns, without building the
        whole structure. Global id = ((i * Ry + j) * Rz + k) * n_unit + atom index."""
        import torch

        reps = np.asarray(reps, dtype=np.int64)
        ucell = np.asarray(unit.cell.array, dtype=np.float64)
        if not np.allclose(grid.cell, ucell * reps[:, None]):
            raise ValueError("grid cell must be the unit cell times reps")
        ufrac = np.asarray(unit.get_scaled_positions(wrap=True), dtype=np.float64)
        nu = len(unit)
        lo, hi = grid.bounds(rank)
        # unit cells overlapping the domain, one more on each side (rattled atoms cross cell faces), wrapped
        rng = [np.unique(np.mod(np.arange(int(np.floor(lo[a] * reps[a])) - 1, int(np.ceil(hi[a] * reps[a])) + 1),
                                reps[a])) for a in range(3)]
        dev = torch.device(device)
        ii, jj, kk = torch.meshgrid(*[torch.as_tensor(r, device=dev) for r in rng], indexing="ij")
        cells = torch.stack([ii.reshape(-1), jj.reshape(-1), kk.reshape(-1)], dim=1)  # unit cells near the domain
        uf = torch.as_tensor(ufrac, dtype=torch.float64, device=dev)
        frac = (cells[:, None, :].to(torch.float64) + uf[None, :, :]) / torch.as_tensor(reps, device=dev)
        frac = frac.reshape(-1, 3)
        ids = ((cells[:, 0] * reps[1] + cells[:, 1]) * reps[2] + cells[:, 2])[:, None] * nu + \
            torch.arange(nu, device=dev)[None, :]
        ids = ids.reshape(-1)
        cell_t = torch.as_tensor(grid.cell, dtype=torch.float64, device=dev)
        pos = frac @ cell_t
        if rattle:
            pos = pos + rattle * _hash_normal(ids, seed)
            frac = pos @ torch.as_tensor(grid.cinv, dtype=torch.float64, device=dev)
        mine = grid.owner(torch.remainder(frac, 1.0)) == rank
        numbers = torch.as_tensor(unit.numbers, device=dev).repeat(len(cells))[mine]
        masses = torch.as_tensor(unit.get_masses(), dtype=torch.float64, device=dev).repeat(len(cells))[mine]
        return cls(grid, rank, ids[mine], pos[mine], numbers, masses)

    _FIELDS = ("ids", "positions", "image", "velocities", "numbers", "masses")

    def save(self, directory: str, step: int = 0):
        """Write this rank's atoms to ``directory/rank<rank>.pt`` (every rank calls it; no communication).

        One file per rank plus ``meta.json`` (from rank 0), so a restart (:meth:`load`) reads only the files whose
        domains overlap its own, on the same or a different number of ranks. Files are written under a temporary
        name and renamed, so a job killed mid-write leaves the previous checkpoint's files intact."""
        import json
        import os

        import torch

        os.makedirs(directory, exist_ok=True)
        data = {k: (None if getattr(self, k) is None else getattr(self, k).detach().cpu()) for k in self._FIELDS}
        data["step"] = int(step)
        path = os.path.join(directory, f"rank{self.rank:06d}.pt")
        torch.save(data, path + ".tmp")
        os.replace(path + ".tmp", path)
        if self.rank == 0:
            meta = dict(cell=self.grid.cell.tolist(), dims=list(self.grid.dims), P=self.grid.P, step=int(step),
                        halo=np.asarray(self.grid.halo).tolist())
            with open(os.path.join(directory, "meta.json.tmp"), "w") as f:
                json.dump(meta, f)
            os.replace(os.path.join(directory, "meta.json.tmp"), os.path.join(directory, "meta.json"))

    @classmethod
    def load(cls, directory: str, grid, rank: int, device):
        """This rank's atoms from a :meth:`save` directory, for ``grid`` (same cell; any number of ranks).

        Returns ``(atoms, step)``. Only the saved domains that overlap this rank's domain, widened by the saved
        halo (owned atoms may sit up to half a skin outside their domain between rebuilds), are read."""
        import json
        import os

        import torch

        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        if not np.allclose(np.asarray(meta["cell"]), grid.cell):
            raise ValueError("checkpoint cell differs from the grid's cell")
        P_old, dims_old, step = int(meta["P"]), tuple(meta["dims"]), int(meta["step"])
        if P_old == grid.P and dims_old == grid.dims:
            wanted = [rank]
        else:  # saved domains overlapping ours (periodically), widened by the saved halo
            lo, hi = grid.bounds(rank)
            pad = np.asarray(meta["halo"], dtype=np.float64)
            wanted = [r for r in range(P_old)
                      if all(_overlap_periodic(a0 - pad[a], a1 + pad[a], lo[a], hi[a])
                             for a, (a0, a1) in enumerate(zip(*_bounds(dims_old, r))))]
        parts = [torch.load(os.path.join(directory, f"rank{r:06d}.pt"), weights_only=False) for r in wanted]
        if any(int(d["step"]) != step for d in parts):
            raise ValueError(f"checkpoint files in {directory} are from different steps")
        dev = torch.device(device)
        cat = {k: (None if parts[0][k] is None else torch.cat([d[k] for d in parts]).to(dev)) for k in cls._FIELDS}
        del parts
        out = cls(grid, rank, cat["ids"], cat["positions"], cat["numbers"], cat["masses"], image=cat["image"],
                  velocities=cat["velocities"])
        mine = grid.owner(out.frac()) == rank
        if not bool(mine.all()):
            for k in cls._FIELDS:
                v = getattr(out, k)
                if v is not None:
                    setattr(out, k, v[mine])
        return out, step

    @classmethod
    def from_replicated(cls, atoms, grid, rank: int, device):
        """The atoms of ``atoms`` (the same structure on every rank) that ``rank`` owns; ids = indices."""
        import torch

        dev = torch.device(device)
        pos = torch.as_tensor(np.asarray(atoms.positions), dtype=torch.float64, device=dev)
        frac = pos @ torch.as_tensor(grid.cinv, dtype=torch.float64, device=dev)
        mine = grid.owner(torch.remainder(frac, 1.0)) == rank
        ids = torch.arange(len(atoms), device=dev)[mine]
        numbers = torch.as_tensor(np.asarray(atoms.numbers), device=dev)[mine]
        masses = torch.as_tensor(atoms.get_masses(), dtype=torch.float64, device=dev)[mine]
        vel = None
        if atoms.has("momenta"):
            vel = torch.as_tensor(np.asarray(atoms.get_velocities()), dtype=torch.float64, device=dev)[mine]
        return cls(grid, rank, ids, pos[mine], numbers, masses, velocities=vel)



def _bounds(dims, rank: int):
    """Fractional corners of domain ``rank`` of a grid with ``dims``."""
    Px, Py, Pz = dims
    c = np.array([rank // (Py * Pz), (rank // Pz) % Py, rank % Pz], dtype=np.float64)
    d = np.array(dims, dtype=np.float64)
    return c / d, (c + 1) / d


def _overlap_periodic(a0: float, a1: float, b0: float, b1: float) -> bool:
    """Whether [a0, a1) overlaps [b0, b1) modulo 1 (fractional coordinates)."""
    if a1 - a0 >= 1.0 or b1 - b0 >= 1.0:
        return True
    for k in (-1.0, 0.0, 1.0):
        if a0 + k < b1 and b0 < a1 + k:
            return True
    return False
