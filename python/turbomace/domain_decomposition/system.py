"""Atoms stored across ranks (#39): every rank holds only the atoms its domain owns.

Built per rank from a unit cell and repetitions (:meth:`DistributedAtoms.from_unit_cell`, nothing global is
ever held), or selected from a structure every rank has (:meth:`DistributedAtoms.from_replicated`, for tests
and moderate sizes). Positions are kept wrapped into the cell with integer image counters (unwrapped =
wrapped + image @ cell). A rattle drawn from each atom's global id does not depend on the decomposition.
"""

from __future__ import annotations

import numpy as np

from .grid import _bounds

__all__ = ["DistributedAtoms"]

_EXTRA = "x_"  # file prefix of DistributedAtoms.extra arrays in a saved part


def _hash_normal(ids, seed: int, dim: int = 3):
    """Standard normal numbers from a counter-based hash of (id, seed): the same for an atom on any rank."""
    import torch

    real = torch.float32 if ids.device.type == "mps" else torch.float64  # (MPS has no float64: Metal state, #391)
    out = []
    for k in range(2 * dim):
        x = ids.to(torch.int64) * 0x2545F491 + (seed * 2 * dim + k) * 0x632BE5AB + 0x9E3779B9
        for _ in range(3):  # xorshift-multiply rounds on 63 bits
            x = x ^ (x >> 29)
            x = (x * 0x5851F42D4C957F2D) & 0x7FFFFFFFFFFFFFFF
            x = x ^ (x >> 31)
        out.append(((x >> 11).to(real) + 0.5) / float(1 << 52))
    u = torch.stack(out, dim=1)
    r = torch.sqrt(-2.0 * torch.log(u[:, :dim]))
    return r * torch.cos(2.0 * np.pi * u[:, dim:])


class DistributedAtoms:
    """This rank's atoms of a periodic structure split over a :class:`~turbomace.domain_decomposition.grid.Grid`."""

    def __init__(self, grid, rank: int, ids, positions, numbers, masses, image=None, velocities=None):
        import torch

        self.grid, self.rank = grid, rank
        self.ids, self.numbers, self.masses = ids, numbers, masses
        self.positions = positions
        self.image = image if image is not None else torch.zeros_like(positions, dtype=torch.int64)
        self.velocities = velocities
        # other per-atom arrays (first dimension the owned atoms) that move with the atoms at migrations and are
        # written with them by save, e.g. MD components' per-atom state in a checkpoint (#430)
        self.extra = {}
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
        """Write this rank's atoms to ``directory/rank<rank>/`` (every rank calls it; no communication).

        One directory of ``.npy`` arrays per rank (ids, positions, image, numbers, masses, velocities) plus
        ``meta.json`` (from rank 0), so a restart (:meth:`load`) reads only the parts whose domains overlap its
        own, on the same or a different number of ranks. Each rank's arrays are written under a temporary name
        and renamed. :func:`turbomace.domain_decomposition.io.convert` writes a structure file in the same layout."""
        import os

        os.makedirs(directory, exist_ok=True)
        arrays = {k: getattr(self, k).detach().cpu().numpy() for k in self._FIELDS if getattr(self, k) is not None}
        arrays.update({_EXTRA + k: v.detach().cpu().numpy() for k, v in self.extra.items()})
        final = os.path.join(directory, f"rank{self.rank:06d}")
        _write_part(final, arrays, step)
        if self.rank == 0:
            write_meta(directory, self.grid.cell, self.grid.dims, step, self.grid.halo,
                       cuts=None if self.grid.uniform else self.grid.cuts)

    @classmethod
    def load(cls, directory: str, grid, rank: int, device):
        """This rank's atoms from a :meth:`save` (or :func:`turbomace.domain_decomposition.io.convert`) directory,
        for ``grid`` (same cell; any number of ranks).

        Returns ``(atoms, step)``. Only the saved parts whose domains overlap this rank's domain, widened by the
        saved halo (owned atoms may sit up to half a skin outside their domain between rebuilds), are read."""
        import json
        import os

        import torch

        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        if not np.allclose(np.asarray(meta["cell"]), grid.cell):
            raise ValueError("saved cell differs from the grid's cell")
        P_old, dims_old, step = int(meta["P"]), tuple(meta["dims"]), int(meta["step"])
        cuts_old = meta.get("cuts")  # balanced cut planes (#43); absent: even
        same = P_old == grid.P and dims_old == grid.dims and (
            all(np.array_equal(np.asarray(c), g) for c, g in zip(cuts_old, grid.cuts)) if cuts_old is not None
            else grid.uniform)
        if same:
            wanted = [rank]
        else:  # saved domains overlapping ours (periodically), widened by the saved halo
            lo, hi = grid.bounds(rank)
            pad = np.asarray(meta["halo"], dtype=np.float64) + 1e-9
            wanted = [r for r in range(P_old)
                      if all(_overlap_periodic(a0 - pad[a], a1 + pad[a], lo[a], hi[a])
                             for a, (a0, a1) in enumerate(zip(*_bounds(dims_old, r, cuts_old))))]
        dev = torch.device(device)
        extra = sorted({fn[:-4] for r in wanted for fn in os.listdir(os.path.join(directory, f"rank{r:06d}"))
                        if fn.startswith(_EXTRA) and fn.endswith(".npy")})
        fields = cls._FIELDS + tuple(extra)
        cat = {k: [] for k in fields}
        for r in wanted:
            part = os.path.join(directory, f"rank{r:06d}")
            with open(os.path.join(part, "step")) as f:
                if int(f.read()) != step:
                    raise ValueError(f"saved parts in {directory} are from different steps")
            for k in fields:
                fn = os.path.join(part, f"{k}.npy")
                if os.path.exists(fn):
                    cat[k].append(np.load(fn, mmap_mode="r"))
        if any(len(cat[k]) not in (0, len(wanted)) for k in fields):
            raise ValueError(f"saved parts in {directory} do not all hold the same arrays")
        cinv = torch.as_tensor(grid.cinv, dtype=torch.float64, device=dev)
        mine = []  # per part, the rows this rank owns
        for q in range(len(wanted)):
            p = torch.as_tensor(np.ascontiguousarray(cat["positions"][q]), dtype=torch.float64, device=dev)
            if same:  # this rank's own part: exactly the atoms it owned when it saved. Owned atoms may sit up to
                # half a skin outside the domain between rebuilds; filtering them by position here dropped them,
                # since no other rank reads this part (a resumed run then lost atoms). The first DomainSystem.build
                # sends them to their owners (_migrate) before it makes ghosts and the neighbour list.
                mine.append(torch.ones(p.shape[0], dtype=torch.bool, device=dev))
            else:
                mine.append(grid.owner(torch.remainder(p @ cinv, 1.0)) == rank)
        res = {k: (torch.cat([torch.as_tensor(np.ascontiguousarray(v), device=dev)[m] for v, m in zip(cat[k], mine)])
                   if cat[k] else None) for k in fields}
        if res["image"] is None:
            res["image"] = torch.zeros_like(res["positions"], dtype=torch.int64)
        da = cls(grid, rank, res["ids"], res["positions"].to(torch.float64), res["numbers"],
                 res["masses"].to(torch.float64), image=res["image"].to(torch.int64),
                 velocities=None if res["velocities"] is None else res["velocities"].to(torch.float64))
        da.extra = {k[len(_EXTRA):]: res[k] for k in extra}
        da.restored = True  # the first DomainSystem.build migrates and checks every id is present exactly once
        return da, step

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




def write_meta(directory: str, cell, dims, step: int, halo, cuts=None):
    """``meta.json`` of a saved or converted structure: cell, grid of parts (and its cut planes when uneven),
    step and the halo they may overlap."""
    import json
    import os

    meta = dict(cell=np.asarray(cell, dtype=np.float64).tolist(), dims=[int(x) for x in dims],
                P=int(np.prod(dims)), step=int(step), halo=np.broadcast_to(np.asarray(halo, dtype=np.float64),
                                                                            (3,)).tolist())
    if cuts is not None:
        meta["cuts"] = [np.asarray(c, dtype=np.float64).tolist() for c in cuts]
    tmp = os.path.join(directory, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f)
    os.replace(tmp, os.path.join(directory, "meta.json"))


def _write_part(final: str, arrays: dict, step: int):
    """One part's arrays as ``.npy`` files in ``final/`` (written to a temporary directory, then renamed)."""
    import os
    import shutil

    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for k, v in arrays.items():
        np.save(os.path.join(tmp, f"{k}.npy"), v)
    with open(os.path.join(tmp, "step"), "w") as f:
        f.write(str(int(step)))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)

def _overlap_periodic(a0: float, a1: float, b0: float, b1: float) -> bool:
    """Whether [a0, a1) overlaps [b0, b1) modulo 1 (fractional coordinates)."""
    if a1 - a0 >= 1.0 or b1 - b0 >= 1.0:
        return True
    for k in (-1.0, 0.0, 1.0):
        if a0 + k < b1 and b0 < a1 + k:
            return True
    return False
