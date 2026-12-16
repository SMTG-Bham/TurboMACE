"""Device collective variables on packed MD positions or PIMD centroids.

Atom numbers are local to each structure. Bind once, outside graph capture, and
evaluate with current positions and row-vector cells. The returned tensors are
the scalar per system, its Cartesian gradient, and d(value)/d(strain).
"""

from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np
import torch


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def _unit(x):
    length = _norm(x)
    return length, x / torch.where(length > 0, length, 1)[..., None]


def _strain(x, g):
    return (x[..., :, None] * g[..., None, :]).sum(1)


def _weights(values, n):
    w = np.ones(n) if values is None else np.asarray(values, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be finite, nonnegative and have a positive sum")
    return w / w.sum()


class CollectiveVariable:
    periodic = False

    def to_dict(self):
        # Also accept NumPy-backed atom selections and reference coordinates.
        return {
            "type": type(self).__name__,
            **{
                f.name: None if getattr(self, f.name) is None else np.asarray(getattr(self, f.name)).tolist()
                for f in fields(self)
            },
        }

    def bind_centroids(self, state):
        """Bind against PIMD walker offsets. Evaluate with state.centroid() and state.cells."""
        axes = np.repeat(np.asarray(state.pbc, dtype=bool)[:, None], 3, axis=1)
        return self.bind(state.offsets, state.cells, axes)

    def bind(self, offsets, cells, pbc):
        """Bind local indices and periodic geometry for one packed batch."""
        return _Bound(self, offsets, cells, pbc)


def bind_many(variables, offsets, cells, pbc):
    """Bind d CVs, returning values [S,d], gradients [N,d,3] and strain [S,d,3,3]."""
    functions = [v.bind(offsets, cells, pbc) for v in variables]
    if not functions:
        raise ValueError("supply at least one collective variable")

    def evaluate(pos, cells):
        results = [f(pos, cells) for f in functions]
        return tuple(torch.stack(v, dim=1) for v in zip(*results))

    return evaluate


class _Images:
    def __init__(self, cells, pbc):
        from ase.geometry import minkowski_reduce
        from ase.geometry.cell import complete_cell

        from . import _core

        mask = np.broadcast_to(np.asarray(pbc, dtype=bool), (len(cells), 3))
        transforms = np.zeros((len(cells), 3, 3))
        for i, (cell, axes) in enumerate(zip(cells.detach().cpu().numpy(), mask)):
            active = cell[axes]
            if len(active) and np.linalg.matrix_rank(active) < len(active):
                raise ValueError("periodic cell vectors must be linearly independent")
            complete = complete_cell(np.where(axes[:, None], cell, 0.0))
            basis = minkowski_reduce(complete, pbc=axes)[1]
            transforms[i, : len(active)] = basis[axes]
        self.transform = torch.as_tensor(transforms, device=cells.device, dtype=torch.float64)
        self.rank = torch.as_tensor(mask.sum(1).astype(np.int32), device=cells.device)
        self.cuda = cells.device.type == "cuda"
        self.image = _core._cuda_cv_images if self.cuda else _core._cv_images

    def __call__(self, d, cells):
        # A setup-time reduction makes the search short. The exact closest-vector
        # search remains valid even when a barostat subsequently shears this basis.
        lattice = self.transform @ cells.double()
        delta = d.to(torch.float64).contiguous()
        output = torch.empty_like(delta)
        if self.cuda:
            with torch.cuda.device(d.device):
                self.image(
                    len(cells),
                    d.shape[1],
                    delta.data_ptr(),
                    lattice.data_ptr(),
                    self.rank.data_ptr(),
                    output.data_ptr(),
                    torch.cuda.current_stream(d.device).cuda_stream,
                )
        else:
            self.image(delta.detach().numpy(), lattice.detach().numpy(), self.rank.numpy(), output.numpy())
        return output.to(d.dtype)


class _Bound:
    def __init__(self, cv, offsets, cells, pbc):
        self.cv = cv
        offsets = np.asarray(offsets)
        if cells.ndim != 3 or cells.shape[1:] != (3, 3) or cells.dtype not in (torch.float32, torch.float64):
            raise ValueError("expected floating-point row-vector cells of shape (systems, 3, 3)")
        if cells.device.type not in ("cpu", "cuda"):
            raise ValueError("device collective variables require CPU or CUDA tensors")
        if (
            offsets.shape != (len(cells) + 1,)
            or not np.issubdtype(offsets.dtype, np.integer)
            or offsets[0] != 0
            or (offsets[1:] < offsets[:-1]).any()
        ):
            raise ValueError("expected cumulative integer atom offsets, including the final atom count")
        pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (len(cells), 3))
        self.n_atoms, self.n_systems = int(offsets[-1]), len(cells)
        self.dtype, self.device = cells.dtype, cells.device
        ids = cv.indices()
        if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids):
            raise ValueError("CV atom indices must be nonnegative integers")
        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) and (np.diff(offsets) <= ids.max()).any():
            raise ValueError("CV atom index exceeds the size of a structure")
        self.idx = torch.as_tensor(offsets[:-1, None] + ids, device=cells.device)
        self.groups = []
        unique, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
        order = np.argsort(inverse, kind="stable")
        starts = np.cumsum(counts) - counts
        for count in np.unique(counts):
            matching = counts == count
            targets = offsets[:-1, None] + unique[matching]
            slots = order[starts[matching, None] + np.arange(count)]
            self.groups.append(
                (
                    torch.as_tensor(targets.ravel(), device=cells.device),
                    torch.as_tensor(slots, device=cells.device),
                )
            )
        self.images = _Images(cells, pbc) if getattr(cv, "mic", False) and np.any(pbc) else None
        self.data = cv.prepare(cells) if hasattr(cv, "prepare") else None

    def __call__(self, pos, cells):
        if (
            pos.shape != (self.n_atoms, 3)
            or cells.shape != (self.n_systems, 3, 3)
            or pos.device != self.device
            or cells.device != self.device
            or pos.dtype != self.dtype
            or cells.dtype != self.dtype
        ):
            raise ValueError("positions and cells must match the bound batch, device and floating-point precision")

        def image(d):
            return self.images(d, cells) if self.images is not None else d

        value, local, strain = self.cv.terms(pos[self.idx], cells, image, self.data)
        gradient = torch.zeros_like(pos)
        for targets, slots in self.groups:
            gradient.index_copy_(0, targets, local[:, slots].sum(2).reshape(-1, 3))
        return value, gradient, strain


@dataclass
class Cartesian(CollectiveVariable):
    atom: int
    axis: int

    def indices(self):
        if self.axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        return [self.atom]

    def terms(self, x, cell, image, data):
        g = torch.zeros_like(x)
        g[..., self.axis] = 1
        return x[:, 0, self.axis], g, _strain(x, g)


@dataclass
class Distance(CollectiveVariable):
    i: int
    j: int
    mic: bool = True

    def indices(self):
        if self.i == self.j:
            raise ValueError("distance needs distinct atoms")
        return [self.i, self.j]

    def terms(self, x, cell, image, data):
        d = image(x[:, 1:] - x[:, :1])
        r, u = _unit(d)
        return r[:, 0], torch.cat((-u, u), 1), _strain(d, u)


@dataclass
class Angle(CollectiveVariable):
    i: int
    j: int
    k: int
    mic: bool = True

    def indices(self):
        return [self.i, self.j, self.k]

    def terms(self, x, cell, image, data):
        arms = image(torch.stack((x[:, 0], x[:, 2]), 1) - x[:, 1:2])
        lengths, u = _unit(arms)
        a, b = u.unbind(1)
        sin, normal = _unit(torch.linalg.cross(a, b))
        theta = torch.atan2(sin, (a * b).sum(-1))
        ga = torch.linalg.cross(a, normal) / lengths[:, 0, None]
        gb = torch.linalg.cross(normal, b) / lengths[:, 1, None]
        return (
            theta,
            torch.stack((ga, -ga - gb, gb), 1),
            _strain(arms, torch.stack((ga, gb), 1)),
        )


@dataclass
class Torsion(CollectiveVariable):
    i: int
    j: int
    k: int
    l: int
    mic: bool = True
    periodic = True

    def indices(self):
        return [self.i, self.j, self.k, self.l]

    def terms(self, x, cell, image, data):
        bonds = image(x[:, 1:] - x[:, :-1])
        a, b, c = bonds.unbind(1)
        length, axis = _unit(b)
        n = torch.linalg.cross(a, b)
        m = torch.linalg.cross(b, c)
        sine = (torch.linalg.cross(n, m) * axis).sum(-1)
        cosine = (n * m).sum(-1)
        angle = torch.atan2(sine, cosine)
        angle = torch.where(angle >= torch.pi, angle - 2 * torch.pi, angle)
        ga = n * (length / n.square().sum(-1))[:, None]
        gc = m * (length / m.square().sum(-1))[:, None]
        gb = -ga * ((a * axis).sum(-1) / length)[:, None] - gc * ((c * axis).sum(-1) / length)[:, None]
        return (
            angle,
            torch.stack((-ga, ga - gb, gb - gc, gc), 1),
            _strain(bonds, torch.stack((ga, gb, gc), 1)),
        )


def _whole(x, image):
    return torch.cat((x[:, :1], x[:, :1] + image(x[:, 1:] - x[:, :-1]).cumsum(1)), 1)


@dataclass
class GroupDistance(CollectiveVariable):
    group_a: list
    group_b: list
    weights_a: list | None = None
    weights_b: list | None = None
    mic: bool = True

    def indices(self):
        return list(self.group_a) + list(self.group_b)

    def prepare(self, cells):
        return tuple(
            cells.new_tensor(_weights(w, len(ids)))[None, :, None]
            for w, ids in (
                (self.weights_a, self.group_a),
                (self.weights_b, self.group_b),
            )
        )

    def terms(self, x, cell, image, weights):
        a, b = x.split((len(self.group_a), len(self.group_b)), 1)
        wa, wb = weights
        d = image((_whole(b, image) * wb).sum(1, keepdim=True) - (_whole(a, image) * wa).sum(1, keepdim=True))
        r, u = _unit(d)
        return r[:, 0], torch.cat((-wa * u, wb * u), 1), _strain(d, u)


@dataclass
class GyrationRadius(CollectiveVariable):
    atoms: list
    weights: list | None = None
    mic: bool = True

    def indices(self):
        return self.atoms

    def prepare(self, cells):
        return cells.new_tensor(_weights(self.weights, len(self.atoms)))[None, :, None]

    def terms(self, x, cell, image, weights):
        x = _whole(x, image)
        d = x - (x * weights).sum(1, keepdim=True)
        r = (weights * d.square()).sum((1, 2)).sqrt()
        g = weights * d / torch.where(r > 0, r, 1)[:, None, None]
        return r, g, _strain(d, g)


@dataclass
class CellVolume(CollectiveVariable):
    def indices(self):
        return []

    def terms(self, x, cell, image, data):
        volume = (torch.linalg.cross(cell[:, 0], cell[:, 1]) * cell[:, 2]).sum(-1).abs()
        return volume, x, torch.diag_embed(volume[:, None].expand(-1, 3))


@dataclass
class CellLength(CollectiveVariable):
    axis: int

    def indices(self):
        if self.axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        return []

    def terms(self, x, cell, image, data):
        a = cell[:, self.axis : self.axis + 1]
        r, u = _unit(a)
        return r[:, 0], x, _strain(a, u)


def _quaternion_rotation(cov, kernel):
    matrix = cov.double().contiguous()
    result = torch.empty_like(matrix)
    if matrix.is_cuda:
        with torch.cuda.device(matrix.device):
            kernel(
                len(matrix), matrix.data_ptr(), result.data_ptr(), torch.cuda.current_stream(matrix.device).cuda_stream
            )
    else:
        kernel(matrix.detach().numpy(), result.numpy())
    return result.to(cov.dtype)


@dataclass
class RMSD(CollectiveVariable):
    atoms: list
    reference: list
    weights: list | None = None
    mic: bool = True

    def indices(self):
        return self.atoms

    def prepare(self, cells):
        from . import _core

        w = _weights(self.weights, len(self.atoms))
        ref = np.asarray(self.reference, dtype=float)
        if ref.shape != (len(w), 3) or not np.isfinite(ref).all():
            raise ValueError("reference must contain a finite 3-vector for each selected atom")
        return (
            cells.new_tensor(w)[None, :, None],
            cells.new_tensor(ref - w @ ref),
            16 * torch.finfo(cells.dtype).eps * np.linalg.norm(ref - w @ ref, axis=1).max(),
            _core._cuda_cv_rotation if cells.is_cuda else _core._cv_rotation,
        )

    def terms(self, x, cell, image, data):
        weights, ref, roundoff, kernel = data
        x = _whole(x - x[:, :1], image)
        centered = x - (weights * x).sum(1, keepdim=True)
        # Keep the same arithmetic per structure. cuBLAS can select different
        # reduction orders for a single GEMM and a strided batch of GEMMs.
        cov = ((ref * weights)[..., None] * centered[:, :, None, :]).sum(1)
        rotation = _quaternion_rotation(cov, kernel)
        fitted = (ref[None, :, :, None] * rotation[:, None]).sum(2)
        delta = centered - fitted
        rmsd = (weights * delta.square()).sum((1, 2)).sqrt()
        # At exact superposition the norm has no unique derivative. Choose zero,
        # including residuals at the precision of the rotation and centering.
        rmsd = torch.where(rmsd <= roundoff, 0.0, rmsd)
        g = weights * delta / torch.where(rmsd == 0, torch.inf, rmsd)[:, None, None]
        return rmsd, g, _strain(centered, g)


@dataclass
class Coordination(CollectiveVariable):
    group_a: list
    group_b: list
    r0: float
    d0: float = 0.0
    n: int = 6
    m: int = 12
    exclude: tuple = ()
    cutoff: float | None = None
    mic: bool = True

    def indices(self):
        if not np.isfinite([self.r0, self.d0]).all() or self.r0 <= 0 or self.d0 < 0:
            raise ValueError("r0 must be positive and d0 nonnegative")
        if not all(isinstance(v, Integral) for v in (self.n, self.m)) or not 1 < self.n < self.m:
            raise ValueError("rational switch needs integer powers 1 < n < m")
        excluded = {tuple(sorted(pair)) for pair in self.exclude}
        pairs = sorted({tuple(sorted((i, j))) for i in self.group_a for j in self.group_b if i != j} - excluded)
        return [atom for pair in pairs for atom in pair]

    def prepare(self, cells):
        # Match the finite range of PLUMED COORDINATION's R_0/NN/MM form.
        cutoff = self.cutoff
        if cutoff is None:
            cutoff = self.d0 + self.r0 * (1.0e-5 ** (1.0 / (self.n - self.m)))
        if not np.isfinite(cutoff) or cutoff <= self.d0:
            raise ValueError("cutoff must be finite and greater than d0")
        z = (cutoff - self.d0) / self.r0
        if z == 1:
            last = self.n / self.m
        elif z > 1:
            last = z ** (self.n - self.m) * (1 - z ** (-self.n)) / (1 - z ** (-self.m))
        else:
            last = (1 - z**self.n) / (1 - z**self.m)
        if last >= 1:
            raise ValueError("switch at the cutoff is indistinguishable from one at this precision")
        return cutoff, last

    def terms(self, x, cell, image, data):
        d = image(x[:, 1::2] - x[:, ::2])
        r, u = _unit(d)
        z = ((r - self.d0) / self.r0).clamp_min(0)
        # Evaluate powers on [0,1]. Reciprocal powers avoid overflow far outside the switch.
        big = z > 1
        v = torch.where(big, 1 / z.clamp_min(1), z)
        n, m = self.n, self.m
        if m == 2 * n:
            inv = 1 / (1 + v.pow(n))
            val = torch.where(big, v.pow(n) * inv, inv)
            slope = -n * v.pow(n - 1) * inv.square() * torch.where(big, v.square(), 1)
        else:
            an, am = v.pow(n), v.pow(m)
            near = (v - 1).abs() < 1e-4
            den = torch.where(near, 1, 1 - am)
            f = (1 - an) / den
            df = (m * v.pow(m - 1) * f - n * v.pow(n - 1)) / den
            val = torch.where(big, v.pow(m - n) * f, f)
            slope = torch.where(big, -v.pow(m - n + 1) * ((m - n) * f + v * df), df)
            # Taylor expansion at the removable singularity z=1.
            t = z - 1
            a = (n - m) / 2
            b = (n - 1) * (n - 2) / 6 - (m - 1) * (m - 2) / 6 - a * (m - 1) / 2
            c = (
                ((n - 1) * (n - 2) * (n - 3) - (m - 1) * (m - 2) * (m - 3)) / 24
                - a * (m - 1) * (m - 2) / 6
                - b * (m - 1) / 2
            )
            val = torch.where(near, n / m * (1 + t * (a + t * (b + t * c))), val)
            slope = torch.where(near, n / m * (a + t * (2 * b + 3 * t * c)), slope)
        cutoff, last = data
        val = torch.where(r < cutoff, (val - last) / (1 - last), 0.0)
        slope = torch.where(r < cutoff, slope / (1 - last), 0.0)
        g = u * (slope / self.r0)[..., None]
        return val.sum(1), torch.stack((-g, g), 2).reshape_as(x), _strain(d, g)


@dataclass
class LinearCombination(CollectiveVariable):
    variables: list
    coefficients: list

    def to_dict(self):
        return dict(
            type="LinearCombination",
            variables=[v.to_dict() for v in self.variables],
            coefficients=np.asarray(self.coefficients).tolist(),
        )

    def bind(self, offsets, cells, pbc):
        if (
            not self.variables
            or len(self.coefficients) != len(self.variables)
            or not np.isfinite(self.coefficients).all()
        ):
            raise ValueError("supply a finite coefficient per collective variable")
        terms = [(c, v.bind(offsets, cells, pbc)) for c, v in zip(self.coefficients, self.variables)]

        def evaluate(pos, cells):
            values = [(c, f(pos, cells)) for c, f in terms]
            return tuple(sum(c * row[i] for c, row in values) for i in range(3))

        return evaluate


_TYPES = {
    cls.__name__: cls
    for cls in (
        Cartesian,
        Distance,
        Angle,
        Torsion,
        GroupDistance,
        GyrationRadius,
        RMSD,
        Coordination,
        CellVolume,
        CellLength,
        LinearCombination,
    )
}


def from_dict(record):
    options = dict(record)
    cls = _TYPES.get(options.pop("type", None))
    if cls is None:
        raise ValueError("unknown collective variable")
    if cls is LinearCombination:
        options["variables"] = [from_dict(v) for v in options["variables"]]
    return cls(**options)
