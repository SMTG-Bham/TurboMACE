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
        self.cuda = cells.device.type == "cuda" and torch.version.hip is None
        self.rank = torch.as_tensor(mask.sum(1).astype(np.int32), device=cells.device if self.cuda else "cpu")
        self.image = _core._cuda_cv_images if self.cuda else _core._cv_images

    def __call__(self, d, cells):
        # A setup-time reduction makes the search short. The exact closest-vector
        # search remains valid even when a barostat subsequently shears this basis.
        lattice = self.transform @ cells.double()
        delta = d.to(torch.float64).contiguous()
        output = torch.empty_like(delta, device=delta.device if self.cuda else "cpu")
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
            # ROCm uses the same exact host search on the selected CV vectors.
            self.image(delta.detach().cpu().numpy(), lattice.detach().cpu().numpy(), self.rank.numpy(), output.numpy())
        return output.to(device=d.device, dtype=d.dtype)


class _Batch:
    """A CV bound to one packed batch: the checks of the batch and of every call."""

    def __init__(self, cv, offsets, cells, pbc, ids):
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
        self.pbc = np.array(np.broadcast_to(np.asarray(pbc, dtype=bool), (len(cells), 3)))
        self.n_atoms, self.n_systems = int(offsets[-1]), len(cells)
        self.dtype, self.device = cells.dtype, cells.device
        if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids):
            raise ValueError("CV atom indices must be nonnegative integers")
        self.ids = np.asarray(ids, dtype=np.int64)
        if len(ids) and (np.diff(offsets) <= self.ids.max()).any():
            raise ValueError("CV atom index exceeds the size of a structure")
        self.offsets = offsets.copy()

    def check(self, pos, cells):
        if (
            pos.shape != (self.n_atoms, 3)
            or cells.shape != (self.n_systems, 3, 3)
            or pos.device != self.device
            or cells.device != self.device
            or pos.dtype != self.dtype
            or cells.dtype != self.dtype
        ):
            raise ValueError("positions and cells must match the bound batch, device and floating-point precision")


class _Bound(_Batch):
    def __init__(self, cv, offsets, cells, pbc):
        super().__init__(cv, offsets, cells, pbc, cv.indices())
        offsets, ids = self.offsets, self.ids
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
        self.images = _Images(cells, self.pbc) if getattr(cv, "mic", False) and np.any(self.pbc) else None
        self.data = cv.prepare(cells) if hasattr(cv, "prepare") else None

    def __call__(self, pos, cells):
        self.check(pos, cells)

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
    cuda = matrix.is_cuda and torch.version.hip is None
    result = torch.empty_like(matrix, device=matrix.device if cuda else "cpu")
    if cuda:
        with torch.cuda.device(matrix.device):
            kernel(
                len(matrix), matrix.data_ptr(), result.data_ptr(), torch.cuda.current_stream(matrix.device).cuda_stream
            )
    else:
        kernel(matrix.detach().cpu().numpy(), result.numpy())
    return result.to(device=cov.device, dtype=cov.dtype)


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
            _core._cuda_cv_rotation if cells.is_cuda and torch.version.hip is None else _core._cv_rotation,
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


def _check_rational(r0, d0, n, m):
    if not np.isfinite([r0, d0]).all() or r0 <= 0 or d0 < 0:
        raise ValueError("r0 must be positive and d0 nonnegative")
    if not all(isinstance(v, Integral) for v in (n, m)) or not 1 < n < m:
        raise ValueError("rational switch needs integer powers 1 < n < m")


def _rational_range(r0, d0, n, m, cutoff):
    """The finite range and the unshifted value there, as PLUMED's R_0/D_0/NN/MM form with its default D_MAX."""
    if cutoff is None:
        cutoff = d0 + r0 * (1.0e-5 ** (1.0 / (n - m)))
    if not np.isfinite(cutoff) or cutoff <= d0:
        raise ValueError("cutoff must be finite and greater than d0")
    z = (cutoff - d0) / r0
    if z == 1:
        last = n / m
    elif z > 1:
        last = z ** (n - m) * (1 - z ** (-n)) / (1 - z ** (-m))
    else:
        last = (1 - z**n) / (1 - z**m)
    if last >= 1:
        raise ValueError("switch at the cutoff is indistinguishable from one at this precision")
    return cutoff, last


def _rational(r, r0, d0, n, m, data):
    """Value and z derivative of the shifted rational switch (1 - z^n)/(1 - z^m), z = (r - d0)/r0, zero from the cutoff."""
    z = ((r - d0) / r0).clamp_min(0)
    # Evaluate powers on [0,1]. Reciprocal powers avoid overflow far outside the switch.
    big = z > 1
    v = torch.where(big, 1 / z.clamp_min(1), z)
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
    return val, slope  # the slope is d/dz: divide by r0 for d/dr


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
        _check_rational(self.r0, self.d0, self.n, self.m)
        excluded = {tuple(sorted(pair)) for pair in self.exclude}
        pairs = sorted({tuple(sorted((i, j))) for i in self.group_a for j in self.group_b if i != j} - excluded)
        return [atom for pair in pairs for atom in pair]

    def prepare(self, cells):
        # Match the finite range of PLUMED COORDINATION's R_0/NN/MM form.
        return _rational_range(self.r0, self.d0, self.n, self.m, self.cutoff)

    def terms(self, x, cell, image, data):
        d = image(x[:, 1::2] - x[:, ::2])
        r, u = _unit(d)
        val, slope = _rational(r, self.r0, self.d0, self.n, self.m, data)
        g = u * (slope / self.r0)[..., None]
        return val.sum(1), torch.stack((-g, g), 2).reshape_as(x), _strain(d, g)


def _solid_harmonics(u, l):
    """Real regular solid harmonics R_lm of degree l at u [..., 3] and their gradients, m = -l..l.

    R_lm(u) = N_lm Q_l^|m|(z, r^2) {cos, sin}(m phi) r_xy^|m| is a homogeneous polynomial, so at a unit vector it equals
    the orthonormal real spherical harmonic Y_lm (sum_m Y_lm^2 = (2l+1)/(4 pi)). Q follows the associated Legendre
    recurrence in z and r^2 = x^2 + y^2 + z^2, and every term carries its derivatives. Returns values [..., 2l+1] and
    gradients [..., 2l+1, 3] of the polynomial (not yet projected onto the sphere).
    """
    x, y, z = u.unbind(-1)
    r2 = (u * u).sum(-1)
    one, zero = torch.ones_like(z), torch.zeros_like(z)
    # C_m + i S_m = (x + i y)^m with dC_m/dx = m C_{m-1}, dC_m/dy = -m S_{m-1}, dS_m/dx = m S_{m-1}, dS_m/dy = m C_{m-1}
    cs = [(one, zero)]
    for _ in range(l):
        c, s = cs[-1]
        cs.append((x * c - y * s, x * s + y * c))
    values, grads = [None] * (2 * l + 1), [None] * (2 * l + 1)
    for m in range(l + 1):
        # Q_m^m = (2m-1)!!, Q_{m+1}^m = (2m+1) z Q_m^m, Q_k^m = ((2k-1) z Q_{k-1} - (k+m-1) r^2 Q_{k-2}) / (k-m)
        q0 = float(np.prod(np.arange(2 * m - 1, 0, -2))) * one
        dz0, dr0 = zero, zero
        q, dz, dr = q0, dz0, dr0
        if l > m:
            q1 = (2 * m + 1) * z * q0
            dz1, dr1 = (2 * m + 1) * q0, zero
            q, dz, dr = q1, dz1, dr1
            for k in range(m + 2, l + 1):
                q = ((2 * k - 1) * z * q1 - (k + m - 1) * r2 * q0) / (k - m)
                dz = ((2 * k - 1) * (q1 + z * dz1) - (k + m - 1) * r2 * dz0) / (k - m)
                dr = ((2 * k - 1) * z * dr1 - (k + m - 1) * (q0 + r2 * dr0)) / (k - m)
                q0, dz0, dr0, q1, dz1, dr1 = q1, dz1, dr1, q, dz, dr
        gq = torch.stack((2 * x * dr, 2 * y * dr, dz + 2 * z * dr), -1)
        norm = np.sqrt((2 * l + 1) / (4 * np.pi) * np.exp(_lgamma(l - m + 1) - _lgamma(l + m + 1)))
        if m == 0:
            values[l], grads[l] = norm * q, norm * gq
            continue
        norm *= np.sqrt(2.0)
        c, s = cs[m]
        cm, sm = cs[m - 1]
        gc = torch.stack((m * cm, -m * sm, zero), -1)
        gs = torch.stack((m * sm, m * cm, zero), -1)
        values[l + m] = norm * q * c
        grads[l + m] = norm * (gq * c[..., None] + q[..., None] * gc)
        values[l - m] = norm * q * s
        grads[l - m] = norm * (gq * s[..., None] + q[..., None] * gs)
    return torch.stack(values, -1), torch.stack(grads, -2)


def _lgamma(x):
    from math import lgamma

    return lgamma(x)


def _periodic_width(cells, pbc):
    """The smallest distance between opposite periodic faces of a batch of cells, infinite without any."""
    cells = cells.detach().cpu().double().numpy()
    areas = np.linalg.norm(np.cross(cells[:, [1, 2, 0]], cells[:, [2, 0, 1]]), axis=2)
    volumes = np.broadcast_to(abs(np.linalg.det(cells))[:, None], areas.shape)
    widths = np.divide(volumes, areas, out=np.zeros_like(areas), where=areas > 0)
    return widths[np.broadcast_to(np.asarray(pbc, dtype=bool), widths.shape)].min(initial=np.inf)


def _magnitude(acc, total, c):
    """sqrt(c sum_m (acc_m / total)^2) and the factor c / (value total^2) that its derivative needs; zero where empty."""
    safe = torch.where(total > 0, total, 1)
    q = acc / safe[..., None]
    value = (c * q.square().sum(-1)).sqrt()
    value = torch.where(total > 0, value, 0.0)
    factor = torch.where(value > 0, c / torch.where(value > 0, value, 1), 0.0)
    return value, q, factor / safe


@dataclass
class Steinhardt(CollectiveVariable):
    """Steinhardt bond-orientational order Q_l of ``sites`` from their bonds to ``neighbours``.

    Each ordered pair (i, j), i in ``sites`` and j in ``neighbours`` with i != j, has the weight s(r_ij) of the
    rational switch used by :class:`Coordination` (r0, d0, n, m and the same finite cutoff) and the orthonormal real
    spherical harmonics Y_lm of its direction, through the minimum image. ``mode="local"`` averages the per-site
    magnitudes q_l(i) = sqrt(4 pi/(2l+1) sum_m q_lm(i)^2), with q_lm(i) = sum_j s_ij Y_lm(r_ij) / sum_j s_ij, over
    ``sites``. ``mode="global"`` is the magnitude of the bond average sum_ij s_ij Y_lm / sum_ij s_ij. A perfect
    crystal gives the same value in both modes; a polycrystal or a liquid gives a smaller global value. PLUMED's
    ``Q4``/``Q6 ... MEAN`` leaves out the 4 pi/(2l+1) factor: it equals the local value times sqrt((2l+1)/(4 pi))
    when its ``D_MAX`` is this cutoff.

    A site with no bond inside the cutoff (or a system with none, globally) contributes zero with zero gradient. So
    does an environment whose q_lm vanish (the magnitude has no derivative there). A site with one bond has q_l = 1
    however small its weight, so its value jumps when that bond leaves the cutoff; use a cutoff that keeps several
    neighbours. Each pair uses one image: periodic cell widths must be at least twice the cutoff. On CUDA the cost
    and memory grow as len(sites) x len(neighbours), because a captured graph needs fixed shapes. The CPU evaluates
    only the pairs inside the cutoff, except in small clusters.
    """

    sites: list
    r0: float
    l: int = 6
    neighbours: list | None = None
    mode: str = "local"
    d0: float = 0.0
    n: int = 6
    m: int = 12
    cutoff: float | None = None
    mic: bool = True

    def _groups(self):
        """The sites and neighbours, after the checks of every argument."""
        _check_rational(self.r0, self.d0, self.n, self.m)
        if isinstance(self.l, bool) or not isinstance(self.l, Integral) or not 1 <= self.l <= 12:
            raise ValueError("l must be an integer from 1 to 12")
        if self.mode not in ("local", "global"):
            raise ValueError('mode must be "local" or "global"')
        sites = [int(i) for i in self.sites]
        neighbours = sites if self.neighbours is None else [int(j) for j in self.neighbours]
        if not sites or not neighbours or len(set(sites)) != len(sites) or len(set(neighbours)) != len(neighbours):
            raise ValueError("sites and neighbours must be nonempty lists of distinct atoms")
        return sites, neighbours

    def indices(self):
        sites, neighbours = self._groups()
        # every (site, neighbour) slot, self pairs included and masked, so the shape is fixed
        return [atom for i in sites for j in neighbours for atom in (i, j)]

    def bind(self, offsets, cells, pbc):
        sites, neighbours = self._groups()  # argument checks first
        if self.mic:
            cutoff = _rational_range(self.r0, self.d0, self.n, self.m, self.cutoff)[0]
            width = _periodic_width(cells, pbc)
            if width < 2 * cutoff:
                raise ValueError(
                    f"periodic cell width {width:.4g} is under twice the Steinhardt cutoff "
                    f"{cutoff:.4g}: each pair takes one image, so use a supercell"
                )
        # a captured CUDA graph needs fixed shapes, and for small clusters they take less time than a search
        fixed = cells.device.type == "cuda" or len(cells) * len(sites) * len(neighbours) <= 1000
        return (_Bound if fixed else _Bonds)(self, offsets, cells, pbc)

    def prepare(self, cells):
        cutoff, last = _rational_range(self.r0, self.d0, self.n, self.m, self.cutoff)
        mask = torch.as_tensor(np.not_equal.outer(*self._groups()), device=cells.device)
        return cutoff, last, mask

    def _order(self, d, mask, switch, reduce, expand):
        """The magnitude of each environment's bond average and its derivative by every bond vector d [..., 3].

        ``reduce`` sums a value per bond over the environments, and ``expand`` gives every bond the value of its
        environment: a site (``mode="local"``) or a system.
        """
        r, u = _unit(d)
        s, ds = _rational(r, self.r0, self.d0, self.n, self.m, switch)
        s, ds = torch.where(mask, s, 0.0), torch.where(mask, ds / self.r0, 0.0)
        y, dy = _solid_harmonics(u, self.l)
        # gradient of Y_lm(d / r) with respect to d: (grad R(u) - l R(u) u) / r, orthogonal to u
        dy = (dy - self.l * y[..., None] * u[..., None, :]) / torch.where(r > 0, r, 1)[..., None, None]
        value, q, factor = _magnitude(reduce(s[..., None] * y), reduce(s), 4 * np.pi / (2 * self.l + 1))
        q, factor = expand(q), expand(factor)
        # d|q| / d d_ij = c / (|q| S) [s' u (Y.q - |q|^2 / c) + s dY^T q], with |q|^2 / c = sum_m q_m^2
        along = (y * q).sum(-1) - q.square().sum(-1)
        g = (ds * along)[..., None] * u + s[..., None] * (dy * q[..., None]).sum(-2)
        weight = 1.0 / len(self.sites) if self.mode == "local" else 1.0
        return value, (weight * factor)[..., None] * g

    def terms(self, x, cell, image, data):
        cutoff, last, mask = data
        sites, neighbours = mask.shape
        d = image(x[:, 1::2] - x[:, ::2]).reshape(len(x), sites, neighbours, 3)
        if self.mode == "local":
            value, g = self._order(d, mask, (cutoff, last), lambda v: v.sum(2), lambda v: v[:, :, None])
        else:
            value, g = self._order(d, mask, (cutoff, last), lambda v: v.sum((1, 2)), lambda v: v[:, None, None])
        total = value.mean(1) if self.mode == "local" else value
        g = g.reshape(len(x), sites * neighbours, 3)
        d = d.reshape(len(x), sites * neighbours, 3)
        return total, torch.stack((-g, g), 2).reshape_as(x), _strain(d, g)


class _Bonds(_Batch):
    """A :class:`Steinhardt` on the CPU: the pairs inside the cutoff alone, from a neighbour search at every call."""

    def __init__(self, cv, offsets, cells, pbc):
        sites, neighbours = cv._groups()
        ids = sorted({*sites, *neighbours})
        super().__init__(cv, offsets, cells, pbc, ids)
        self.cells, self.all_pairs = cells.clone(), None
        self.switch = _rational_range(cv.r0, cv.d0, cv.n, cv.m, cv.cutoff)
        self.periodic = torch.from_numpy(self.pbc if cv.mic else np.zeros_like(self.pbc))
        n = self.n_systems
        self.atoms = torch.from_numpy((self.offsets[:-1, None] + self.ids).ravel())
        self.system = torch.arange(n).repeat_interleave(len(ids))
        # the environment that each atom's bonds count towards, or -1, and whether it is a neighbour
        self.rows = n * len(sites) if cv.mode == "local" else n
        row = np.full((n, len(ids)), -1)
        row[:, np.searchsorted(ids, sites)] = np.arange(self.rows).reshape(n, -1)
        self.row = torch.from_numpy(row.ravel())
        self.neighbour = torch.from_numpy(np.tile(np.isin(ids, neighbours), n))

    def __call__(self, pos, cells):
        from .neighbors import batched_neighbor_list

        self.check(pos, cells)
        x, cutoff = pos[self.atoms], self.switch[0]
        # a structure that blew up (the MD driver's limit) has no neighbour list: it gets NaN and the others go on
        lost = ~torch.isfinite(cells).flatten(1).all(1)
        lost[self.system[~(x.abs().amax(1) <= 1e7)]] = True
        lattice = torch.where(lost[:, None, None], self.cells, cells).double()
        if _periodic_width(lattice, self.periodic) < 2 * cutoff:
            # a barostat shrank a cell since bind: a pair can now have two images in reach, and one counts
            self.all_pairs = self.all_pairs or _Bound(self.cv, self.offsets, self.cells, self.pbc)
            return self.all_pairs(pos, cells)
        there = ~lost[self.system]
        x, atoms, system, row, neighbour = (v[there] for v in (x, self.atoms, self.system, self.row, self.neighbour))
        i, j, system, shift = batched_neighbor_list(x.double(), lattice, self.periodic, cutoff, system, self.n_systems)
        i, j = i.long(), j.long()
        keep = (row[i] >= 0) & neighbour[j]
        i, j, system, shift = i[keep], j[keep], system[keep], shift[keep]
        d = ((x[j] - x[i]).double() + (shift[:, None] @ lattice[system])[:, 0]).to(pos.dtype)
        row = row[i]
        value, g = self.cv._order(d, torch.ones_like(row, dtype=torch.bool), self.switch,
                                  lambda v: v.new_zeros(self.rows, *v.shape[1:]).index_add_(0, row, v),
                                  lambda v: v[row])
        value = value.reshape(self.n_systems, -1).mean(1)
        gradient = torch.zeros_like(pos).index_add_(0, atoms[j], g).index_add_(0, atoms[i], -g)
        strain = pos.new_zeros(self.n_systems, 3, 3).index_add_(0, system, d[:, :, None] * g[:, None])
        value[lost], strain[lost], gradient[self.atoms[~there]] = np.nan, np.nan, np.nan
        return value, gradient, strain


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
        Steinhardt,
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
