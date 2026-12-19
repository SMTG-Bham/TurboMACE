"""Grid representation of a well-tempered bias on one to three CVs."""

from itertools import product
import math
import numpy as np
import torch
from .sampling import Hills, Metadynamics, TAIL


class GridHills(Hills):
    def __init__(self, spec, b):
        super().__init__(spec, b)
        axes = spec.grid_axes
        self.origin = b.pos.new_tensor([a[0] for a in axes])
        spacing = [a[1] - a[0] for a in axes]
        self.spacing = b.pos.new_tensor(spacing)
        shape = [len(a) for a in axes]

        def indices(data):
            return torch.tensor(data, device=b.pos.device, dtype=torch.long)

        self.shape = indices(shape)
        self.strides = indices([math.prod(shape[i + 1 :]) for i in range(len(axes))])
        self.corners = indices(list(product((0, 1), repeat=len(axes))))
        # A fixed box contains every node inside the Gaussian cutoff. Shift the box
        # at open boundaries so even masked scatter destinations remain distinct.
        size = [
            min(n, 2 * math.ceil(math.sqrt(12.5) * w / h) + 1)
            for n, w, h in zip(shape, spec.sigma, spacing)
        ]
        self.box = indices(size)
        self.offsets = indices(list(product(*(range(n) for n in size))))
        self.table = b.pos.new_zeros((b.S, math.prod(shape), 1 + len(axes)))
        self.restore_grid(
            [
                len(spec.rows[it.index][2]) if it.index in spec.rows else 0
                for it in b.items
            ]
        )

    def restore_grid(self, counts=None):
        # Rare rollback/rebind path. Replay in deposition order, never subtract a
        # rounded increment. The grid stays out of the per-step snapshot ring.
        if counts is None:
            counts = self.batch.comp_state[-1]["count"].long().tolist()
        self.table.zero_()
        n = self.slots.new_tensor(counts)
        for k in range(max(counts, default=0)):
            self.update(self.data[:, k], n > k)

    def lookup(self, indices):
        flat = (indices.remainder(self.shape) * self.strides).sum(-1)
        return flat[..., None].expand(-1, -1, self.table.shape[-1])

    def update(self, row, due):
        x = row[:, 1 : 1 + len(self.spec.cvs)]
        start = ((x - self.origin) / self.spacing).round().long() - self.box // 2
        start = torch.where(
            self.periodic,
            start,
            torch.minimum(start.clamp_min(0), self.shape - self.box),
        )
        nodes = start[:, None] + self.offsets
        d = self.displacement(self.origin + nodes * self.spacing - x[:, None])
        half = 0.5 * (d / self.width).square().sum(-1)
        amp = row[:, -2, None] / (1 - TAIL)
        height = amp * torch.exp(-half)
        inc = torch.cat(
            [
                (height - amp * TAIL)[..., None],
                -height[..., None] * d / self.width.square(),
            ],
            -1,
        )
        idx = self.lookup(nodes)
        old = self.table.gather(1, idx)
        self.table.scatter_(
            1,
            idx,
            torch.where((due[:, None] & (half < 6.25))[..., None], old + inc, old),
        )

    def append(self, state, row, due):
        x = row[:, 1 : 1 + len(self.spec.cvs)]
        coord = (x - self.origin) / self.spacing
        due = due & (self.periodic | ((coord >= 0) & (coord <= self.shape - 1))).all(1)
        super().append(state, row, due)
        self.update(row, due)

    def potential(self, x, state, step):
        # Tensor-product cubic Hermite basis with mixed derivatives set to zero.
        coord = (x[:, 0] - self.origin) / self.spacing
        left = coord.floor().long()
        inside = (self.periodic | ((coord >= 0) & (coord <= self.shape - 1))).all(1)
        left = torch.where(
            self.periodic, left, torch.minimum(left.clamp_min(0), self.shape - 2)
        )
        table = self.table.gather(1, self.lookup(left[:, None] + self.corners))
        sign = 1 - 2 * self.corners
        t = (coord - left)[:, None] * sign + self.corners
        val = (1 - t).square() * (1 + 2 * t)
        deriv = 6 * t * (t - 1) * sign / self.spacing
        tangent = t * (1 - t).square() * sign * self.spacing
        dt = (1 - t) * (1 - 3 * t)
        value = table[:, :, 0] * val.prod(-1)
        slope = []
        for i in range(len(self.spec.cvs)):
            others = [j for j in range(len(self.spec.cvs)) if j != i]
            factor = math.prod(val[:, :, j] for j in others)
            value = value + table[:, :, i + 1] * tangent[:, :, i] * factor
            part = (
                table[:, :, 0] * deriv[:, :, i] + table[:, :, i + 1] * dt[:, :, i]
            ) * factor
            for j in others:
                rest = [k for k in others if k != j]
                part = part + table[:, :, j + 1] * tangent[:, :, j] * deriv[
                    :, :, i
                ] * math.prod(val[:, :, k] for k in rest)
            slope.append(part.sum(1))
        return (
            torch.where(inside, value.sum(1), 0.0)[:, None],
            torch.where(inside[:, None], torch.stack(slope, 1), 0.0)[:, None],
        )

    def commit(self):
        state, step, x, v, valid = self.pending
        if not isinstance(step, int) or step % self.spec.pace == 0:
            super().commit()
            a = self.table[:, :, 0] / (self.spec.kt * (self.spec.gamma - 1))
            c = self.spec.kt * ((a * self.spec.gamma).logsumexp(1) - a.logsumexp(1))
            state["metad.rct"].copy_(
                torch.where(self.due(step, state), c, state["metad.rct"])
            )
        state["metad.rbias"].copy_(v - state["metad.rct"])


class GridMetadynamics(Metadynamics):
    """As Metadynamics with axes=[uniform_axis, ...]. Periodic axes omit the endpoint."""

    binding = GridHills

    def __init__(self, *args, axes, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.grid is not None
            or not 1 <= len(axes) <= 3
            or len(axes) != len(self.cvs)
        ):
            raise ValueError(
                "supply one to three axes matching the CVs instead of grid"
            )
        self.grid_axes = [np.array(a, dtype=float) for a in axes]
        for cv, a in zip(self.cvs, self.grid_axes):
            if (
                a.ndim != 1
                or len(a) < 2
                or not np.isfinite(a).all()
                or a[1] <= a[0]
                or not np.allclose(np.diff(a), a[1] - a[0], rtol=1e-11, atol=1e-14)
            ):
                raise ValueError("grid axes must be increasing and uniformly spaced")
            if cv.periodic and not np.isclose(
                (a[1] - a[0]) * len(a), 2 * np.pi, rtol=1e-11, atol=1e-14
            ):
                raise ValueError("angular grid must span 2 pi with endpoint excluded")
        self.extra["last_slope"] = (len(self.cvs),)
        self.fields.extend(["metad.rct", "metad.rbias"])
        self.parameters = (*self.parameters, [a.tolist() for a in self.grid_axes])
