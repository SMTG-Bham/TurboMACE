"""OPES with a versioned kernel history. A merge retires, never overwrites, its inputs."""

import math

import numpy as np
import torch

from .sampling import Hills, SamplingBias


class Kernels(Hills):
    def __init__(self, spec, b):
        super().__init__(spec, b)
        self.cuda_compression = None
        if (
            spec.compression
            and b.pos.is_cuda
            and torch.version.hip is None
            and spec.capacity <= 16384
            and len(spec.cvs) <= 4
            and torch.cuda.get_device_capability(b.pos.device)[0] >= 8
        ):
            try:
                from ._opes_cuda import Compression
            except ImportError:
                return
            self.cuda_compression = Compression(spec, b.pos)

    def active(self, state):
        count = state["count"][:, None]
        death = self.data[:, :, -1]
        return (self.slots < count) & ((death == 0) | (death > count))

    def parts(self):
        d = len(self.spec.cvs)
        rows = self.data[:, :, len(self.spec.columns) :]
        return rows[:, :, :d], rows[:, :, d : 2 * d].clamp_min(1e-100), rows[:, :, -2]

    def density(self, x, state):
        c, w, h = self.parts()
        dx = self.displacement(x[:, :, None] - c[:, None])
        z = dx / w[:, None]
        r = 0.5 * z.square().sum(-1)
        mask = self.active(state)[:, None] & (r < self.spec.cut)
        g = torch.where(mask, h[:, None] * torch.exp(-r), 0.0)
        value = torch.where(mask, g - h[:, None] * math.exp(-self.spec.cut), 0.0).sum(
            -1
        )
        return value, -(g[..., None] * z / w[:, None]).sum(-2)

    def norm(self, state):
        return 1 + state["count"] if self.spec.explore else state["weights"]

    def potential(self, x, state, step):
        p, dp = self.density(x, state)
        s = self.spec
        scale = (self.norm(state) * state["opes.zed"])[:, None]
        a = s.kt * s.factor
        return a * torch.log(p / scale + s.eps), a * dp / (p + scale * s.eps)[..., None]

    def compress(self, state, x, w, h, due):
        if self.cuda_compression is not None:
            return self.cuda_compression.merge(self.data, state["count"], x, w, h, due)
        s = self.spec
        c, width, height = self.parts()
        active = self.active(state)
        death = self.data[:, :, -1]
        count = state["count"]
        # An abandoned chunk can leave future retirements. Clear before branching.
        death.masked_fill_(due[:, None] & (death > count[:, None]), 0.0)
        if s.compression:
            for _ in range(s.capacity):
                delta = self.displacement(x[:, None] - c)
                dist = (delta / width).square().sum(-1).masked_fill(~active, torch.inf)
                nearest, idx = dist.min(1)
                merge = due & (nearest < s.compression**2)
                if not x.is_cuda and not merge.any():
                    break
                selected = (self.slots == idx[:, None]) & merge[:, None]
                active = active & ~selected
                death.copy_(torch.where(selected, count[:, None] + 1, death))
                added = torch.where(selected, height, 0.0).sum(1)
                r = (added / (h + added).clamp_min(1e-300))[:, None]
                shift = torch.where(selected[..., None], delta, 0.0).sum(1)
                var = torch.where(selected[..., None], width.square(), 0.0).sum(1)
                w = (
                    (1 - r) * w.square() + r * var + r * (1 - r) * shift.square()
                ).sqrt()
                x = self.displacement(x - r * shift)
                h = h + added
        return x, w, h

    def append(self, state, row, due):
        if not self.spec.compression:
            # Ordered pairs added by a new kernel: old -> new, new -> old, and self.
            d = len(self.spec.cvs)
            x = row[:, 1 : 1 + d]
            width = row[:, 1 + d : 1 + 2 * d]
            amp = row[:, 1 + 2 * d]
            old = self.density(x[:, None], state)[0][:, 0]
            delta = self.displacement(self.parts()[0] - x[:, None])
            half = 0.5 * (delta / width[:, None]).square().sum(-1)
            tail = math.exp(-self.spec.cut)
            new = torch.where(
                self.active(state) & (half < self.spec.cut),
                torch.exp(-half) - tail,
                0.0,
            ).sum(1)
            increment = old + amp * (new + 1 - tail)
            state["pair_sum"].add_(torch.where(due, increment, 0.0))
        super().append(state, row, due)

    def commit(self):
        state, step, x, v, valid = self.pending
        s = self.spec
        due = self.due(step, state) & valid
        sigma = self.width.expand_as(x)
        base = sigma
        if s.adaptive:
            n = state["samples"].add_(1)
            mean = state["mean"]
            delta = self.displacement(x - mean)
            mean.add_(delta / n.clamp_max(s.adaptive)[:, None])
            m2 = state["m2"]
            m2.add_(delta * self.displacement(x - mean))
            due = due & (n >= s.adaptive)
            first = due & (state["count"] == 0)
            m2.mul_(torch.where(first, s.gamma, 1.0)[:, None])
            sigma = (
                (m2 / n[:, None] / (1 if s.explore else s.gamma)).clamp_min(0).sqrt()
            )
            base = state["base"]
            base.copy_(torch.where(first[:, None], sigma.clamp_min(s.minimum), base))
        if self.skip_deposit or (isinstance(step, int) and step % s.pace):
            return
        logw = v / s.kt
        weight = logw.exp()
        total = state["weights"]
        squares = state["squares"]
        counter = state["count"] + 1
        for take, (w,) in self.contributions(due, weight):
            total.add_(torch.where(take, w, 0.0))
            squares.add_(torch.where(take, w.square(), 0.0))
            counter.add_(take)
        neff = (1 + total).square() / (1 + squares)
        size = counter if s.explore else neff
        d = x.shape[1]
        if not s.fixed:
            sigma = sigma * (size[:, None] * ((d + 2) / 4)) ** (-1 / (4 + d))
        sigma = sigma.clamp_min(s.minimum)
        height = (base / sigma).prod(1)
        if not s.explore:
            height = height * weight
        for take, (cx, sw, h, lw) in self.contributions(due, x, sigma, height, logw):
            centre, width, amp = self.compress(state, cx, sw, h, take)
            row = torch.cat(
                [
                    (torch.ones_like(v) * step)[:, None],
                    cx,
                    sw,
                    h[:, None],
                    lw[:, None],
                    centre,
                    width,
                    amp[:, None],
                    torch.zeros_like(v[:, None]),
                ],
                1,
            )
            self.append(state, row, take)
        active = self.active(state)
        count = active.sum(1)
        pairs = state["pair_sum"]
        if self.cuda_compression is not None:
            pairs = self.cuda_compression.pairs(self.data, active)
        elif s.compression:
            centres = self.parts()[0]
            # Merges remove old pairs. Recompute in blocks to avoid subtractive cancellation.
            density = torch.cat(
                [self.density(chunk, state)[0] for chunk in centres.split(64, 1)], 1
            )
            pairs = torch.where(active, density, 0.0).sum(1)
        z = pairs / (self.norm(state) * count.clamp_min(1))
        for key, value in (
            ("nker", count),
            ("zed", z),
            ("neff", neff),
            ("rct", s.kt * torch.log(total / counter)),
        ):
            old = state["opes." + key]
            old.copy_(torch.where(due, value, old))


class OPES(SamplingBias):
    """OPES_METAD or OPES_METAD_EXPLORE (explore=True). Barrier in eV."""

    binding = Kernels
    label = "opes"
    grid = None

    def __init__(
        self,
        cv,
        sigma,
        temperature,
        biasfactor,
        barrier,
        pace,
        *,
        explore=False,
        compression=0.0,
        adaptive=0,
        minimum=1e-6,
        fixed=False,
        capacity=128,
        kernels=None,
        walkers=None,
        colvar=None,
    ):
        super().__init__(temperature, pace, capacity, colvar, kernels, walkers)
        self.cvs = tuple(cv) if isinstance(cv, (list, tuple)) else (cv,)
        d = len(self.cvs)
        self.sigma = tuple(
            np.atleast_1d(sigma).astype(float)
            * (math.sqrt(biasfactor) if explore else 1)
        )
        if (
            not d
            or len(self.sigma) != d
            or min(self.sigma) <= 0
            or biasfactor <= 1
            or barrier <= 0
            or compression < 0
            or minimum <= 0
            or not isinstance(adaptive, int)
            or adaptive < 0
            or not np.isfinite(
                [*self.sigma, biasfactor, barrier, compression, minimum]
            ).all()
        ):
            raise ValueError("invalid OPES parameters")
        self.gamma, self.explore = biasfactor, explore
        self.compression, self.adaptive, self.minimum, self.fixed = (
            compression,
            adaptive,
            minimum,
            fixed,
        )
        self.factor = biasfactor - 1 if explore else 1 - 1 / biasfactor
        self.cut = barrier / self.kt / (1 if explore else self.factor)
        self.eps = math.exp(-barrier / self.kt / self.factor)
        if self.eps == 0 or self.eps**self.factor == 0:
            raise ValueError("OPES barrier too large for fp64")
        self.names = ["cv" if d == 1 else f"cv{i}" for i in range(d)]
        self.fields = self.names + [
            "opes." + key for key in ("bias", "rct", "zed", "neff", "nker")
        ]
        self.columns = [
            "time",
            *self.names,
            *["sigma_" + key for key in self.names],
            "height",
            "logweight",
        ]
        self.hidden = 2 * d + 2
        self.extra = {"pair_sum": (), "weights": (), "squares": (), "last_slope": (d,)}
        if adaptive:
            self.extra.update(samples=(), mean=(d,), m2=(d,), base=(d,))
        self.parameters = (
            [c.to_dict() for c in self.cvs],
            self.sigma,
            biasfactor,
            barrier,
            explore,
            compression,
            adaptive,
            minimum,
            fixed,
        )

    def init_state(self, b):
        state = super().init_state(b)
        for j, it in enumerate(b.items):
            if it.index not in self.rows:
                w = self.eps**self.factor
                state["weights"][j] = w
                state["squares"][j] = w * w
                state["opes.zed"][j] = 1
                state["opes.neff"][j] = (1 + w) ** 2 / (1 + w * w)
                state["opes.rct"][j] = self.kt * math.log(w)
        return state

    def format_records(self, data):
        action = "OPES_METAD_EXPLORE" if self.explore else "OPES_METAD"
        return dict(
            action=action + "_kernels",
            biasfactor=self.gamma,
            epsilon=self.eps,
            kernel_cutoff=math.sqrt(2 * self.cut),
            compression_threshold=self.compression,
        )

    def basin_difference(self, log, a, b):
        """Free energy of basin B minus that of basin A in eV.

        Every row of ``log`` (``MDResult.log`` after equilibration) counts with the weight ``exp(V/kT)`` of its bias
        ``V``. ``a`` and ``b`` select the rows in each basin, as boolean arrays or indices."""
        w = log["opes.bias"] / self.kt
        return self.kt * (np.logaddexp.reduce(w[a]) - np.logaddexp.reduce(w[b]))
