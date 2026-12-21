"""Optional CUDA OPES reductions. One program per depositing walker or kernel."""

import triton
import triton.language as tl


@triton.jit
def _wrap(dx, period):
    return tl.where(
        period > 0, dx - tl.floor(dx / tl.maximum(period, 1.0) + 0.5) * period, dx
    )


@triton.jit
def _merge(
    Data,
    Count,
    Periods,
    X,
    W,
    H,
    Due,
    Threshold,
    Out,
    N: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
):
    walker = tl.program_id(0)
    i = tl.arange(0, B)
    j = tl.arange(0, P)
    stride: tl.constexpr = 4 * D + 5
    # Each row holds the original record followed by the merged kernel
    # and the deposition number which retired that version (zero if live).
    base = Data + (walker * N + i) * stride + (2 * D + 3)
    n = tl.load(Count + walker)
    due = tl.load(Due + walker)
    death = tl.load(base + 2 * D + 1, i < N, 0.0)
    death = tl.where(due & (death > n), 0.0, death)
    live = (i < n) & (death == 0)
    mask = live[:, None] & (j[None, :] < D)
    c = tl.load(base[:, None] + j[None, :], mask, 0.0)
    sigma = tl.load(base[:, None] + D + j[None, :], mask, 1.0)
    weight = tl.load(base + 2 * D, live, 0.0)
    period = tl.load(Periods + j, j < D, 0.0)
    x = tl.load(X + walker * D + j, j < D, 0.0)
    w = tl.load(W + walker * D + j, j < D, 1.0)
    h = tl.load(H + walker)
    limit = tl.load(Threshold)
    searching = due
    while searching:
        dx = _wrap(x[None, :] - c, period[None, :])
        z = dx / sigma
        dist = tl.where(live, tl.sum(z * z, 1), float("inf"))
        best = tl.min(dist, 0)
        searching = best < limit
        if searching:
            # Resolve equal distances in chronological order.
            k = tl.min(tl.where(dist == best, i, B), 0)
            hit = i == k
            live = live & ~hit
            death = tl.where(hit, n + 1.0, death)
            added = tl.sum(tl.where(hit, weight, 0.0), 0)
            shift = tl.sum(tl.where(hit[:, None], dx, 0.0), 0)
            var = tl.sum(tl.where(hit[:, None], sigma * sigma, 0.0), 0)
            h = h + added
            r = added / h
            w = tl.sqrt((1.0 - r) * w * w + r * var + r * (1.0 - r) * shift * shift)
            x = _wrap(x - r * shift, period)
    tl.store(base + 2 * D + 1, death, i < N)
    out = Out + walker * (2 * D + 1)
    tl.store(out + j, x, j < D)
    tl.store(out + D + j, w, j < D)
    tl.store(out + 2 * D, h)


@triton.jit
def _pairs(
    Data,
    Active,
    Periods,
    Tail,
    Result,
    N: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    walker = tl.program_id(1)
    k = tl.program_id(0)
    if tl.load(Active + walker * N + k):
        stride: tl.constexpr = 4 * D + 5
        base = Data + walker * N * stride + (2 * D + 3)
        acc = tl.full((B,), 0.0, tl.float64)
        tail = tl.load(Tail)
        for start in range(0, N, B):
            i = start + tl.arange(0, B)
            live = tl.load(Active + walker * N + i, i < N, False)
            r = tl.full((B,), 0.0, tl.float64)
            for j in tl.static_range(D):
                x = tl.load(base + k * stride + j)
                dx = x - tl.load(base + i * stride + j, live, 0.0)
                w = tl.load(base + i * stride + D + j, live, 1.0)
                z = _wrap(dx, tl.load(Periods + j)) / w
                r += z * z
            h = tl.load(base + i * stride + 2 * D, live, 0.0)
            acc += h * tl.maximum(tl.exp(-0.5 * r) - tail, 0.0)
        tl.store(Result + walker * N + k, tl.sum(acc, 0))
    else:
        tl.store(Result + walker * N + k, 0.0)


class Compression:
    def __init__(self, spec, ref):
        import math

        self.periods = ref.new_tensor(
            [2 * math.pi if cv.periodic else 0.0 for cv in spec.cvs]
        )
        self.threshold = ref.new_tensor(spec.compression**2)
        self.tail = ref.new_tensor(math.exp(-spec.cut))

    def merge(self, data, count, x, w, h, due):
        s, n, _ = data.shape
        d = x.shape[1]
        out = data.new_empty((s, 2 * d + 1))
        _merge[(s,)](
            data,
            count,
            self.periods,
            x.contiguous(),
            w.contiguous(),
            h.contiguous(),
            due.contiguous(),
            self.threshold,
            out,
            n,
            d,
            triton.next_power_of_2(n),
            triton.next_power_of_2(d),
            enable_fp_fusion=False,
        )
        return out[:, :d], out[:, d : 2 * d], out[:, -1]

    def pairs(self, data, active):
        s, n = active.shape
        out = data.new_empty((s, n))
        _pairs[(n, s)](
            data,
            active,
            self.periods,
            self.tail,
            out,
            n,
            self.periods.numel(),
            min(256, triton.next_power_of_2(n)),
            enable_fp_fusion=False,
        )
        return out.sum(1)
