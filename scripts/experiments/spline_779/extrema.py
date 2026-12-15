"""Storage-only bounds on each full interval. See qualification.md for derivation and costs."""

import argparse
import json
from pathlib import Path

import numpy as np


def maxima(c, d):
    """Maxima of |c t²+d t³| and |2c t+3d t²| on [0,1], before a rounding margin."""
    c, d = np.broadcast_arrays(np.asarray(c, dtype=np.float64), np.asarray(d, dtype=np.float64))
    v = abs(c + d)
    g = abs(2 * c + 3 * d)
    # The nonzero stationary point of the cubic and the vertex of its derivative.
    opposite = (c * d < 0)
    use = opposite & (abs(c) <= 3 * abs(d))
    r = np.divide(abs(c), 3 * abs(d), out=np.zeros_like(v), where=use)
    g = np.maximum(g, abs(c) * r)
    v = np.maximum(v, np.where(2 * abs(c) <= 3 * abs(d), (4 / 3) * abs(c) * r**2, 0.))
    return v, g


def midway(a, b, c, d):
    """Bernstein convex hull on the two half intervals plus exact derivative extrema."""
    left = a - .5*b + .25*c - .125*d
    right = a + .5*b + .25*c + .125*d
    dl = b - c + .75*d
    dr = b + c + .75*d
    m = np.maximum(abs(left), abs(right))
    for x in (left + dl/6, a - b/6, a, a + b/6, right - dr/6):
        m = np.maximum(m, abs(x))
    vertex = (d != 0) & (2 * abs(c) <= 3 * abs(d))
    correction = np.divide(c*c, 3*d, out=np.zeros_like(m), where=vertex)
    g = np.maximum(np.maximum(abs(dl), abs(dr)), abs(b - correction))
    return m, g, left, right, dl, dr


def half_errors(pair):
    """One power-of-two scale per contiguous group of (C,D) pairs."""
    _, exponent = np.frexp(abs(pair).max(axis=(-1, -2), keepdims=True))
    shift = np.clip(15 - exponent, -100, 125)
    halves = np.ldexp(pair, shift).astype(np.float16)
    if not np.isfinite(halves).all():
        raise ValueError("half overflow")
    delta = np.ldexp(halves.astype(np.float64), -shift) - pair
    return delta, int(((halves == 0) & (pair != 0)).sum()), int(((halves != 0) & (abs(halves) < 2.**-14)).sum())


def audit(path, tolerance=1.e-7, width=32):
    if not 0 < tolerance < np.inf or width not in (1, 4, 8, 16, 32):
        raise ValueError("expected positive finite tolerance and a supported group width")
    inv = np.fromfile(path, dtype=np.float64)
    starts = np.fromfile(path.with_suffix(".start"), dtype=np.uint8)
    if (not len(inv) or starts.shape != inv.shape or starts[0] != 1 or np.any(starts > 1)
            or not np.all(np.isfinite(inv)) or np.min(inv) <= 0):
        raise ValueError("invalid interval metadata")
    n = len(inv)
    src = np.memmap(path.with_suffix(".raw"), mode="r", dtype=np.float32).reshape(n, -1, 4)
    mid = np.memmap(path.with_suffix(".packed"), mode="r", dtype=np.float32).reshape(n, -1)
    cols = src.shape[1]
    if mid.shape[1] != 32 * ((3*cols + 32) // 32) or cols < width:
        raise ValueError("invalid coefficient layout")
    full = cols // width * width
    eligible = eligible_rows = would_mix = ok_columns = zeroed = subnormal = 0
    max_mid_value = max_mid_grad = max_jump = max_grad_jump = 0.
    max_guard_jump = max_guard_grad_jump = 0.
    prev = None
    # Slack relative to the summed input magnitudes, never to a cancelled result.
    eps = 64 * np.finfo(float).eps
    for first in range(0, n, 128):
        stop = min(n, first + 128)
        sl = slice(first, stop)
        h_inv = inv[sl, None]
        a, b, c, d = src[sl].astype(np.float64).transpose(2, 0, 1)
        ab = mid[sl, :2*cols].reshape(-1, cols, 2).astype(np.float64)
        cd = mid[sl, 2*cols:3*cols].view(np.float16).reshape(-1, cols, 2).astype(np.float64)
        scale = mid[sl, 3*cols].astype(np.float64)[:, None]
        if not np.all(np.frexp(scale)[0] == .5):
            raise ValueError("non-power-of-two scale")
        da = ab[..., 0] - (a + .5*b + .25*c + .125*d)
        db = ab[..., 1] - (b + c + .75*d)
        dc = cd[..., 0] * scale - (c + 1.5*d)
        dd = cd[..., 1] * scale - d
        v, g, left, right, dl, dr = midway(da, db, dc, dd)
        margin = eps * (abs(a)+abs(b)+abs(c)+abs(d)+abs(da)+abs(db)+abs(dc)+abs(dd))
        v += margin
        g = (g + margin) * h_inv
        if not np.isfinite(v).all() or not np.isfinite(g).all():
            raise ValueError("nonfinite table")
        max_mid_value = max(max_mid_value, float(v.max()))
        max_mid_grad = max(max_mid_grad, float(g.max()))
        eligible_rows += int(np.all(np.maximum(v, .1*g) <= tolerance, axis=1).sum())
        dl *= h_inv
        dr *= h_inv
        # Skip changes of element pair. Retain boundaries where physical h changes.
        join = starts[first+1:stop] == 0
        if np.any(join):
            max_jump = max(max_jump, float(abs(left[1:] - right[:-1])[join].max()))
            max_grad_jump = max(max_grad_jump, float(abs(dl[1:] - dr[:-1])[join].max()))
        if prev is not None and not starts[first]:
            max_jump = max(max_jump, float(abs(left[0]-prev[0]).max()))
            max_grad_jump = max(max_grad_jump, float(abs(dl[0]-prev[1]).max()))
        prev = right[-1].copy(), dr[-1].copy()

        # Left-endpoint scheme. A and B are unchanged, even in compact groups.
        pairs = np.stack((c[:, :full], d[:, :full]), axis=-1).reshape(-1, width, 2)
        delta, nz, ns = half_errors(pairs)
        zeroed += nz
        subnormal += ns
        dc, dd = delta.reshape(len(a), full, 2).transpose(2, 0, 1)
        v, g = maxima(dc, dd)
        margin = eps * (abs(dc) + abs(dd))
        keep = np.maximum(v + margin, .1 * h_inv * (g + margin)) <= tolerance
        ok_columns += int(keep.sum())
        keep = keep.reshape(len(a), -1, width).all(axis=2)
        eligible += int(keep.sum())
        would_mix += int((keep.any(axis=1) & ~keep.all(axis=1)).sum())
        # A compact group's slope and value deltas vanish at its own left endpoint.
        # At the next knot only the preceding group contributes an extra jump.
        edge = np.repeat(keep, width, axis=1)
        edge[:-1] &= join[:, None]
        if stop == n or starts[stop]:
            edge[-1] = False
        if np.any(edge):
            max_guard_jump = max(max_guard_jump, float(abs(dc + dd)[edge].max()))
            max_guard_grad_jump = max(max_guard_grad_jump, float((abs(2*dc+3*dd)*h_inv)[edge].max()))
    groups = n * (cols // width)
    # Original and compact payloads are logical, excluding fp32 pitch padding.
    stored = src.nbytes + 4*groups - eligible*(4*width - 4)
    return dict(table=path.stem, rows=n, columns=cols, budget=tolerance, group_width=width,
                tables=int(starts.sum()), midpoint_rows=eligible_rows, midpoint_value=max_mid_value,
                midpoint_derivative=max_mid_grad, midpoint_jump=max_jump, midpoint_slope_jump=max_grad_jump,
                groups=groups, passing=eligible, passing_columns=ok_columns, mixed_rows=would_mix,
                original_bytes=src.nbytes, compact_bytes=mid.nbytes, guarded_bytes=stored,
                zeroed=zeroed, subnormal=subnormal, guarded_jump=max_guard_jump,
                guarded_slope_jump=max_guard_grad_jump)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--tolerance", type=float, default=1.e-7)
    cli.add_argument("--width", type=int, default=32)
    args = cli.parse_args()
    files = sorted(args.folder.glob("*.inv"))
    if not files:
        cli.error("no table dumps")
    for f in files:
        print(json.dumps(audit(f, args.tolerance, args.width), allow_nan=False), flush=True)
