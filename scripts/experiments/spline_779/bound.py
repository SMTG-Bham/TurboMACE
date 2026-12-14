"""Interval-wise coefficient bounds for CUDA midpoint splines. No model libraries required."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(file, tolerance):
    inv = np.fromfile(file, dtype=np.float64)
    assert np.all(np.isfinite(inv)) and np.all(inv > 0)
    rows = len(inv)
    coef = np.memmap(file.with_suffix('.raw'), mode='r', dtype=np.float32).reshape(rows, -1, 4)
    buf = np.memmap(file.with_suffix('.packed'), mode='r', dtype=np.float32).reshape(rows, -1)
    cols = coef.shape[1]
    assert buf.shape[1] == 32 * ((3 * cols + 32) // 32)
    # The original polynomial is about t=0. All deltas are about s=t-1/2.
    peak_value = peak_derivative = jump = slope_jump = 0.
    weight = np.empty(rows)
    underflow = subnormal = blocks = compact_blocks = compact_columns = 0
    last = None
    for i in range(0, rows, 512):
        sl = slice(i, i + 512)
        a, b, c, d = coef[sl].astype(np.float64).transpose(2, 0, 1)
        ab = buf[sl, :2 * cols].reshape(-1, cols, 2).astype(np.float64)
        cd = buf[sl, 2 * cols:3 * cols].view(np.float16).reshape(-1, cols, 2)
        scale = buf[sl, 3 * cols].astype(np.float64)[:, None]
        assert np.all(np.frexp(scale)[0] == .5)
        c0 = c + 1.5 * d
        underflow += int(np.count_nonzero((cd == 0) & (np.stack((c0, d), axis=2) != 0)))
        subnormal += int(np.count_nonzero((cd != 0) & (abs(cd) < 2.**-14)))
        da = ab[..., 0] - (a + .5*b + .25*c + .125*d)
        db = ab[..., 1] - (b + c + .75*d)
        dc = cd[..., 0] * scale - c0
        dd = cd[..., 1] * scale - d
        ih = inv[sl, None]
        value = abs(da) + .5*abs(db) + .25*abs(dc) + .125*abs(dd)
        derivative = (abs(db) + abs(dc) + .75*abs(dd)) * ih
        weight[sl] = np.maximum(value, .1*derivative).max(axis=1)
        # Independent upper bound for a second layout. Retain A and B unchanged,
        # scale (C,D) per warp-size block and use a full block if any column fails.
        n = cols - cols % 32
        if n:
            pairs = np.stack((c[:, :n], d[:, :n]), axis=-1).reshape(-1, 32, 2)
            _, exp = np.frexp(abs(pairs).max(axis=(1, 2), keepdims=True))
            sh = np.clip(15-exp, -100, 125)
            rounded = np.ldexp(np.ldexp(pairs, sh).astype(np.float32).astype(np.float16).astype(np.float64), -sh)
            diff = abs(rounded - pairs).reshape(len(a), n, 2)
            ok = np.maximum(diff.sum(axis=2), .1*ih*(2*diff[..., 0]+3*diff[..., 1])) <= tolerance
            eligible_blocks = np.all(ok.reshape(-1, 32), axis=1)
            blocks += len(eligible_blocks)
            compact_blocks += int(eligible_blocks.sum())
            compact_columns += int(ok.sum())
        peak_value = max(peak_value, float(value.max()))
        peak_derivative = max(peak_derivative, float(derivative.max()))
        # Compare the added error at the right endpoint to that at the next left endpoint.
        # Table boundaries can also lie between adjacent rows, so use the result as an upper bound.
        left = da - .5*db + .25*dc - .125*dd
        right = da + .5*db + .25*dc + .125*dd
        dl = (db - dc + .75*dd) * ih
        dr = (db + dc + .75*dd) * ih
        if last is not None:
            jump = max(jump, float(np.max(abs(left[0]-last[0]))))
            slope_jump = max(slope_jump, float(np.max(abs(dl[0]-last[1]))))
        if len(left) > 1:
            jump = max(jump, float(np.max(abs(left[1:]-right[:-1]))))
            slope_jump = max(slope_jump, float(np.max(abs(dl[1:]-dr[:-1]))))
        last = right[-1], dr[-1]
    assert np.all(np.isfinite(weight))
    eligible = int(np.count_nonzero(weight <= tolerance))
    # A hypothetical compact-only replacement with a row index for every row.
    guarded = eligible * buf.strides[0] + (rows - eligible) * coef.strides[0] + 4*rows
    return dict(table=file.stem, rows=rows, cols=cols, float_bytes=coef.nbytes, packed_bytes=buf.nbytes,
                allocated_bytes=coef.nbytes + buf.nbytes, budget=tolerance, eligible=eligible,
                guarded_bytes=guarded, compact_columns=compact_columns, blocks=blocks,
                compact_blocks=compact_blocks, block_bytes=coef.nbytes + blocks*4 - compact_blocks*(4*32-4), max_value_bound=peak_value, max_derivative_bound=peak_derivative,
                adjacent_value=jump, adjacent_derivative=slope_jump, zeroed=underflow, subnormal=subnormal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--tolerance', type=float, default=1e-7, help='Additional coefficient budget')
    args = parser.parse_args()
    files = sorted(args.folder.glob('*.inv'))
    if not files:
        parser.error('no table dumps')
    for file in files:
        print(json.dumps(audit(file, args.tolerance)), flush=True)
