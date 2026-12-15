"""Benchmark coefficient access and decoding in isolation. Requires the matching decode.cu."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from extrema import maxima


def pack(path):
    inv = np.fromfile(path, dtype=np.float64)
    if not len(inv) or not np.all(np.isfinite(inv)) or np.min(inv) <= 0:
        raise ValueError("invalid inverse steps")
    raw = np.memmap(path.with_suffix(".raw"), dtype=np.float32, mode="r").reshape(len(inv), -1, 4)
    width = raw.shape[1] // 32 * 32
    if not width or len(raw) * width >= 2**30:
        raise ValueError("unsupported table")
    src = np.ascontiguousarray(raw[:, :width], dtype=np.float32).copy()
    ab = src[..., :2].copy()
    groups = width // 32
    metadata = np.empty((len(raw), groups, 3), dtype=np.uint32)
    packed = []
    restored = np.empty_like(ab)
    offset = 0
    for begin in range(0, len(raw), 128):
        sl = slice(begin, begin + 128)
        curve = src[sl, :, 2:].reshape(-1, 32, 2)
        if not np.all(np.isfinite(curve)):
            raise ValueError("nonfinite input")
        _, exp = np.frexp(abs(curve).max(axis=(1, 2), keepdims=True))
        shift = np.clip(15 - exp, -100, 125)
        halves = np.ldexp(curve, shift).astype(np.float16)
        approx = np.ldexp(halves.astype(np.float32), -shift)
        c, d = (approx.astype(np.float64) - curve).transpose(2, 0, 1)
        v, g = maxima(c, d)
        margin = 64 * np.finfo(float).eps * (abs(c) + abs(d))
        ih = np.repeat(inv[sl], groups)[:, None]
        ok = np.maximum(v + margin, .1 * ih * (g + margin)) <= 1.e-7
        restored[sl] = np.where(ok[..., None], approx, curve).reshape(-1, width, 2)
        desc = metadata[sl].reshape(-1, 3)
        desc[:, 0] = np.packbits(ok, axis=1, bitorder="little").view("<u4").ravel()
        lengths = 64 - ok.sum(axis=1)
        desc[:, 1] = offset + np.cumsum(lengths) - lengths
        desc[:, 2] = np.ldexp(np.ones(len(curve), dtype=np.float32), -shift.ravel()).view(np.uint32)
        data = curve.copy().view(np.uint32)
        data[..., 0][ok] = halves.view(np.uint32)[..., 0][ok]
        keep = np.ones_like(data, dtype=bool)
        keep[..., 1] = ~ok
        packed.append(data[keep])
        offset += len(packed[-1])
    return src, ab, metadata, np.concatenate(packed), restored, raw.nbytes - src.nbytes


def measure(path, launch):
    start = perf_counter()
    src, ab, meta, cd, restored, tail = pack(path)
    prepare_ms = (perf_counter() - start) * 1000
    rows, width = src.shape[:2]
    tensors = [torch.from_numpy(x).cuda() for x in (src, ab, meta, cd)]
    output = torch.empty((max(rows, 32768), width, 2), device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    pointers = [x.data_ptr() for x in tensors] + [output.data_ptr(), stream]

    def call(mode):
        err = launch(mode, (rows if mode == 2 else 32768) * width, rows, width // 32, *pointers)
        if err:
            raise RuntimeError(f"CUDA launch failed with code {err}")

    call(2)
    np.testing.assert_array_equal(output[:rows].cpu().numpy(), restored)
    times = [[], []]
    for mode in (0, 1, 1, 0):
        for _ in range(30):
            call(mode)
        markers = [torch.cuda.Event(enable_timing=True) for _ in range(41)]
        markers[0].record()
        for event in markers[1:]:
            call(mode)
            event.record()
        markers[-1].synchronize()
        times[mode].append(float(np.median([a.elapsed_time(b) for a, b in zip(markers, markers[1:])])))
    mask = meta[..., 0]
    print(json.dumps(dict(table=path.stem, full_bytes=src.nbytes+tail,
                          guarded_bytes=ab.nbytes+cd.nbytes+meta.nbytes+tail,
                          passing_columns=(src.nbytes//2-cd.nbytes)//4,
                          uniform_fp32=int((mask == 0).sum()), uniform_half=int((mask == 0xffffffff).sum()),
                          mixed_warps=int(((mask != 0) & (mask != 0xffffffff)).sum()), groups=mask.size,
                          cpu_pack_ms=prepare_ms, ms=times)), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    fn = ct.CDLL(str(args.library.resolve())).launch
    fn.restype = ct.c_int
    fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
    files = sorted(args.folder.glob("*.inv"))
    if not files:
        cli.error("no table dumps")
    for f in files:
        measure(f, fn)
