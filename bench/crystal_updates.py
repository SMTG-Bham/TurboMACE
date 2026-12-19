"""Compare fixed-background CUDA updates with a full resident graph."""
import argparse
import json
import time

import numpy as np
import torch

from bench.crystal_auto import crystal
from bench.suite import _peak_rss_bytes
from turbomace.neighbors import build_graph


def run(tm, atoms, active, label):
    limit = .16
    x = atoms.positions.copy()
    start = time.perf_counter()
    g, *_ = build_graph([atoms], tm.r_max + 2 * limit + 1.e-9, tm.species_of)
    dg = tm.device_graph(g, repeated=False)
    dg.positions = x
    torch.cuda.synchronize()
    upload = 1.e3 * (time.perf_counter() - start)

    def full(y):
        x[active] = y
        return tm.compute_graph(dg)

    full(x[active])
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    local = tm.prepare_local_updates(atoms, active, max_displacement=limit)
    torch.cuda.synchronize()
    setup = 1.e3 * (time.perf_counter() - start)
    rng = np.random.default_rng(987)
    frames = atoms.positions[active] + rng.uniform(-.08, .08, (10, len(active), 3))
    errors = np.zeros(3)
    for frame in [*frames, atoms.positions[active]]:
        ref, got = full(frame), local(frame)
        diff = [np.max(abs(got[k] - ref[k])) / s for k, s in (
            ("energy", len(atoms)), ("forces", 1), ("dE_dstrain", atoms.get_volume()))]
        errors = np.maximum(errors, diff)
    if not np.isfinite(errors).all() or errors.max() > (1.e-10 if tm.precision == "fp64" else 2.e-5):
        raise AssertionError(errors)
    blocks = {"full": [], "local": []}
    for fn in (full, local, local, full):
        for i in range(30):
            fn(frames[i % 10])
        raw = []
        for i in range(40):
            start = time.perf_counter_ns()
            fn(frames[i % 10])
            raw.append((time.perf_counter_ns() - start) / 1e3)
        blocks["full" if fn is full else "local"].append(float(np.median(raw)))
    print(json.dumps(dict(n=len(atoms), kind=label, count=len(active), precision=tm.precision, full_ms=upload,
                          local_ms=setup, errors=errors.tolist(), blocks=blocks, rss=_peak_rss_bytes(),
                          peak=torch.cuda.max_memory_allocated()), allow_nan=False), flush=True)


if __name__ == "__main__":
    import turbomace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=["fp64", "fp32", "mixed"], default="fp64")
    args = parser.parse_args()
    model = turbomace.load(args.model, device="cuda", precision=args.precision)
    for name in ("si", "bto"):
        reference = crystal(name) * 16
        run(model, reference, [0], "single")
        run(model, reference, np.arange(8), "cluster")
        run(model, reference, np.random.default_rng(987).choice(len(reference), 8, replace=False), "scattered")
        reference.rattle(.03, seed=0)
        run(model, reference, [0], "rattled")
