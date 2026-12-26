"""Cost of a 10,000-pair coordination sum and a 1,000-atom RMSD alongside a resident force/virial call.

``--steinhardt N [N ...]`` instead times the Steinhardt Q6 CV (local and global) on fcc Cu cells of N atoms, every
atom a site, against the model on the same cell, with peak memory (#963)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from bench.pimd import _sync, engine_device_bytes, water_box
from bench.suite import _file_hash, _peak_rss_bytes, _resident_call
from turbomace import cv, load
from turbomace.neighbors import build_graph


SIZES = {4 * reps ** 3: reps for reps in range(2, 9)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steinhardt", type=int, nargs="+", metavar="N",
                        help="fcc Cu cells of these sizes (32, 108, 256, 500, 864, 1372 or 2048 atoms)")
    parser.add_argument("--warmup", type=int, default=5, help="untimed calls per measurement")
    parser.add_argument("--samples", type=int, default=30, help="timed calls per measurement")
    parser.add_argument("--output", type=Path, help="write a Steinhardt report in JSON")
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.samples < 1:
        parser.error("--warmup and --samples must be positive")
    if args.device == "cuda" and (torch.version.hip or not torch.cuda.is_available()):
        parser.error("CUDA is unavailable")
    if args.steinhardt:
        if set(args.steinhardt) - SIZES.keys():
            parser.error(f"--steinhardt needs fcc sizes from {list(SIZES)}")
        return steinhardt(args)
    if args.output:
        parser.error("--output requires --steinhardt")
    tm = load(args.model, device=args.device, precision="fp32")
    at = water_box(334)
    n = len(at)
    x = torch.tensor(at.positions, device=args.device)
    cell = torch.tensor(np.asarray(at.cell)[None], device=args.device)
    coord = cv.Coordination(list(range(100)), list(range(100, 200)), 2.0)
    rmsd = cv.RMSD(
        list(range(1000)),
        (at.positions[:1000] + np.random.default_rng(728).normal(0, 0.1, (1000, 3))).tolist(),
        mic=False,
    )
    graph, cells, pbc = build_graph([at], tm.r_max, tm.species_of)
    graph = tm.device_graph(graph)

    def measure(fun):
        return _measure(fun, args)["median_ms"]

    for name, variable in (("coordination", coord), ("RMSD", rmsd)):
        bound = variable.bind([0, n], cell, at.pbc[None])
        print(name, "eager ms", measure(lambda: bound(x, cell)), flush=True)
        if args.device == "cuda":
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                outputs = bound(x, cell)
            print(name, "replay ms", measure(captured.replay), "value", float(outputs[0][0]), flush=True)
    print(
        "model ms",
        measure(lambda: tm.compute_graph(graph, forces=True, virial=True, cells=cells, pbc=pbc)),
        flush=True,
    )


def _measure(fun, args):
    for _ in range(args.warmup):
        fun()
    _sync(args.device)
    times = []
    for _ in range(args.samples):
        start = time.perf_counter()
        fun()
        _sync(args.device)
        times.append(1.0e3 * (time.perf_counter() - start))
    return {"median_ms": statistics.median(times), "samples_ms": times}


def _begin(device):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return torch.cuda.memory_allocated()


def _memory(device, base):
    # RSS covers model load and every phase up through this one. CUDA peaks
    # reset at each phase and cover allocations managed by PyTorch only.
    row = {"process_peak_rss_bytes": _peak_rss_bytes()}
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated()
        row.update(torch_base_bytes=base, torch_peak_bytes=peak, torch_extra_peak_bytes=peak - base,
                   torch_reserved_peak_bytes=torch.cuda.max_memory_reserved())
    return row


def _steinhardt_case(args, n, dtype, mode):
    """One fresh process per comparison keeps previous modes and cells out of the RSS peak."""
    from ase.build import bulk

    dev = args.device
    tm = load(args.model, device=dev, precision="fp32")
    at = bulk("Cu", "fcc", a=3.61, cubic=True) * ((SIZES[n],) * 3)
    at.rattle(0.1, seed=963)
    graph, cells, pbc = build_graph([at], tm.r_max, tm.species_of)
    base = _begin(dev)
    if dev == "cuda":
        # Keep both graph and force/virial outputs on the same device as the CV.
        model = _resident_call(torch, tm, graph, dev, True, True)
    else:
        def model():
            return tm.compute_graph(graph, forces=True, virial=True, cells=cells, pbc=pbc)

    force = _measure(model, args)
    force.update(_memory(dev, base), engine_device_bytes=engine_device_bytes(tm))
    result = model()
    for name in ("energy", "forces", "dE_dstrain"):
        if not torch.isfinite(torch.as_tensor(result[name])).all():
            raise RuntimeError(f"non-finite model {name}")
    del result
    base = _begin(dev)
    x = torch.tensor(at.positions, device=dev, dtype=dtype)
    cell = torch.tensor(np.asarray(at.cell)[None], device=dev, dtype=dtype)
    # First and second shells at 2.55 and 3.61 Å. Cut off at 3.4 Å.
    variable = cv.Steinhardt(list(range(n)), 3.0, l=6, mode=mode, cutoff=3.4)
    bound = variable.bind([0, n], cell, at.pbc[None])
    eager = _measure(lambda: bound(x, cell), args)
    eager.update(_memory(dev, base))
    fields = bound(x, cell)
    if not all(torch.isfinite(field).all() for field in fields):
        raise RuntimeError("non-finite Q6, gradient or strain")
    value = float(fields[0][0])
    del fields
    replay = None
    if dev == "cuda":
        base = _begin(dev)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            outputs = bound(x, cell)
        replay = _measure(captured.replay, args)
        replay.update(_memory(dev, base))
        # Read all three outputs after replay, outside the memory and timing windows.
        torch.testing.assert_close(outputs, bound(x, cell))

    return dict(atoms=n, possible_directed_pairs=n * (n - 1), dtype=str(dtype).split(".")[-1], mode=mode,
                q6=value, model=force, eager=eager, replay=replay,
                gpu=torch.cuda.get_device_name() if dev == "cuda" else None)


def _isolated_case(*params):
    # The CLI may itself be running this module as __main__ through runpy.
    from bench.collective_variables import _steinhardt_case as worker

    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        return pool.submit(worker, *params).result()


def steinhardt(args):
    from bench.compare_common import environment

    rows = []
    for n in args.steinhardt:
        for dtype in (torch.float32, torch.float64):
            for mode in ("local", "global"):
                row = _isolated_case(args, n, dtype, mode)
                rows.append(row)
                model, eager, replay = row["model"], row["eager"], row["replay"]
                print(f"steinhardt atoms {n} {row['dtype']} {mode} Q6 {row['q6']:.4f} "
                      f"model ms {model['median_ms']:.3f} eager ms {eager['median_ms']:.3f} "
                      f"process peak RSS bytes (model, with CV) {model['process_peak_rss_bytes']} "
                      f"{eager['process_peak_rss_bytes']}", flush=True)
                if replay:
                    print(f"replay ms {replay['median_ms']:.3f} "
                          f"torch peak bytes (model, eager, replay) {model['torch_peak_bytes']} "
                          f"{eager['torch_peak_bytes']} {replay['torch_peak_bytes']} "
                          f"engine bytes {model['engine_device_bytes']}", flush=True)
    if args.output:
        report = dict(device=args.device, model_sha256=_file_hash(args.model), model_precision="fp32",
                      warmup=args.warmup, samples=args.samples, environment=environment(), results=rows)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")


if __name__ == "__main__":
    main()
