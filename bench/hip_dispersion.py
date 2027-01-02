"""Time one D3/D4 or combined HIP workload per process. CPU controls exercise the same reporting code."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from bench import suite


def _inputs(args):
    from ase import Atoms
    from turbomace import Dispersion

    water = Atoms("OH2", positions=[[1, 1, 1], [1.96, 1, 1], [.76, 1.93, 1]],
                  cell=[[6.5, 0., 0.], [.2, 6.6, 0.], [.1, -.2, 6.7]],
                  pbc={"bulk": True, "slab": (1, 1, 0), "cluster": False}[args.geometry])
    atoms = water.repeat((args.reps,) * 3)
    atoms.rattle(.01, seed=942)
    config = Dispersion(model=args.kind, method="pbe", atm=args.atm, skin=args.skin,
                        charge=args.charge if args.kind == "d4" else None,
                        cutoff={"disp2": 9., "cn": 7., "disp3": 5.})
    return atoms, config


def _work(args, atoms, config, device, resident):
    from turbomace import load, next_graph_version
    from turbomace.neighbors import build_graph

    standalone = args.scope == "dispersion"
    if resident:
        import torch
        dev = torch.device("cuda", int(device.split(":")[1]))
        stream = torch.cuda.current_stream(dev)
        def tensors(array):
            return torch.as_tensor(array, device=dev).contiguous()

        x = tensors(atoms.positions)
        out = tuple(torch.empty(shape, dtype=torch.float64, device=dev)
                    for shape in ((1,), (len(x), 3), (1, 3, 3), (len(x),)))
    if standalone:
        context = config.create_context(atoms.numbers, device)
        cell, pbc = atoms.cell.array, atoms.pbc.tolist()

        def evaluate():
            if not resident:
                return context.evaluate(atoms.positions, cell, pbc, True, True, True)
            context.compute_ptr(x.data_ptr(), cell, pbc, *(t.data_ptr() for t in out), 0, stream.cuda_stream, False)
            return dict(energy=out[0][0], forces=out[1], virial=out[2][0], node_energy=out[3])

        return evaluate, lambda: context.stats, None, None

    model = load(args.model, device=device, precision=args.precision,
                 dispersion=config if args.scope == "combined" else None)
    graph, cell, pbc = build_graph([atoms], model.r_max + .4, model.species_of)
    graph.version = next_graph_version()
    common = dict(pbc=pbc, node_energy=True)
    if resident:
        arrays = tuple(tensors(v) for v in (graph.species, graph.system, graph.sender, graph.receiver, graph.shifts))
        device_cell = tensors(np.asarray(cell))

    def evaluate():
        if resident:
            return model.compute_torch(x, *arrays, 1, graph.version, out=out,
                                       cells=device_cell, host_cells=cell, **common)
        return model.compute_graph(graph, cells=cell, **common)

    def stats():
        snapshot = model.dispersion_stats
        return snapshot[0] if snapshot else {}

    return evaluate, stats, model.engine, len(graph.sender)


def _read(output):
    result = {}
    for key, value in output.items():
        if key == "charges":  # present only in synchronous D4
            continue
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        result[key] = np.array(value, copy=True)
    return result


def _errors(actual, reference, precision):
    if actual.keys() != reference.keys():
        raise ValueError("output keys differ from CPU reference")
    errors = {}
    tol = 2e-5 if precision == "fp32" else 2e-9
    for key, target in reference.items():
        value = actual[key]
        if target.shape != value.shape or not np.isfinite(value).all():
            raise ValueError(f"invalid {key} output")
        np.testing.assert_allclose(value, target, rtol=tol, atol=tol, equal_nan=False, err_msg=key)
        errors[key] = float(np.max(np.abs(value - target)))
    return errors


def _check_rebuilds(correction, before, after, skin, samples):
    if correction == "none":
        return 0
    # The first two evaluations start from a fresh context on the same geometry.
    # A host correction using only images and sorted columns never builds a list.
    # Even one listed term (e.g. ATM) requires the normal skin checks. HIP always
    # uses lists, including when a missed rebuild would leave both counters at zero.
    if correction == "cpu" and after["evaluations"] - before["evaluations"] != samples:
        raise RuntimeError("unexpected number of CPU dispersion evaluations")
    listed = correction == "hip" or before["rebuilds"] > 0
    rebuilds = after["rebuilds"] - before["rebuilds"]
    if rebuilds != (samples if listed and not skin else 0):
        raise RuntimeError(f"unexpected neighbour reuse, observed {rebuilds} rebuilds")
    return rebuilds


def measure(args):
    atoms, config = _inputs(args)
    hip = args.device != "cpu"
    resident = args.path == "resident"
    # One process per run. Explicitly label the pre-existing CPU correction
    # when measuring HIP short-range inference with host arrays.
    correction = "none" if args.scope == "short-range" else (
        "hip" if hip and args.path != "host-correction" else "cpu")
    if hip:
        import torch
        from turbomace import _hip_backend

        index = int(args.device.split(":")[1])
        torch.cuda.init()
        backend = _hip_backend.load_backend()
        _hip_backend.check_tensor_runtime(backend, torch, index)
        torch.cuda.set_device(index)
        stream = torch.cuda.current_stream(index)
        backend.reset_peak_memory_stats(index)
        torch.cuda.reset_peak_memory_stats(index)
    run, stats, engine, edges = _work(args, atoms, config, args.device, resident)

    def sample():
        if hip:
            stream.synchronize()
        start = time.perf_counter()
        output = run()
        if hip:
            stream.synchronize()
        return time.perf_counter() - start, output

    cold, first = sample()
    del first
    baseline = _read(sample()[1])
    before = stats()
    elapsed, profiles, drift = [], [], {}
    for _ in range(args.samples):
        seconds, output = sample()
        elapsed.append(seconds)
        for key, error in _errors(_read(output), baseline, "fp64").items():
            drift[key] = max(error, drift.get(key, 0.))
        if args.profile:
            profile = {k: v for k, v in stats().items() if k.endswith("_ns") or k.startswith("eeq_")}
            if "pair_ns" not in profile or (args.kind == "d4" and "eeq_solve_ns" not in profile):
                raise RuntimeError("timing diagnostics unavailable, rebuild the HIP dispersion extension")
            profiles.append(profile)
    after = stats()
    rebuilds = _check_rebuilds(correction, before, after, args.skin, args.samples)
    memory = dict(peak_rss_bytes=suite._peak_rss_bytes(), dispersion_bytes=after.get("device_bytes", 0))
    if hip:
        memory.update(owned=backend.memory_stats(index), torch_peak_bytes=torch.cuda.max_memory_allocated(index),
                      torch_reserved_peak_bytes=torch.cuda.max_memory_reserved(index),
                      free_bytes=torch.cuda.mem_get_info(index)[0])
        if engine is not None:
            memory["engine"] = engine.memory_report()
    reference = _work(args, atoms, config, "cpu", False)[0]
    precision = args.precision if engine is not None else "fp64"
    errors = _errors(baseline, _read(reference()), precision)
    timing = suite.timing_stats(elapsed, len(atoms), 1)
    timing["atom_steps_per_second"] = timing["atoms_per_second"]
    return dict(device=args.device, hardware=torch.cuda.get_device_name(index) if hip else "cpu",
                torch_hip=torch.version.hip if hip else None, scope=args.scope, path=args.path, precision=precision,
                correction=correction, hip_build=backend.build_info() if hip else None,
                model=str(args.model) if engine is not None else None,
                model_sha256=suite._file_hash(args.model) if engine is not None else None,
                kind=args.kind, atm=args.atm, charge=args.charge,
                geometry=args.geometry, atoms=len(atoms), short_range_edges=edges, skin=args.skin,
                cold_seconds=cold, timing=timing, memory=memory, dispersion=after, timed_rebuilds=rebuilds,
                profiles=profiles, repeat_max_abs=drift, cpu_max_abs=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=("short-range", "dispersion", "combined"))
    parser.add_argument("--path", choices=("host", "resident", "host-correction"), default="resident")
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--model", type=Path, help="short-range .tmace supporting H and O")
    parser.add_argument("--kind", choices=("d3", "d4"), default="d3")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument("--geometry", choices=("cluster", "slab", "bulk"), default="bulk")
    parser.add_argument("--profile", action="store_true", help="synchronize device stages to collect event timings")
    parser.add_argument("--atm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--charge", type=float, default=0.)
    parser.add_argument("--skin", type=float, default=.5)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device != "cpu" and not (args.device.startswith("hip:") and args.device[4:].isdecimal()):
        parser.error("use --device cpu or hip:N")
    if args.path == "host-correction" and (args.scope != "combined" or args.device == "cpu"):
        parser.error("--path host-correction requires --scope combined on HIP")
    if args.device == "cpu" and args.path != "host":
        parser.error("CPU controls need --path host")
    if args.scope != "dispersion" and not args.model:
        parser.error("model workloads require --model")
    if args.kind != "d4" and args.charge:
        parser.error("only D4 accepts --charge")
    if not np.isfinite(args.charge) or not np.isfinite(args.skin) or args.skin < 0:
        parser.error("use a finite charge and a finite nonnegative skin")
    if args.samples < 1 or args.reps < 1:
        parser.error("samples and reps must be positive")
    if args.profile and (args.scope == "short-range" or args.path != "resident"):
        parser.error("--profile requires a resident dispersion workload")
    os.environ["TM_HIP_DISPERSION"] = "0" if args.path == "host-correction" else "1"
    os.environ["TM_HIP_DISPERSION_PROFILE"] = "1" if args.profile else "0"
    result = measure(args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['atoms']} atoms, {result['timing']['atom_steps_per_second']:.1f} atom-steps/s")


if __name__ == "__main__":
    main()
