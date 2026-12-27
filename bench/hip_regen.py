"""Measure one HIP graph policy per fresh process, including construction and steady-state peaks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from bench import suite
from tests.support.halo_helpers import _cell


def _errors(values, reference, volume, precision):
    errors = {}
    for key in ("energy", "forces", "node_energy", "stress"):
        expected = np.asarray(reference[key])
        got = np.asarray(values["dE_dstrain" if key == "stress" else key])
        shape = (1, *expected.shape) if key in ("energy", "stress") else expected.shape
        if got.shape != shape:
            raise ValueError(f"{key} output dimensions changed")
        if key == "energy":
            got = got[0]
        if key == "stress":
            got = got[0] / volume
        errors[key] = float(np.max(np.abs(expected - got)))
        limit = (1e-10 if precision == "fp64" else 2e-5) * max(1., float(np.max(np.abs(expected))))
        if not np.isfinite(errors[key]) or errors[key] > limit:
            raise ValueError(f"{key} error {errors[key]} exceeds {limit}")
    return errors


def _check_repeat(values, reference):
    for key, expected in reference.items():
        got = values[key]
        if got.shape != expected.shape or not np.isfinite(got).all():
            raise ValueError(f"invalid repeated {key} output")
        np.testing.assert_array_equal(got, expected)


def _policy(mode, rows, construction, steady):
    if bool(construction["graph_counts_only"]) != (mode == "counts"):
        raise RuntimeError("requested graph construction was not used")
    if bool(steady["regen_active"]) != bool(mode != "stored" and rows):
        raise RuntimeError("requested edge policy was not used, inspect tiling eligibility")


def _spline_state(model):
    # Capture the actual interpolation path after lazy preparation, including rounding warnings.
    report = model.engine.memory_report()
    error = float(model.spline_error)
    if not np.isfinite(error) or error < 0:
        raise ValueError("invalid sampled spline error")
    return dict(methods={k: v for k, v in report.items() if k.startswith("radial ")},
                table_bytes=report["spline_tables"], sampled_error=error, tolerance=model.spline_tol,
                within_tolerance=error <= model.spline_tol, notices=list(model.notices))


def measure(args, *, configure=None, outputs=None):
    import torch
    from turbomace import _hip_backend, load
    from turbomace.neighbors import batched_neighbor_list

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("requires ROCm PyTorch and an AMD device")
    torch.cuda.init()
    backend = _hip_backend.load_backend()
    _hip_backend.check_tensor_runtime(backend, torch, args.device)
    torch.cuda.set_device(args.device)
    dev = torch.device("cuda", args.device)
    model = load(args.model, device=f"hip:{args.device}", precision=args.precision)
    engine = model.engine
    engine.tile_rows = args.tile_rows
    engine.tile_geometry = int(bool(args.tile_rows))
    engine.regen_edges = int(args.mode != "stored")
    if configure is not None:
        configure(engine)
    atoms = _cell(reps=args.reps)
    atoms.cell[0, 1] += 0.17
    n = len(atoms)
    system = torch.zeros(n, dtype=torch.int32, device=dev)
    species = torch.as_tensor(model.species_of(atoms.numbers), dtype=torch.int32, device=dev)
    pos = torch.as_tensor(atoms.positions, dtype=torch.float64, device=dev)
    cell = torch.as_tensor(atoms.cell.array[None], dtype=torch.float64, device=dev)
    pbc = torch.ones((1, 3), dtype=torch.bool, device=dev)
    stream = torch.cuda.current_stream(dev)

    def reset():
        stream.synchronize()
        backend.reset_peak_memory_stats(args.device)
        torch.cuda.reset_peak_memory_stats(dev)

    def memory():
        return dict(owned=backend.memory_stats(args.device), engine=engine.memory_report(),
                    torch_allocated=torch.cuda.memory_allocated(dev), torch_peak=torch.cuda.max_memory_allocated(dev),
                    torch_peak_reserved=torch.cuda.max_memory_reserved(dev), free=torch.cuda.mem_get_info(dev)[0],
                    peak_rss_bytes=suite._peak_rss_bytes())

    def prepare(version):
        data = {} if args.mode != "stored" else None
        snd, rcv, _, shifts = batched_neighbor_list(pos, cell, pbc, model.r_max + 0.4, system.long(), 1,
                                                   compact=True, with_system=False, cells=data,
                                                   counts_only=args.mode == "counts")
        if snd is None:
            edges = data["n_edges"]
            model.prepare_graph_counts(species, system, data, 1, version)
        else:
            edges = len(snd)
            model.prepare_graph(species, system, snd, rcv, shifts, 1, version)
            if data:
                model.set_cell_list(data)
        return edges

    def run(version):
        return model.compute_torch(pos, species, system, None, None, None, 1, version, cells=cell,
                                   forces=True, virial=True, node_energy=True)

    def read(result):
        return {key: result[key].cpu().numpy().copy() for key in ("energy", "forces", "node_energy", "dE_dstrain")}

    reset()
    start = time.perf_counter()
    edges = prepare(1)
    stream.synchronize()
    build_seconds = time.perf_counter() - start
    build_memory = memory()
    start = time.perf_counter()
    cold = run(1)
    stream.synchronize()
    first_seconds = time.perf_counter() - start
    baseline = read(cold)
    del cold
    first_memory = memory()
    _policy(args.mode, args.tile_rows, build_memory["engine"], first_memory["engine"])
    reset()
    times = []
    for _ in range(args.samples):
        start = time.perf_counter()
        result = run(1)
        stream.synchronize()
        times.append(time.perf_counter() - start)
        _check_repeat(read(result), baseline)
        del result
    hot_memory = memory()
    reset()
    if prepare(2) != edges:
        raise RuntimeError("edge count changed on rebuild")
    _check_repeat(read(run(2)), baseline)
    rebuild_memory = memory()
    _policy(args.mode, args.tile_rows, build_memory["engine"], rebuild_memory["engine"])
    # Run the independent reference outside the device timing and peak windows.
    cpu = load(args.model, device="cpu", precision=args.precision)
    ref = cpu.compute(atoms, node_energy=True)
    errors = _errors(baseline, ref, atoms.get_volume(), args.precision)
    if outputs is not None:
        outputs.update(baseline)
    timing = suite.timing_stats(times, n, 1)
    timing["atom_steps_per_second"] = timing["atoms_per_second"]
    return dict(model=str(args.model), mode=args.mode, tile_rows=args.tile_rows, precision=args.precision,
                atoms=n, edges=edges, device=torch.cuda.get_device_name(dev), torch_hip=torch.version.hip,
                radial=dict(cpu=_spline_state(cpu), hip=_spline_state(model)),
                construction_seconds=build_seconds, first_call_seconds=first_seconds, timing=timing,
                construction=build_memory, through_first_call=first_memory, steady=hot_memory, rebuild=rebuild_memory,
                max_absolute_error=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stored", "attached", "counts"), required=True)
    parser.add_argument("--model", required=True, help="short-range .tmace supporting H, C and O")
    parser.add_argument("--precision", default="fp64", choices=("fp32", "fp64"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tile-rows", type=int, default=64)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.reps, args.samples) < 1 or min(args.device, args.tile_rows) < 0:
        parser.error("use positive reps and samples and nonnegative device and tile rows")
    report = measure(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['edges']} edges, {report['timing']['atom_steps_per_second']:.1f} atom-steps/s")


if __name__ == "__main__":
    main()
