"""Check explicit periodic images and time bounded, synchronous halo exchange."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from bench import suite
from tests.support.halo_helpers import _cell, _graphs


def _cpu(model, graph, version, columns, calls):
    """Separate control for the harness using the host-array API."""
    engine, n = model.engine, graph["N"]
    outputs = (np.empty(1), np.empty((n, 3)), np.empty((1, 3, 3)), np.empty(n))

    def exchange(kind, width, send, recv):
        calls.append((kind, width))
        recv[:] = send

    if "off" in graph:
        engine.set_halo(graph["off"], graph["send_rows"], graph["off"], graph["recv_rows"], columns, exchange)

    def compute():
        engine.compute(graph["pos"], graph["species"], np.zeros(n, np.int32), graph["sender"], graph["receiver"],
                       graph["shifts"], 1, version, True, True, *outputs)
        return outputs

    return compute


def _hip(model, graph, version, columns, calls):
    import torch

    engine, n = model.engine, graph["N"]
    stream = torch.cuda.current_stream()
    device = stream.device
    tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device)
    pos, species = tensor(graph["pos"]), tensor(graph["species"])
    system = torch.zeros(n, dtype=torch.int32, device=device)
    snd, rcv = tensor(graph["sender"]), tensor(graph["receiver"])
    cells = None
    if "off" in graph:
        engine.set_owned_rows(graph["n_own"], n)
        images = torch.zeros((len(snd), 3), dtype=torch.int32, device=device)
        model.prepare_graph(species, system, snd, rcv, images, 1, version)
        edges = (None, None, None)
        cells = torch.eye(3, dtype=torch.float64, device=device)[None]
        offsets = graph["off"]
        send_idx, recv_idx = tensor(graph["send_rows"]), tensor(graph["recv_rows"])
        rows = offsets[-1]
        cap = max(rows, 1) * min(columns, max(1, engine.halo_width))
        dtype = torch.float32 if model.precision == "fp32" else torch.float64
        send = torch.empty(cap, device=device, dtype=dtype)
        recv = torch.empty_like(send)

        def exchange(kind, width):
            calls.append((kind, width))
            recv[:rows * width].copy_(send[:rows * width])
            stream.synchronize()  # transport completes before the engine unpacks the rows

        engine.set_halo(offsets, send_idx.data_ptr(), offsets, recv_idx.data_ptr(),
                        send.data_ptr(), recv.data_ptr(), cap, exchange, stream.cuda_stream)
    else:
        edges = (snd, rcv, tensor(graph["shifts"]))

    def compute():
        values = model.compute_torch(pos, species, system, *edges, 1, version, forces=True, virial=True,
                                     node_energy=True, cells=cells)
        stream.synchronize()
        return tuple(values[key] for key in ("energy", "forces", "dE_dstrain", "node_energy"))

    return compute


def _run(model, graph, version, columns, samples):
    n = graph.get("n_own", graph["N"])
    calls, elapsed, exchanges = [], [], []
    engine = model.engine
    if model.is_hip:
        import torch
        from turbomace import _hip_backend

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        compute = (_hip if model.is_hip else _cpu)(model, graph, version, columns, calls)
        cold = compute()
        setup = time.perf_counter() - start
        baseline = [np.asarray(x.cpu() if model.is_hip else x).copy() for x in cold]
        for _ in range(samples):
            calls.clear()
            start = time.perf_counter()
            out = compute()
            elapsed.append(time.perf_counter() - start)
            exchanges.append(list(calls))
            for old, new in zip(baseline, out, strict=True):
                np.testing.assert_array_equal(old, new.cpu().numpy() if model.is_hip else new)
        if not all(row == exchanges[0] for row in exchanges):
            raise RuntimeError("halo exchange sequence changed on repeat")
        timing = suite.timing_stats(elapsed, n, 1)
        timing.update(setup_including_first_call_seconds=setup, atom_steps_per_second=timing["atoms_per_second"])
        report = dict(timing=timing, calls=exchanges[0], edges=len(graph["sender"]))
        if model.is_hip:
            report["memory"] = engine.memory_report()
            report["hip_owned_device"] = _hip_backend.load_backend().memory_stats(torch.cuda.current_device())
            report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        return baseline, report
    finally:
        if "off" in graph:
            engine.clear_halo()
            if model.is_hip:
                engine.set_owned_rows(-1, -1)


def check(model, *, columns=7, samples=2, reps=2, tile_rows=0):
    periodic, domain = _graphs(_cell(reps=reps), model.r_max, model.species_of)
    n = domain["n_own"]
    if model.is_hip:
        model.engine.tile_rows = tile_rows
    elif tile_rows:
        raise ValueError("tile_rows requires HIP")
    ref, full = _run(model, periodic, 1, columns, samples)
    actual, halo = _run(model, domain, 2, columns, samples)
    energy, forces, virial, nodes = actual
    if model.is_hip:
        np.testing.assert_array_equal(nodes[n:], 0.)
        if not halo["memory"]["halo_buffer_bytes"]:
            raise RuntimeError("halo communication buffers absent")
    else:
        energy = np.array([nodes[:n].sum()])
    folded = forces[:n].copy()
    np.add.at(folded, domain["owner"], forces[n:])
    tol = 1e-10 if model.precision == "fp64" else 2e-5
    errors = {}
    for name, value, expected in zip(("energy", "forces", "virial", "node_energy"),
                                     (energy, folded, virial, nodes[:n]), ref, strict=True):
        error = float(np.max(np.abs(value - expected)))
        limit = tol * max(1., float(np.max(np.abs(expected))))
        if not np.isfinite(error) or error > limit:
            raise RuntimeError(f"{name} maximum error {error} exceeds {limit}")
        errors[name] = error
    rounds = halo["calls"]
    layers = sum(op.op == "conv" for op in model.program.ops)
    if ({kind for kind, _ in rounds} != ({0, 1} if layers > 1 else set())
            or any(not 0 < width <= columns for _, width in rounds)):
        raise RuntimeError("unexpected halo directions or column counts")
    return dict(owned=n, ghosts=domain["N"] - n, peers=len(domain["off"]) - 1, columns=columns,
                tile_rows=tile_rows, device=model.device, precision=model.precision, periodic=full, halo=halo,
                max_absolute_error=errors, process_peak_rss_bytes=suite._peak_rss_bytes())


def main():
    import torch
    from turbomace import _core, _hip_backend, load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0", help="AMD index or cpu to check the harness")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    parser.add_argument("--radial", choices=("spline", "exact"), default="exact")
    parser.add_argument("--columns", type=int, default=7)
    parser.add_argument("--tile-rows", type=int, default=0)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if min(args.columns, args.reps, args.samples) < 1 or args.tile_rows < 0:
        parser.error("positive columns, reps and samples and nonnegative tile rows are required")
    if args.output.resolve() == args.model.resolve():
        parser.error("choose an output distinct from the input model")
    backend = None
    if args.device == "cpu" and args.tile_rows:
        parser.error("--tile-rows requires HIP")
    if args.device != "cpu":
        if not args.device.isdecimal() or not torch.version.hip or not torch.cuda.is_available():
            parser.error("requires an AMD device index and ROCm PyTorch")
        torch.cuda.set_device(int(args.device))
        torch.cuda.init()
        backend = _hip_backend.load_backend()
        _hip_backend.check_tensor_runtime(backend, torch, int(args.device))
    os.environ["TM_HALO_TIME"] = "1"
    device = f"hip:{args.device}" if backend else "cpu"
    model = load(args.model, device=device, precision=args.precision, radial=args.radial)
    result = check(model, columns=args.columns, samples=args.samples, reps=args.reps, tile_rows=args.tile_rows)
    result.update(model_sha256=suite._file_hash(args.model), source=suite._source_metadata(), radial=args.radial,
                  runtime=suite._runtime_metadata(torch, _core, device, backend))
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
