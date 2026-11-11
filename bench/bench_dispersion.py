"""Compare identical MACE+D3/D4 workloads across host and resident composition.

Run with ``python -m bench.bench_dispersion --output bench/results/dispersion.json``.
Synthetic MACE weights make this a reproducible engineering benchmark, not an
accuracy qualification of a trained water potential. Default dispersion cutoffs
and PBE parameters are retained. NPT means prescribed small cell deformations,
not a thermodynamic ensemble simulation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch
from ase.build import molecule

import turbomace as tm
from turbomace import Dispersion
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from .suite import _array_hash, _file_hash, _program_hash, _runtime_metadata, _source_metadata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from support.helpers import make_model


def _check_outputs(actual, expected, max_errors):
    """Check parity and update the maximum absolute error for each output."""
    for key in max_errors:
        difference = (actual[key] - expected[key]).abs().max().item()
        max_errors[key] = max(max_errors[key], difference)
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-8, atol=1e-8)


def _timing_summary(timings, n_atoms):
    summary = {}
    for name, values in timings.items():
        median_ms = float(np.median(values))
        summary[name] = {
            "median_ms": median_ms,
            "p10_ms": float(np.percentile(values, 10)),
            "p90_ms": float(np.percentile(values, 90)),
            "atom_steps_per_second": n_atoms * 1000 / median_ms,
        }
    return summary


def water_box(repeat):
    water = molecule("H2O")
    water.set_cell(np.eye(3) * 3.2)
    water.center()
    water.pbc = True
    return water.repeat((repeat, repeat, repeat))


def benchmark(program, kind, repeat, mode, samples, atm, profile=None):
    atoms = water_box(repeat)
    config = Dispersion(model=kind, method="pbe", atm=atm, skin=1.0)
    base = tm.load(program, device="cuda", precision="fp32")
    combined = tm.load(program, device="cuda", precision="fp32", dispersion=config)
    context = config.create_context(atoms.numbers)
    # Use the same migrated engine and skin to isolate the cost of rebuilding.
    # This reproduces the legacy policy, not a run of the original package.
    rebuild = config.create_context(atoms.numbers)
    graph, _, _ = build_graph([atoms], base.r_max + 0.5, base.species_of)

    def tensor(array, dtype):
        return torch.as_tensor(np.ascontiguousarray(array), device="cuda", dtype=dtype)

    indices = [
        tensor(array, torch.int32)
        for array in (graph.species, graph.system, graph.sender, graph.receiver)
    ]
    frames = []
    for frame in range(samples):
        scale = 1 + (2e-5 * frame if mode == "npt" else 0)
        displacement = 1e-4 * np.sin(np.arange(len(atoms) * 3).reshape(-1, 3) + frame)
        positions = tensor(atoms.positions * scale + displacement, torch.float64)
        shifts = tensor(graph.shifts * scale, torch.float64)
        cell = np.ascontiguousarray(atoms.cell.array * scale)
        frames.append((positions, shifts, cell))
    periodic = [True, True, True]

    def mace(frame, model=base):
        positions, shifts, cell = frame
        return model.compute_torch(
            positions, *indices, shifts, 1, version=1234,
            forces=True, virial=True, cells=cell, pbc=periodic,
        )

    def separate(frame, ctx=context):
        out = mace(frame)
        correction = ctx.evaluate(
            frame[0].cpu().numpy(), frame[2], periodic, True, True, False,
        )
        out["energy"] += torch.as_tensor(correction["energy"], device="cuda")
        out["forces"] += torch.as_tensor(correction["forces"], device="cuda")
        out["dE_dstrain"] += torch.as_tensor(correction["virial"], device="cuda")
        return out

    paths = {
        "mace_only": mace,
        "separate_host": separate,
        "integrated": lambda frame: mace(frame, combined),
    }
    if mode == "npt":
        def rebuild_each_cell(frame):
            rebuild.invalidate_neighbors()
            return separate(frame, rebuild)

        paths["separate_rebuild_each_cell"] = rebuild_each_cell
    for fn in paths.values():
        for frame in frames[:3]:
            fn(frame)
    torch.cuda.synchronize()
    errors = {"energy": 0.0, "forces": 0.0, "dE_dstrain": 0.0}
    rebuild_errors = dict(errors) if mode == "npt" else None
    for frame in frames:
        expected = separate(frame)
        actual = paths["integrated"](frame)
        _check_outputs(actual, expected, errors)
        if rebuild_errors is not None:
            rebuilt = paths["separate_rebuild_each_cell"](frame)
            _check_outputs(actual, rebuilt, rebuild_errors)
    timings = {name: [] for name in paths}
    torch.cuda.reset_peak_memory_stats()
    used = []
    # Rotate path order each round to reduce sensitivity to clocks and drift.
    names = list(paths)
    for round_index in range(3):
        for name in names[round_index:] + names[:round_index]:
            for frame in frames:
                torch.cuda.synchronize()
                start = time.perf_counter()
                paths[name](frame)
                torch.cuda.synchronize()
                timings[name].append((time.perf_counter() - start) * 1000)
            free, total = torch.cuda.mem_get_info()
            used.append(total - free)
    if profile:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profiler:
            for name in ("separate_host", "integrated"):
                with torch.profiler.record_function(name):
                    for frame in frames[:3]:
                        paths[name](frame)
            torch.cuda.synchronize()
        profiler.export_chrome_trace(str(profile))
    summary = _timing_summary(timings, len(atoms))
    row = {
        "model": kind,
        "atm": atm,
        "atoms": len(atoms),
        "mode": mode,
        "samples_per_path": samples * 3,
        "precision": "fp32",
        "outputs": "efs",
        "parameters_native": config.resolved_parameters,
        "fixture_sha256": _array_hash({
            "positions": atoms.positions,
            "numbers": atoms.numbers,
            "cell": atoms.cell.array,
        }),
        "timing": summary,
        "max_abs_difference": errors,
        "dispersion_stats": combined.dispersion_stats,
        "host_stats": context.stats,
        "forced_rebuild_stats": rebuild.stats,
        "memory": {
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "device_used_snapshot_max_bytes": max(used),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "note": (
                "Torch peak excludes native workspaces; device snapshots include other "
                "processes and all benchmark paths, not a per-path peak."
            ),
        },
    }
    integrated_ms = summary["integrated"]["median_ms"]
    row["speedup_vs_separate_host"] = summary["separate_host"]["median_ms"] / integrated_ms
    if mode == "npt":
        row["speedup_vs_rebuild_each_cell"] = (
            summary["separate_rebuild_each_cell"]["median_ms"] / integrated_ms
        )
        row["max_abs_difference_rebuild"] = rebuild_errors
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=["d3", "d4"], default=["d3", "d4"])
    parser.add_argument("--repeats", nargs="+", type=int, default=[3, 4])
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--atm", action="store_true")
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or any(repeat < 1 for repeat in args.repeats):
        parser.error("samples and repeats must be positive")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    program = export_model(make_model())
    report = {
        "schema_version": 1,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "note": (
            "Prescribed NVT/NPT-like frames, synthetic MACE; identical PBE correction "
            "settings across paths. No CPU D3/D4 timing."
        ),
        "dispersion_skin_angstrom": 1.0,
        "rebuild_baseline_note": (
            "Migrated native engine with the same skin and candidate lists, explicitly "
            "invalidated on every changing-cell frame; not an unmodified Vanderfast binary."
        ),
        "provenance": {
            "source": {**_source_metadata(), "runner_sha256": _file_hash(Path(__file__))},
            "model_helper_sha256": _file_hash(ROOT / "tests" / "support" / "helpers.py"),
            "program_sha256": _program_hash(program),
            "runtime": _runtime_metadata(torch, tm._core, "cuda"),
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.profile:
        args.profile.parent.mkdir(parents=True, exist_ok=True)
    for kind in args.models:
        for repeat in args.repeats:
            for mode in ("nvt", "npt"):
                row = benchmark(program, kind, repeat, mode, args.samples, args.atm, args.profile)
                args.profile = None
                report["cases"].append(row)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    f"{kind} {row['atoms']} {mode}: integrated "
                    f"{row['timing']['integrated']['median_ms']:.3f} ms; "
                    f"vs separate {row['speedup_vs_separate_host']:.2f}x",
                    flush=True,
                )


if __name__ == "__main__":
    main()
