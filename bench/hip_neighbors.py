"""Time a single neighbour workload per process on an idle ROCm machine."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from bench import suite


def _ordered(i, j, shifts):
    rows = np.column_stack((i, j, shifts))
    return rows[np.lexsort(rows.T[::-1])]


def check_result(atoms, cutoff, mode, result):
    """Compare the full directed multiset within the physical cutoff."""
    from turbomace.neighbors import _single_nl

    cell = atoms.cell.array
    if mode == "resident":
        mapping, systems, image = result
        i, j = mapping.cpu().numpy()
        image = image.cpu().numpy()
        if systems.shape != i.shape or systems.any().item():
            raise ValueError("incorrect edge system assignment")
    else:
        graph, _, _ = result
        i, j = graph.sender, graph.receiver
        image = np.rint(graph.shifts @ np.linalg.inv(cell)).astype(np.int64)
        np.testing.assert_allclose(image @ cell, graph.shifts, rtol=0, atol=1e-10)
        if any(np.any((idx < 0) | (idx >= len(atoms))) for idx in (i, j)):
            raise ValueError("invalid atom index")
        d = atoms.positions[j] - atoms.positions[i] + graph.shifts
        keep = np.einsum("ij,ij->i", d, d) < cutoff**2
        i, j, image = i[keep], j[keep], image[keep]
    expected = _single_nl(atoms, cutoff, "native", images=True)
    np.testing.assert_array_equal(_ordered(i, j, image), _ordered(*expected))
    return len(i)


def skin_workload(atoms, cutoff, mode, backend, device):
    from turbomace.neighbors import SkinGraphBuilder

    builder = SkinGraphBuilder(cutoff, lambda z: np.zeros(len(z), dtype=np.int32), skin=0.5, backend=backend)
    builder.hip_device = device
    # Two opposite motions change the pair separation by more than the
    # skin, even after removing common translation from the displacement.
    origin = atoms.positions[:2, 0].copy()
    distance = 0.32 if mode == "rebuild" else 0.02

    def prepare(step):
        delta = distance * (step % 2)
        atoms.positions[:2, 0] = origin + (delta, -delta)

    def search():
        return builder(atoms)

    return prepare, search, builder


def measure(atoms, cutoff, mode, samples, prepare, search, builder, cuda):
    def run(step):
        prepare(step)
        before = builder.n_builds if builder else 0
        if cuda:
            cuda.synchronize()
        start = time.perf_counter()
        result = search()
        if cuda:
            cuda.synchronize()
        elapsed = time.perf_counter() - start
        if builder and builder.n_builds - before != int(step == 0 or mode == "rebuild"):
            raise RuntimeError("unexpected skin rebuild count")
        return elapsed, result

    cold = run(0)[0]
    warm = run(1)[0]
    memory = {}
    if cuda:
        cuda.reset_peak_memory_stats()
        memory["allocated_before"] = cuda.memory_allocated()
        memory["free_before"], memory["total"] = cuda.mem_get_info()
    wall = []
    before = builder.n_builds if builder else 0
    for step in range(2, 2 + samples):
        seconds, result = run(step)
        wall.append(seconds)
        del result
    count = builder.n_builds - before if builder else samples
    if cuda:
        peak = cuda.max_memory_allocated()
        memory.update(allocated_after=cuda.memory_allocated(), peak_allocated=peak,
                      peak_increase=peak - memory["allocated_before"],
                      peak_reserved=cuda.max_memory_reserved(), free_after=cuda.mem_get_info()[0])
    peak_rss = suite._peak_rss_bytes()
    # Run both alternating frames once more, outside timing and peak sampling.
    edges = [check_result(atoms, cutoff, mode, run(step)[1]) for step in (2 + samples, 3 + samples)]
    return dict(cold_seconds=cold, warmup_seconds=warm, timed_searches=count,
                timing=suite.timing_stats(wall, len(atoms), 1), torch_device_bytes=memory,
                peak_rss_bytes=peak_rss, verified_edge_counts=edges)


def benchmark(args):
    from ase.build import bulk
    import torch
    from turbomace import _core, _hip_backend, neighbors

    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat(args.repeat)
    atoms.rattle(0.03, seed=42)
    fingerprint = suite._array_hash(dict(positions=atoms.positions, cell=atoms.cell.array, pbc=atoms.pbc))
    backend = cuda = None
    device = "cpu"
    if args.backend == "hip":
        cuda = torch.cuda
        if not getattr(torch.version, "hip", None) or not cuda.is_available():
            raise RuntimeError("requires ROCm PyTorch and an AMD GPU")
        cuda.set_device(args.device)
        cuda.init()
        backend = _hip_backend.load_backend()
        _hip_backend.check_tensor_runtime(backend, torch, args.device)
        if not getattr(backend, "has_experimental_neighbors", False):
            raise RuntimeError("requires the HIP cell-list extension")
        device = f"hip:{args.device}"
    if args.mode == "resident":
        positions = torch.as_tensor(atoms.positions, device="cuda")
        system = torch.zeros(len(atoms), dtype=torch.long, device="cuda")

        def search():
            return neighbors.hip_neighbor_list(positions, atoms.cell.array[None], atoms.pbc[None], args.cutoff, system)

        work = (lambda step: None, search, None)
    else:
        work = skin_workload(atoms, args.cutoff, args.mode, args.backend, args.device)
    data = measure(atoms, args.cutoff, args.mode, args.samples, *work, cuda)
    return dict(source=suite._source_metadata(), runtime=suite._runtime_metadata(torch, _core, device, backend),
                fixture_sha256=fingerprint, atoms=len(atoms), mode=args.mode, backend=args.backend,
                cutoff=args.cutoff, skin=None if args.mode == "resident" else 0.5, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("resident", "rebuild", "reuse"), required=True)
    parser.add_argument("--backend", choices=("hip", "native"), default="hip")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "resident" and args.backend != "hip":
        parser.error("resident tensors require --backend hip")
    if args.device < 0 or args.samples < 1 or args.repeat < 1 or not math.isfinite(args.cutoff) or args.cutoff <= 0:
        parser.error("expected a nonnegative device index and positive repeat, samples and cutoff")
    report = benchmark(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
