"""Time changing homogeneous strains on the full and compact CUDA graphs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.build import bulk

from bench.suite import _peak_rss_bytes


def _errors(full, candidate, atoms, precision, mode):
    """Check every requested output before combining errors across calls."""
    if full.keys() != candidate.keys():
        raise AssertionError((mode, full.keys(), candidate.keys()))
    tolerance = 1e-10 if precision == "fp64" else 2e-5
    errors = {}
    for key, ref in full.items():
        if ref.shape != candidate[key].shape:
            raise AssertionError((mode, key, ref.shape, candidate[key].shape))
        value = float(np.max(np.abs(ref - candidate[key])))
        scale = len(atoms) if key == "energy" else atoms.get_volume() if key == "dE_dstrain" else 1
        if not np.isfinite(value) or value > tolerance * scale:
            raise AssertionError((mode, key, value))
        errors[key] = value
    return errors


def run(model, atoms, sym_path):
    import torch
    from turbomace.neighbors import build_graph

    def measure_setup(fn):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        return out, (time.perf_counter_ns() - t) / 1e6

    def make_full():
        graph, *_ = build_graph([atoms], model.r_max / .98 + 1.e-9, model.species_of)
        return model.device_graph(graph, repeated=False)

    torch.cuda.reset_peak_memory_stats()
    dg, setup_full = measure_setup(make_full)
    positions, shifts = dg.positions, dg.shifts

    def full(matrix):
        f = torch.as_tensor(matrix, device=positions.device)
        dg.positions = positions @ f
        dg.shifts = shifts @ f
        return model.compute_graph(dg)

    full(np.eye(3))  # Warm model and JIT before timing the classification.
    compact, setup_compact = measure_setup(lambda: model.prepare_crystal_strain(atoms))
    dynamic = atoms.copy()

    def rebuild(f):
        dynamic.set_cell(atoms.cell.array @ f)
        dynamic.positions[:] = atoms.positions @ f
        return model.compute(dynamic)

    functions = {"full": full, "compact": compact, "rebuild": rebuild}
    if sym_path:
        from symmetrix.experimental import MACEFoundation
        from bench.compare_native import DTYPES

        sym = MACEFoundation(str(sym_path), device="cuda", dtype=DTYPES[model.precision])
        numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int32)
        pbc = np.ascontiguousarray(atoms.pbc, dtype=bool)

        def reference(matrix):
            return sym.evaluator.compute(atoms.positions @ matrix, numbers, atoms.cell.array @ matrix, pbc)

        functions["symmetrix"] = reference

    frames = np.eye(3) + np.random.default_rng(1).uniform(-.006, .006, (70, 3, 3))
    errors = {}
    current = atoms.copy()
    for f in [np.eye(3) * .98, np.eye(3) * 1.02, *frames]:
        current.set_cell(atoms.cell.array @ f)
        diff = _errors(full(f), compact(f), current, model.precision, "strain")
        for key, value in diff.items():
            scale = {"energy": len(atoms), "forces": 1, "dE_dstrain": current.get_volume()}[key]
            errors[key] = max(errors.get(key, 0.), float(value) / scale)
    # Check the changing-cell public interfaces outside the timer.
    from bench.compare_native import _outputs

    differences = {}
    for f in frames[[0, 34, -1]]:
        current.set_cell(atoms.cell.array @ f)
        volume = current.get_volume()
        want = _outputs("tm", compact(f), "native", volume, len(atoms))
        rebuilt = rebuild(f)
        refs = {"rebuild": tuple(rebuilt[k] for k in ("energy", "forces", "stress"))}
        if sym_path:
            refs["symmetrix"] = _outputs("sym", reference(f), "native", volume, len(atoms))
        for key, result in refs.items():
            diffs = [float(np.max(np.abs(a - b))) for a, b in zip(want, result)]
            diffs[0] /= len(atoms)
            if not np.isfinite(diffs).all():
                raise ValueError(key)
            differences[key] = np.maximum(differences.get(key, 0.), diffs).tolist()
    blocks = {k: [] for k in functions}
    keys = list(functions)
    for order in (keys, keys[::-1], keys[1:] + keys[:1]):
        for key in order:
            fn = functions[key]
            for f in frames[:30]:
                fn(f)
            raw = []
            for f in frames[30:]:
                start = time.perf_counter_ns()
                fn(f)
                raw.append((time.perf_counter_ns() - start) / 1000)
            blocks[key].append(float(np.median(raw)))
    print(json.dumps(dict(n=len(atoms), precision=model.precision, errors=errors, block_us=blocks, checks=differences,
                          setup_full_ms=setup_full, setup_compact_ms=setup_compact, rss=_peak_rss_bytes(),
                          peak_torch=torch.cuda.max_memory_allocated())), flush=True)


if __name__ == "__main__":
    from ase import Atoms
    import turbomace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--precision", choices=["fp32", "mixed", "fp64"], default="fp64")
    parser.add_argument("--sym-si", type=Path)
    parser.add_argument("--sym-bto", type=Path)
    args = parser.parse_args()
    tm = turbomace.load(str(args.model), device="cuda", precision=args.precision)
    for size in (8, 16):
        run(tm, bulk("Si", "diamond", a=5.43, cubic=True) * size, args.sym_si)
    unit = Atoms("BaTiO3", cell=np.eye(3) * 3.905, pbc=True,
                 scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    run(tm, unit * 16, args.sym_bto)
