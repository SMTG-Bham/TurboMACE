"""Warm single-call CUDA wall time on matched TurboMACE and Symmetrix exports."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from bench.suite import _peak_rss_bytes


DTYPES = {"mixed": "float32-mixed", "fp32": "float32", "fp64": "float64"}
WARMUP = 30
SKIN = 0.012
REFERENCE_CASES = {"si64": 2, "si512": 4, "si4096": 8, "si32768": 16, "bto20480": 16,
                   "sto5000": 10, "sto40000": 20}


def _reference_atoms(case):
    """Recreate the A100 inputs from #807 or a displaced cubic SrTiO3 supercell."""
    from ase import Atoms
    from ase.build import bulk

    if case.startswith(("sto", "bto")):
        species, lattice = ("SrTiO3", 3.905) if case.startswith("sto") else ("BaTiO3", 4.0)
        unit = Atoms(species, cell=np.eye(3) * lattice, pbc=True,
                     scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    else:
        unit = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms = unit * REFERENCE_CASES[case]
    atoms.rattle(0.03, seed=0)
    return atoms


def _geometry_hash(atoms):
    """Match the archived A100 position, species and cell digest."""
    digest = hashlib.sha256()
    for array, dtype in ((atoms.positions, "<f8"), (atoms.numbers, "<i4"), (atoms.cell.array, "<f8")):
        digest.update(np.ascontiguousarray(array, dtype=dtype))
    return digest.hexdigest()


def _calls(model, other, atoms, mode):
    if mode == "ase":
        from turbomace.ase import TurboMACECalculator

        ours = TurboMACECalculator(model)

        def run(calc, x):
            atoms.positions[:] = x
            calc.calculate(atoms, properties=["energy", "forces", "stress"])
            return calc.results

        return {"tm": lambda x: run(ours, x), "sym": lambda x: run(other, x)}

    from turbomace.neighbors import build_graph

    graph, *_ = build_graph([atoms], model.r_max + SKIN, model.species_of)
    resident = model.device_graph(graph)
    compute = other.evaluator.compute
    numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int32)
    cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
    pbc = np.ascontiguousarray(atoms.pbc, dtype=bool)

    def turbo(x):
        resident.positions = x
        return model.compute_graph(resident, forces=True, virial=True)

    return {"tm": turbo, "sym": lambda x: compute(x, numbers, cell, pbc)}


def _outputs(key, result, mode, volume, n):
    if mode == "ase":
        energy, forces, stress = (result[k] for k in ("energy", "forces", "stress"))
    elif key == "tm":
        energy, forces = result["energy"][0], result["forces"]
        stress = result["dE_dstrain"][0] / volume
    else:
        # Public MACEFoundation evaluator order differs from ASE Voigt order.
        energy, forces, virial, _ = result
        xx, yy, zz, xy, xz, yz = virial
        stress = -np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) / volume
    values = tuple(np.array(v, copy=True) for v in (energy, forces, stress))
    shapes = ((), (n, 3), (6,) if mode == "ase" else (3, 3))
    for name, x, shape in zip(("energy", "forces", "stress"), values, shapes):
        valid_shape = x.size == 1 if name == "energy" else x.shape == shape
        if not valid_shape or not np.isfinite(x).all():
            raise ValueError(f"{key} returned invalid {name} (shape {x.shape})")
    return values[0].item(), values[1], values[2]


def _check(calls, initial, frames, mode, volume):
    # Prime both lists at the same unperturbed coordinates. Copy before the next call reuses buffers.
    previous = {}
    errors = []
    for x in (initial, frames[0], frames[1]):
        pair = {}
        for key, call in calls.items():
            pair[key] = _outputs(key, call(x), mode, volume, len(initial))
            forces = pair[key][1]
            if key in previous and np.array_equal(previous[key], forces):
                raise ValueError(f"{key} returned unchanged forces for changed positions")
            previous[key] = forces
        errors.append([np.max(np.abs(a - b)) for a, b in zip(pair["tm"], pair["sym"])])
    maximum = np.max(errors, axis=0).astype(float)
    maximum[0] /= len(initial)
    return maximum.tolist()


def _time(calls, frames, rounds, synchronize, *, burn=0.45, first="tm"):
    order = ("tm", "sym") if first == "tm" else ("sym", "tm")
    for key in order:
        call = calls[key]
        end = time.perf_counter() + burn
        i = 0
        while time.perf_counter() < end:
            call(frames[i % len(frames)])
            i += 1
    samples = {key: [] for key in calls}
    for r in range(rounds):
        for key in (order[::-1] if r % 2 else order):
            call = calls[key]
            for x in frames[:WARMUP]:
                call(x)
            synchronize()
            times = []
            for x in frames[WARMUP:]:
                start = time.perf_counter_ns()
                call(x)  # Both APIs return host arrays synchronously.
                times.append((time.perf_counter_ns() - start) / 1000)
            synchronize()
            samples[key].append(times)
    return samples


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _competitor(path, dtype, variant):
    if variant == "experimental":
        from symmetrix.experimental import MACEFoundation

        return MACEFoundation(str(path), device="cuda", dtype=dtype), {"version": version("symmetrix")}

    from symmetrix import Symmetrix, selected_backend

    options = {"execution_pipeline": "staged"} if variant == "xl-staged" else {}
    calc = Symmetrix(str(path), dtype=dtype, **options)
    info = selected_backend()
    if info["backend"] != "cuda" or (options and calc.execution_pipeline != "staged"):
        calc.close()
        raise RuntimeError("XL did not select the requested CUDA pipeline")
    return calc, dict(version=version("symmetrix-xl"), selector=info["selector"],
                      pipeline=calc.execution_pipeline, target=str(calc.staged_target))


def _oracle_check(calls, atoms, pos, frames, mode, calculator):
    """Return worst absolute component errors relative to an independent float64 checkpoint."""
    from ase.stress import full_3x3_to_voigt_6_stress

    ref = atoms.copy()
    n, volume = len(atoms), atoms.get_volume()
    errors = {k: np.zeros(3) for k in calls}
    for x in (pos, frames[0], frames[1]):
        ref.positions[:] = x
        calculator.calculate(ref, properties=["energy", "forces", "stress"])
        e, f, s = _outputs("oracle", calculator.results, "ase", volume, n)
        for key, run in calls.items():
            energy, forces, stress = _outputs(key, run(x), mode, volume, n)
            if mode == "native":
                stress = full_3x3_to_voigt_6_stress(stress)
            diff = [abs(energy - e) / n, np.max(abs(forces - f)), np.max(abs(stress - s))]
            errors[key] = np.maximum(errors[key], diff)
    return {key: values.tolist() for key, values in errors.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tmace", required=True, type=Path, help="TurboMACE model export")
    p.add_argument("--json", required=True, type=Path, help="Matching Symmetrix foundation model export")
    p.add_argument("--competitor", choices=("experimental", "xl", "xl-staged"), default="experimental")
    p.add_argument("--oracle", type=Path, help="Check both engines against this mace-torch checkpoint")
    geometry = p.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--fixture", type=Path, help="ASE numbers, positions, cell and pbc in NPZ")
    geometry.add_argument("--case", choices=REFERENCE_CASES, help="Built-in benchmark structure")
    p.add_argument("--burn", type=float, default=0.45, help="Initial warm-up seconds per engine")
    p.add_argument("--first", choices=("tm", "sym"), default="tm", help="First engine in the alternating rounds")
    p.add_argument("--precision", choices=DTYPES, default="mixed")
    p.add_argument("--mode", choices=("native", "ase"), default="native")
    p.add_argument("--rounds", type=int, help="Default 5 through 4096 atoms, 3 above")
    p.add_argument("--max-diff", nargs=3, metavar=("E", "F", "S"), type=float,
                   help="Optional absolute limits in eV/atom, eV/Å and eV/Å³")
    p.add_argument("--output", type=Path, help="Save JSON including all timed samples")
    args = p.parse_args(argv)
    if args.competitor != "experimental" and (args.mode != "ase" or args.precision == "mixed"):
        p.error("XL requires --mode ase and --precision fp32 or fp64")
    if args.oracle and not args.max_diff:
        p.error("--oracle requires --max-diff for both engines")
    if args.rounds is not None and args.rounds < 1:
        p.error("--rounds must be positive")
    if args.max_diff and not all(np.isfinite(v) and v >= 0 for v in args.max_diff):
        p.error("--max-diff requires finite nonnegative limits")
    if not np.isfinite(args.burn) or args.burn < 0:
        p.error("--burn must be finite and nonnegative")
    paths = {"tmace": args.tmace, "json": args.json}
    if args.oracle:
        paths["oracle"] = args.oracle
    if args.fixture:
        paths["fixture"] = args.fixture
    for path in paths.values():
        if not path.is_file():
            p.error(f"missing input {path}")
        if args.output and args.output.resolve() == path.resolve():
            p.error("output must differ from all inputs")

    import torch
    from ase import Atoms
    import turbomace as tm

    if args.case:
        atoms = _reference_atoms(args.case)
    else:
        with np.load(args.fixture, allow_pickle=False) as data:
            atoms = Atoms(**dict(data))
    geometry_hash = _geometry_hash(atoms)
    pos = atoms.positions.copy()
    n = len(pos)
    volume = atoms.get_volume()
    if not n or not np.isfinite(pos).all() or not np.isfinite(volume) or volume <= 0:
        p.error("expected nonempty finite positions and a positive cell volume")
    count = 100 if n < 2000 else 32
    rounds = args.rounds or (5 if n <= 4096 else 3)
    frames = pos + np.random.default_rng(0).uniform(-0.003, 0.003, (WARMUP + count, n, 3))
    model = tm.load(str(args.tmace), device="cuda", precision=args.precision)
    dtype = DTYPES[args.precision]
    other, backend = _competitor(args.json, dtype, args.competitor)
    try:
        calls = _calls(model, other, atoms, args.mode)
        errors = _check(calls, pos, frames, args.mode, volume)
        if args.max_diff and np.any(np.greater(errors, args.max_diff)):
            p.error(f"preflight E/F/S differences {errors} exceed {args.max_diff}")
        oracle_errors = None
        if args.oracle:
            from mace.calculators import MACECalculator

            ref = MACECalculator(model_paths=str(args.oracle), device="cuda", default_dtype="float64")
            oracle_errors = _oracle_check(calls, atoms, pos, frames, args.mode, ref)
            del ref
            torch.cuda.empty_cache()
            if any(np.any(np.greater(v, args.max_diff)) for v in oracle_errors.values()):
                p.error(f"oracle E/F/S differences {oracle_errors} exceed {args.max_diff}")
        samples = _time(calls, frames, rounds, torch.cuda.synchronize, burn=args.burn, first=args.first)
    finally:
        if args.competitor != "experimental":
            other.close()
    med = {k: np.median(v, axis=1).tolist() for k, v in samples.items()}
    us = {k: float(np.median(v)) for k, v in med.items()}
    free, total = torch.cuda.mem_get_info()
    result = dict(mode=args.mode, atoms=n, precision=args.precision, sym_dtype=dtype,
                  case=args.case, geometry_sha256=geometry_hash, burn=args.burn, first=args.first,
                  rounds=rounds, warmup=WARMUP, calls=count, us=us, median=med,
                  ratio=us["tm"] / us["sym"], atom_s={k: round(1e6 * n / v) for k, v in us.items()},
                  max_diff=errors, peak_rss_bytes=_peak_rss_bytes(), gpu_snapshot_bytes=total - free,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, symmetrix=backend["version"],
                  competitor=args.competitor, backend=backend, oracle_errors=oracle_errors,
                  sha256={k: _sha256(v) for k, v in paths.items()})
    print(json.dumps(result, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(result, samples=samples), allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
