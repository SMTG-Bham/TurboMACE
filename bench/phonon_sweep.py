"""Compare trained-model finite-displacement phonons with an fp64 exact-radial reference."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np

from bench.suite import _command, _file_hash, _peak_footprint_bytes, _peak_rss_bytes, _runtime_metadata


QPOINTS = [[0., 0., 0.], [.17, .29, .08], [.31, -.19, .23]]
CORRECTIONS = dict(method="Frederiksen", symmetrize=3, acoustic=True)


def calculate(atoms, model, delta, repeats, max_batch, frontend, directory):
    from ase.phonons import Phonons as ASEPhonons
    from turbomace.ase import TurboMACECalculator
    from turbomace._displacement_run import _supercell_info
    from turbomace.phonons import Phonons, PhononResult

    if frontend == "native":
        result = Phonons(model, supercell=repeats, delta=delta, max_batch=max_batch, **CORRECTIONS).run(atoms)
        if result.failed:
            raise RuntimeError(result.error)
    else:
        unit = atoms.copy()
        unit.calc = TurboMACECalculator(model)
        energy = unit.get_potential_energy()  # native Phonons also evaluates the original input cell
        unit.info = _supercell_info(unit.info, repeats)
        # ASE 3.30 keeps supercell as given and adds it to a tuple: pass a tuple, not the argparse list
        phonons = ASEPhonons(unit, unit.calc, supercell=tuple(repeats), delta=delta, name=str(directory / "forces"))
        phonons.run()
        phonons.read(**CORRECTIONS)
        result = PhononResult(atoms, energy, False, _analysis=phonons)
    bands = result.band_structure(QPOINTS, verbose=False)
    arrays = dict(force_constants=result.get_force_constants(), signed_band_eV2=np.sign(bands) * bands**2)
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("nonfinite force constants or phonon bands")
    return arrays


def run_series(args, device, precision, radial, frontend, directory):
    """Each series has an isolated process and fresh ASE displacement caches at every measurement."""
    from ase.io import read
    import torch
    from turbomace import _core, load

    model = load(args.model, device=device, precision=precision, radial=radial, spline_tol=args.spline_tol)
    atoms = read(args.structure)
    if not atoms.pbc.all() or atoms.cell.rank != 3 or atoms.constraints:
        raise ValueError("supply an unconstrained periodic crystal with a full-rank cell")
    if model.is_cuda:
        torch.cuda.reset_peak_memory_stats(model.device)
    rows = []
    for index, delta in enumerate(args.delta):
        times = []
        for _ in range(args.samples):
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                start = time.perf_counter()
                arrays = calculate(atoms, model, delta, args.supercell, args.max_batch, frontend, Path(scratch))
                times.append(time.perf_counter() - start)
                if radial == "spline":
                    for notice in model.notices:
                        if "falling back to the exact radial MLP" in notice:
                            raise RuntimeError(f"{frontend} spline sweep at delta={delta} Å used exact radial: {notice}")
        np.savez(directory / f"{index}.npz", **arrays)
        rows.append(dict(delta_A=delta, wall_seconds=times, spline_error=model.spline_error))
    return dict(device=device, precision=precision, radial=radial, frontend=frontend, rows=rows,
                notices=list(model.notices), process_peak_rss_bytes=_peak_rss_bytes(),
                process_peak_footprint_bytes=_peak_footprint_bytes(),
                torch_allocator_peak_bytes=torch.cuda.max_memory_allocated(model.device) if model.is_cuda else None,
                runtime=_runtime_metadata(torch, _core, device))


def errors(candidate, reference):
    with np.load(candidate) as value, np.load(reference) as target:
        result = {}
        for key in target.files:
            observed, expected = value[key], target[key]
            if observed.shape != expected.shape:
                raise ValueError(f"{key}: candidate shape {observed.shape} differs from reference {expected.shape}")
            diff = observed - expected
            result[key] = dict(max_abs=float(np.max(np.abs(diff))), rms=float(np.sqrt(np.mean(diff**2))))
        return result


def sweep(args):
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        methods = dict(reference=(args.reference_device, "fp64", "exact", "native"),
                       native=(args.device, args.precision, args.radial, "native"),
                       ase=(args.device, args.precision, args.radial, "ase"))
        runs, paths = {}, {}
        for name, options in methods.items():
            if options in paths:
                runs[name] = dict(runs["reference"], rows=[row.copy() for row in runs["reference"]["rows"]])
                continue
            directory = root / name
            directory.mkdir()
            paths[options] = directory
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                runs[name] = pool.submit(run_series, args, *options, directory).result()
        ref = paths[methods["reference"]]
        smallest = args.delta.index(min(args.delta))
        for name, run in runs.items():
            for i, row in enumerate(run["rows"]):
                actual = paths[methods[name]] / f"{i}.npz"
                row["vs_exact_same_delta"] = errors(actual, ref / f"{i}.npz")
                row["vs_exact_smallest_delta"] = errors(actual, ref / f"{smallest}.npz")
                if name == "ase":
                    row["vs_native_same_delta"] = errors(actual, paths[methods["native"]] / f"{i}.npz")
        return dict(model=str(args.model), model_sha256=_file_hash(args.model), structure=str(args.structure),
                    structure_sha256=_file_hash(args.structure), source_commit=_command(["git", "rev-parse", "HEAD"]),
                    qpoints=QPOINTS, supercell=args.supercell, corrections=CORRECTIONS,
                    max_batch=args.max_batch, spline_tol=args.spline_tol,
                    smallest_reference_delta_A=args.delta[smallest], runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="exported .tmace model")
    parser.add_argument("--structure", type=Path, required=True, help="relaxed periodic ASE-readable input cell")
    parser.add_argument("--delta", nargs="+", type=float, required=True, help="displacement sizes in Angstrom")
    parser.add_argument("--supercell", nargs=3, type=int, default=[2, 2, 2])
    parser.add_argument("--device", default="cpu", help="candidate cpu, cuda[:index] or metal")
    parser.add_argument("--reference-device", default="cpu", help="fp64 exact-radial reference on CPU or CUDA")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--radial", choices=("spline", "exact"), default="spline")
    parser.add_argument("--spline-tol", type=float, default=1e-7, help="requested radial table tolerance")
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not np.isfinite(args.spline_tol) or args.spline_tol <= 0:
        parser.error("spline-tol must be finite and positive")
    if not all(np.isfinite(d) and d > 0 for d in args.delta) or len(set(args.delta)) < 2:
        parser.error("supply at least two distinct positive finite displacement sizes")
    if min(*args.supercell, args.max_batch, args.samples) <= 0:
        parser.error("supercell, max-batch and samples must be positive")
    report = sweep(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
