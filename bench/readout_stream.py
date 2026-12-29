"""Readout ridge fits streamed block by block (``RidgeAccumulator``) against ``ridge_path`` on all the rows (#804).

``python -m bench.readout_stream MODEL.tmace DATA_DIR [--molecules ethanol ...] [--device cuda] [--block 50]
[--json OUT]``

``DATA_DIR`` holds the rMD17 NPZ files of split 01, as for :mod:`bench.readout_ridge`. Per molecule: train-file
frames [0, 950) are added in blocks of ``--block`` frames, frames [950, 1000) validate and test-file frames [0, 96)
test (the original MD17 frame ids of the three sets are checked to be disjoint). One offset per stoichiometry, as in
#803; penalties 1e-10 ... 10 by decades, chosen on validation energy MSE plus force-component MSE.

After every block the path is solved and scored from the accumulators alone (``path`` and ``errors``), which gives the
learning curve: training frames, cumulative time (features, folds, solves), chosen penalty, validation and test
RMSE. "Time to target" is the cumulative time at the first block whose validation score is within 10% of the final
one. At the end ``ridge_path`` solves the same 950 frames from their features held in memory; the report gives both
solves' times, the bytes each keeps (the accumulators against ``phi`` and ``J``) and the largest difference
between the two fits' weight changes and test predictions. Use ``--stream-only`` to bound every design block
and omit that control, and ``--target-score`` to compare policies at a fixed validation error.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn's packaged constants on PyTorch >= 2.6

KCAL = 0.0433641153087705  # eV per kcal/mol
LAMBDAS = [10.0 ** k for k in range(-10, 2)]


def _indices(path, rows):
    with np.load(path) as d:
        ids = d["old_indices"][list(rows)]
    if ids.shape != (len(rows),) or not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids):
        raise ValueError(f"invalid or repeated MD17 frame ids in {path}")
    return set(ids.tolist())


def _load(path, rows):
    from ase import Atoms

    idx = list(rows)
    with np.load(path) as d:
        z = d["nuclear_charges"].astype(int)
        xyz, energies, forces = (d[k][idx] for k in ("coords", "energies", "forces"))
    if not all(np.isfinite(v).all() for v in (xyz, energies, forces)):
        raise ValueError(f"non-finite geometries or labels in {path}")
    return [Atoms(numbers=z, positions=x) for x in xyz], energies * KCAL, forces.reshape(-1, 3) * KCAL


def _score(err):
    return err["energy"] ** 2 + err["forces"] ** 2


def _direct(kept, fts, streamed):
    """Optional in-memory control, on exactly the same training rows and penalties."""
    from turbomace.readout_fit import ReadoutFeatures, ridge_path

    fs, energies, forces = zip(*kept, strict=True)
    full = ReadoutFeatures(fs[0].names, fs[0].shapes, np.concatenate([f.energy for f in fs]),
                           np.concatenate([f.forces for f in fs]), np.concatenate([f.phi for f in fs]),
                           np.concatenate([f.jac for f in fs]), [z for f in fs for z in f.numbers])
    e_all, f_all = np.concatenate(energies), np.concatenate(forces)
    t0 = time.perf_counter()
    direct = ridge_path(full, e_all, f_all, lambdas=LAMBDAS)
    t_direct = time.perf_counter() - t0
    diffs = []
    for s_fit, d_fit in zip(streamed, direct, strict=True):
        pe_s, pf_s = s_fit.predict(fts)
        pe_d, pf_d = d_fit.predict(fts)
        change, scale = np.abs(s_fit.d - d_fit.d).max(), np.abs(d_fit.d).max()
        diffs.append(dict(lam=s_fit.lam, d_abs=float(change), d_rel=float(change / scale) if scale else None,
                          energy_mev=float(np.abs(pe_s - pe_d).max() * 1e3),
                          forces_mev_a=float(np.abs(pf_s - pf_d).max() * 1e3)))
    return dict(solve_in_memory_s=t_direct, fit_differences=diffs)


def _bytes(acc):
    return sum(m.nbytes for m in (acc._e, acc._f) if m is not None)


def _study(program, mol, args):
    import torch

    from bench.suite import _file_hash, _peak_rss_bytes
    from turbomace.readout_fit import RidgeAccumulator, readout_features

    train_file = os.path.join(args.data, f"rmd17_{mol}_train_01.npz")
    test_file = os.path.join(args.data, f"rmd17_{mol}_test_01.npz")
    train_rows, val_rows, test_rows = range(args.frames), range(950, 1000), range(96)
    seen, v_ids, s_ids = (_indices(train_file, train_rows), _indices(train_file, val_rows), _indices(test_file, test_rows))
    if seen & v_ids or seen & s_ids or v_ids & s_ids:
        raise RuntimeError(f"{mol}: overlapping MD17 frame ids between the sets")
    options = dict(device=args.device, batch_size=args.batch_size, dtype=getattr(torch, args.dtype),
                   orientation=args.orientation, seed_block=args.seed_block, capture=args.capture)
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    peak_block = 0

    def extract(atoms):
        nonlocal peak_block
        f = readout_features(program, atoms, **options)
        if not all(v is not None and np.isfinite(v).all() for v in (f.energy, f.forces, f.phi, f.jac)):
            raise RuntimeError(f"{mol}: non-finite readout features")
        peak_block = max(peak_block, f.phi.nbytes + f.jac.nbytes)
        return f

    def held_out(path, indices, keep=False):
        acc = RidgeAccumulator()
        block = args.block if args.stream_only else len(indices)
        for i in range(0, len(indices), block):
            atoms, e, forces = _load(path, indices[i:i + block])
            f = extract(atoms)
            acc.add(f, e, forces)
            if keep:
                return acc, f
            del f
        return acc, None

    start_wall = time.perf_counter()
    valid, _ = held_out(train_file, val_rows)
    test, fts = held_out(test_file, test_rows, keep=not args.stream_only)
    setup = time.perf_counter() - start_wall
    acc = RidgeAccumulator()
    curve, kept = [], []
    t_feat = t_fold = t_solve = 0.0
    design_bytes = 0
    for start in range(0, args.frames, args.block):
        atoms, e, forces = _load(train_file, train_rows[start:start + args.block])
        if cuda:
            torch.cuda.synchronize(args.device)
        t0 = time.perf_counter()
        f = extract(atoms)
        if cuda:
            torch.cuda.synchronize(args.device)
        t1 = time.perf_counter()
        acc.add(f, e, forces)
        t2 = time.perf_counter()
        fits = acc.path(LAMBDAS)
        validation = valid.path_errors(fits)
        scores = _score(validation)
        if not np.isfinite(scores).all():
            raise RuntimeError(f"{mol}: non-finite validation score")
        index = int(np.argmin(scores))
        best = fits[index]
        t3 = time.perf_counter()
        t_feat += t1 - t0
        t_fold += t2 - t1
        t_solve += t3 - t2
        design_bytes += f.phi.nbytes + f.jac.nbytes
        if not args.stream_only:
            kept.append((f, e, forces))
        v, t = {name: float(values[index]) for name, values in validation.items()}, test.errors(best)
        if not np.isfinite(_score(t)):
            raise RuntimeError(f"{mol}: non-finite test score")
        curve.append(dict(frames=acc.structures, seconds=t_feat + t_fold + t_solve, features_s=t_feat,
                          wall_s=time.perf_counter() - start_wall, fold_s=t_fold, solve_s=t_solve,
                          record_s=f.record_seconds, directions=f.orientation, pilots=f.sweep_timings,
                          lam=best.lam, norm_d=best.norm, valid_rmse=[v["energy"] * 1e3, v["forces"] * 1e3],
                          test_rmse=[t["energy"] * 1e3, t["forces"] * 1e3], score=float(min(scores))))
        del f
    threshold = args.target_score if args.target_score is not None else 1.1 * curve[-1]["score"]
    target = next((c for c in curve if c["score"] <= threshold), None)
    t0 = time.perf_counter()
    streamed = acc.path(LAMBDAS)
    t_stream = time.perf_counter() - t0
    row = dict(molecule=mol, block=args.block, curve=curve, target_score=threshold, held_out_setup_s=setup,
               time_to_target=None if target is None else {k: target[k] for k in
                                                           ("frames", "seconds", "wall_s", "valid_rmse", "test_rmse")},
               solve_streamed_s=t_stream, accumulator_bytes=_bytes(acc), held_out_bytes=_bytes(valid) + _bytes(test),
               max_block_feature_bytes=peak_block, in_memory_feature_bytes=design_bytes,
               retained_training_feature_bytes=design_bytes if kept else 0,
               torch_peak_bytes=torch.cuda.max_memory_allocated(args.device) if cuda else None,
               train_sha256=_file_hash(train_file), test_sha256=_file_hash(test_file))
    if kept:
        row.update(_direct(kept, fts, streamed))
    row["process_peak_rss_bytes"] = _peak_rss_bytes()
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--molecules", nargs="+", default=["ethanol", "malonaldehyde", "uracil"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--frames", type=int, default=950, help="training frames, from the start of the train file")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--orientation", choices=("auto", "weights", "coordinates", "timed"), default="auto")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    p.add_argument("--seed-block", type=int, default=1)
    p.add_argument("--capture", action="store_true", help="record each batch's derivative block on CUDA")
    p.add_argument("--stream-only", action="store_true", help="discard each design block and omit the in-memory fit")
    p.add_argument("--target-score", type=float, help="common validation threshold, energy MSE plus force-component MSE")
    p.add_argument("--json")
    args = p.parse_args(argv)
    if min(args.frames, args.block, args.batch_size, args.seed_block) < 1 or args.frames > 950:
        p.error("counts must be positive and --frames at most 950")
    if args.target_score is not None and not 0 <= args.target_score < np.inf:
        p.error("--target-score must be finite and non-negative")
    if args.capture and not args.device.startswith("cuda"):
        p.error("--capture requires CUDA")

    import torch
    from bench.suite import _file_hash, _source_metadata
    from turbomace.program import Program

    metadata = {}
    if args.json:
        metadata = dict(model_sha256=_file_hash(args.model), source=_source_metadata(), stream_sha256=_file_hash(__file__))
    program = Program.load(args.model)
    rows = []
    for mol in args.molecules:
        row = _study(program, mol, args)
        rows.append(row)
        for item in row["curve"]:
            print(mol, item, flush=True)
        print(mol, {k: v for k, v in row.items() if k not in ("curve", "fit_differences")}, flush=True)
        if "fit_differences" in row:
            print(mol, "largest difference streamed vs in memory:",
                  max(row["fit_differences"], key=lambda x: x["forces_mev_a"]), flush=True)
    if args.json:
        settings = {k: v for k, v in vars(args).items() if k not in ("data", "json")}
        with open(args.json, "w") as fh:
            json.dump(dict(**settings, **metadata, torch=str(torch.__version__), lambdas=LAMBDAS, rows=rows),
                      fh, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
