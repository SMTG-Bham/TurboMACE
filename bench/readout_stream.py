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
between the two fits' weight changes and test predictions.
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


def _load(path, rows):
    from ase import Atoms

    d = np.load(path)
    rows = list(rows)
    z = d["nuclear_charges"].astype(int)
    atoms = [Atoms(numbers=z, positions=d["coords"][i]) for i in rows]
    return atoms, d["energies"][rows] * KCAL, d["forces"][rows].reshape(-1, 3) * KCAL, d["old_indices"][rows]


def _score(err):
    return err["energy"] ** 2 + err["forces"] ** 2


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--molecules", nargs="+", default=["ethanol", "malonaldehyde", "uracil"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--frames", type=int, default=950, help="training frames, from the start of the train file")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--json")
    a = p.parse_args(argv)
    if a.frames > 950:
        p.error("--frames is at most 950 (frames [950, 1000) validate)")
    import torch

    from turbomace.program import Program
    from turbomace.readout_fit import RidgeAccumulator, readout_features, ridge_path

    program = Program.load(a.model)
    sync = (lambda: torch.cuda.synchronize()) if a.device.startswith("cuda") else (lambda: None)
    rows = []
    for mol in a.molecules:
        train_file = os.path.join(a.data, f"rmd17_{mol}_train_01.npz")
        va, ve, vf, vid = _load(train_file, range(950, 1000))
        ts, se, sf, sid = _load(os.path.join(a.data, f"rmd17_{mol}_test_01.npz"), range(0, 96))
        feats = lambda atoms: readout_features(program, atoms, device=a.device, batch_size=a.batch_size)  # noqa: E731
        valid, test = RidgeAccumulator(), RidgeAccumulator()
        valid.add(feats(va), ve, vf)
        fts = feats(ts)
        test.add(fts, se, sf)
        acc = RidgeAccumulator()
        curve, kept = [], []
        t_feat = t_fold = t_solve = 0.0
        seen = set()
        for start in range(0, a.frames, a.block):
            tr, te_, tf, tid = _load(train_file, range(start, min(start + a.block, a.frames)))
            seen |= set(int(i) for i in tid)
            sync(); t0 = time.perf_counter()
            f = feats(tr)
            sync(); t1 = time.perf_counter()
            acc.add(f, te_, tf)
            t2 = time.perf_counter()
            fits = acc.path(LAMBDAS)
            scores = [_score(valid.errors(fit)) for fit in fits]
            best = fits[int(np.argmin(scores))]
            t3 = time.perf_counter()
            t_feat, t_fold, t_solve = t_feat + t1 - t0, t_fold + t2 - t1, t_solve + t3 - t2
            kept.append((f, te_, tf))
            v, t = valid.errors(best), test.errors(best)
            curve.append(dict(frames=acc.structures, seconds=t_feat + t_fold + t_solve, features_s=t_feat,
                              fold_s=t_fold, solve_s=t_solve, lam=best.lam, norm_d=best.norm,
                              valid_rmse=[v["energy"] * 1e3, v["forces"] * 1e3],
                              test_rmse=[t["energy"] * 1e3, t["forces"] * 1e3], score=float(min(scores))))
            print(mol, curve[-1], flush=True)
        v_ids, s_ids = set(int(i) for i in vid), set(int(i) for i in sid)
        if seen & v_ids or seen & s_ids or v_ids & s_ids:
            raise RuntimeError(f"{mol}: overlapping MD17 frame ids between the sets")
        final = curve[-1]["score"]
        target = next(c for c in curve if c["score"] <= 1.1 * final)
        # the same rows in memory: concatenated features, ridge_path
        from turbomace.readout_fit import ReadoutFeatures

        fs = [k[0] for k in kept]
        full = ReadoutFeatures(fs[0].names, fs[0].shapes, np.concatenate([f.energy for f in fs]),
                               np.concatenate([f.forces for f in fs]), np.concatenate([f.phi for f in fs]),
                               np.concatenate([f.jac for f in fs]), [z for f in fs for z in f.numbers])
        e_all = np.concatenate([k[1] for k in kept])
        f_all = np.concatenate([k[2] for k in kept])
        t0 = time.perf_counter()
        direct = ridge_path(full, e_all, f_all, lambdas=LAMBDAS)
        t_direct = time.perf_counter() - t0
        t0 = time.perf_counter()
        streamed = acc.path(LAMBDAS)
        t_stream = time.perf_counter() - t0
        diffs = []
        for s_fit, d_fit in zip(streamed, direct):
            pe_s, pf_s = s_fit.predict(fts)
            pe_d, pf_d = d_fit.predict(fts)
            diffs.append(dict(lam=s_fit.lam, d_rel=float(np.abs(s_fit.d - d_fit.d).max() / np.abs(d_fit.d).max()),
                              energy_mev=float(np.abs(pe_s - pe_d).max() * 1e3),
                              forces_mev_a=float(np.abs(pf_s - pf_d).max() * 1e3)))
        held = full.phi.nbytes + full.jac.nbytes
        acc_bytes = acc._e.nbytes + acc._f.nbytes
        row = dict(molecule=mol, block=a.block, curve=curve,
                   time_to_target=dict(frames=target["frames"], seconds=target["seconds"],
                                       valid_rmse=target["valid_rmse"], test_rmse=target["test_rmse"]),
                   solve_streamed_s=t_stream, solve_in_memory_s=t_direct, accumulator_bytes=acc_bytes,
                   in_memory_feature_bytes=held, fit_differences=diffs)
        print(mol, {k: v for k, v in row.items() if k not in ("curve", "fit_differences")}, flush=True)
        print(mol, "largest difference streamed vs in memory:",
              max(diffs, key=lambda x: x["forces_mev_a"]), flush=True)
        rows.append(row)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, torch=torch.__version__, block=a.block, lambdas=LAMBDAS, rows=rows), fh,
                      indent=1)


if __name__ == "__main__":
    main()
