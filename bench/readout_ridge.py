"""Ridge fits of a model's final readouts against Adam on the same readouts, on rMD17 molecules (#803).

``python -m bench.readout_ridge MODEL.tmace DATA_DIR [--molecules ethanol malonaldehyde uracil] [--device cuda]``

``DATA_DIR`` holds the rMD17 NPZ files of split 01 (``rmd17_<molecule>_{train,test}_01.npz``, from
https://github.com/andersx/rmd17-npz; revised energies and forces, kcal/mol, converted to eV). Per molecule, as in
#803: train-file frames [0, 64) fit, [64, 96) validate, test-file frames [0, 96) evaluate; the original MD17 frame
ids of the three sets are checked to be disjoint. Compared, each with one fitted offset for the molecule's
stoichiometry:

- offset only;
- ridge on the readout weights (``turbomace.readout_fit``), the penalty chosen from 1e-10 ... 10 by decades;
- full-batch Adam on the same centred objective from cached normal products (rates 1e-4 ... 0.03, checkpoints
  20 ... 1000 steps).

Both choices minimise validation energy MSE + force-component MSE. Reports test MAE (meV per molecule, meV/Angstrom
per component), the chosen setting, |d|, the design's condition number, feature and solve times, and the largest
difference between the predictions and the exported program evaluated by the engine (CPU, fp64, exact radial).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

KCAL = 0.0433641153087705  # eV per kcal/mol
LAMBDAS = [10.0 ** k for k in range(-10, 2)]
RATES = [1e-4, 1e-3, 1e-2, 3e-2]
CHECKPOINTS = [20, 50, 100, 200, 500, 1000]


def _load(path, rows):
    from ase import Atoms

    d = np.load(path)
    z = d["nuclear_charges"].astype(int)
    atoms = [Atoms(numbers=z, positions=d["coords"][i]) for i in rows]
    return atoms, d["energies"][rows] * KCAL, d["forces"][rows].reshape(-1, 3) * KCAL, d["old_indices"][rows]


def _mae(f, fit_or_none, e_ref, f_ref, d=None, offset=0.0):
    if fit_or_none is not None:
        e, frc = fit_or_none.predict(f)
    else:
        e = f.energy + f.phi @ d + offset
        frc = f.forces + (f.jac @ d).reshape(-1, 3)
    return float(np.abs(e - e_ref).mean() * 1e3), float(np.abs(frc - f_ref).mean() * 1e3), e, frc


def _score(f, e, frc, e_ref, f_ref):
    return float(np.mean((e - e_ref) ** 2) + np.mean((frc - f_ref) ** 2))


def _adam(train, e_ref, f_ref, val, ve, vf):
    """Full-batch Adam on |A d - b|^2 (energy rows centred: the stoichiometry offset eliminated)."""
    S, M3 = len(e_ref), f_ref.size
    phi_c = train.phi - train.phi.mean(0)
    r_e = (e_ref - train.energy) - (e_ref - train.energy).mean()
    A = np.vstack([phi_c / np.sqrt(S), train.jac / np.sqrt(M3)])
    b = np.concatenate([r_e / np.sqrt(S), (f_ref - train.forces).reshape(-1) / np.sqrt(M3)])
    AtA, Atb = A.T @ A, A.T @ b
    best = None
    for rate in RATES:
        d = np.zeros(A.shape[1])
        m = np.zeros_like(d)
        v = np.zeros_like(d)
        for step in range(1, CHECKPOINTS[-1] + 1):
            g = 2 * (AtA @ d - Atb)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            d = d - rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            if step in CHECKPOINTS:
                offset = float(np.mean(e_ref - train.energy - train.phi @ d))
                e = val.energy + val.phi @ d + offset
                frc = val.forces + (val.jac @ d).reshape(-1, 3)
                s = _score(val, e, frc, ve, vf)
                if best is None or s < best[0]:
                    best = (s, rate, step, d.copy(), offset)
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--molecules", nargs="+", default=["ethanol", "malonaldehyde", "uracil"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch

    from turbomace import TurboMACE
    from turbomace.program import Program
    from turbomace.readout_fit import apply_fit, readout_features, readout_weights, ridge_path

    program = Program.load(a.model)
    names = readout_weights(program)
    print("readouts:", {n: tuple(np.asarray(program.tensors[n]).shape) for n in names}, flush=True)
    engine = None
    rows = []
    for mol in a.molecules:
        tr, te_, tf, tid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(0, 64))
        va, ve, vf, vid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(64, 96))
        ts, se, sf, sid = _load(os.path.join(a.data, f"rmd17_{mol}_test_01.npz"), range(0, 96))
        assert not (set(tid) & set(vid) or set(tid) & set(sid) or set(vid) & set(sid)), "frames shared"
        if a.device.startswith("cuda"):
            torch.cuda.synchronize(a.device)
            torch.cuda.reset_peak_memory_stats(a.device)
        t0 = time.perf_counter()
        ftr = readout_features(program, tr, device=a.device, batch_size=a.batch_size)
        fva = readout_features(program, va, device=a.device, batch_size=a.batch_size)
        fts = readout_features(program, ts, device=a.device, batch_size=a.batch_size)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize(a.device)
        t_feat = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(a.device) / 2 ** 20 if a.device.startswith("cuda") else None
        # offset only
        off = float(np.mean(te_ - ftr.energy))
        off_e, off_f, _, _ = _mae(fts, None, se, sf, d=np.zeros(ftr.phi.shape[1]), offset=off)
        # ridge path from one SVD
        t0 = time.perf_counter()
        fits = ridge_path(ftr, te_, tf, LAMBDAS)
        t_solve = time.perf_counter() - t0
        scores = [_score(fva, *fit.predict(fva), ve, vf) for fit in fits]
        fit = fits[int(np.argmin(scores))]
        r_e, r_f, pe, pf = _mae(fts, fit, se, sf)
        # Adam control
        t0 = time.perf_counter()
        s, rate, steps, d_adam, off_adam = _adam(ftr, te_, tf, fva, ve, vf)
        t_adam = time.perf_counter() - t0
        a_e, a_f, _, _ = _mae(fts, None, se, sf, d=d_adam, offset=off_adam)
        # the exported program on the engine, against the ridge predictions
        if engine is None:
            engine = lambda q: TurboMACE(q, radial="exact")  # noqa: E731
        model = engine(apply_fit(program, fit, ftr))
        out = [model.compute(x) for x in ts]
        de = max(abs(o["energy"] - e) for o, e in zip(out, pe))
        df = float(np.abs(np.concatenate([o["forces"] for o in out]) - pf).max())
        row = dict(molecule=mol, atoms=len(tr[0]), offset_only=[off_e, off_f], adam=[a_e, a_f], ridge=[r_e, r_f],
                   lam=fit.lam, norm_d=fit.norm, condition=fit.condition, adam_rate=rate, adam_steps=steps,
                   adam_norm_d=float(np.linalg.norm(d_adam)), feature_seconds=t_feat, solve_seconds=t_solve,
                   adam_seconds=t_adam, feature_peak_mib=peak, export_energy_diff=float(de), export_force_diff=df,
                   val_scores={f"{fit_.lam:.0e}": sc for fit_, sc in zip(fits, scores)})
        rows.append(row)
        print(f"{mol}: offset {off_e:.2f}/{off_f:.2f}  Adam {a_e:.2f}/{a_f:.2f} (lr {rate}, {steps} steps)  "
              f"ridge {r_e:.2f}/{r_f:.2f} (lambda {fit.lam:.0e}, |d| {fit.norm:.1f}, cond {fit.condition:.1e})  "
              f"features {t_feat:.1f} s, solve {t_solve * 1e3:.1f} ms, export diff {de:.1e} eV / {df:.1e} eV/A",
              flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(device=a.device, torch=torch.__version__, readouts=names, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
