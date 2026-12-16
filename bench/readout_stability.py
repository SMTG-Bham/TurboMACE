"""Readout ridge fits away from their data: penalty, extrapolation and dynamics (#803, box 3).

``python -m bench.readout_stability MODEL.tmace DATA_DIR [--molecules ...] [--device cuda] [--json OUT]``

The fits are those of :mod:`bench.readout_ridge` (rMD17 split 01; train-file frames [0, 64) fit, [64, 96)
validate, test-file frames [0, 96) evaluate; penalty 1e-10 ... 10 by decades, chosen on validation energy MSE plus
force-component MSE). For each molecule this reports:

- **Penalty sweep:** for every penalty, ``|d|`` (the change of the readout weights), the validation score and the
  test MAE. The design's condition number is the ratio of its largest to smallest singular value.
- **Extrapolation (no labels):** the fitted correction to the base model, ``phi d`` in energy (centred over the set)
  and ``J d`` in forces, on the test frames and on test frames whose displacement from the mean training geometry is
  scaled by 1.5 and 2 after aligning each frame to it (stretched bonds and angles well outside the 500 K sampling).
  The ratio of its RMS to that on the test frames measures how fast the fit's change grows away from the data; rMD17
  has no labels there.
- **Dynamics:** Langevin NVT (friction 0.01/fs, 0.5 fs) at 500 K and 1000 K from test frames, ``--replicas``
  copies per program, with the base model, the selected fit and two stronger penalties (1e-4, 1e-2), in chunks of
  ``--chunk`` steps. After each chunk every replica is compared with its start's covalent graph (ASE natural cutoffs
  × 1.2), with hysteresis so that hot bond vibrations do not count: a bond is lost beyond 1.6× and a new one forms
  below 1.0× the sum of the covalent radii. A replica stops at the first chunk with a lost or new bond (both are
  recorded) or that the engine reports as failed (non-finite forces). ``last_intact_ps`` is the last check it
  passed. Also NVE from the 500 K test frames for the same programs (``--nve-steps 0``: none): drift of the
  conserved energy, meV per atom per ps, from a linear fit per replica.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn's packaged constants on PyTorch >= 2.6

from bench.readout_ridge import LAMBDAS, _load, _score

STRONGER = (1e-4, 1e-2)
SCALES = (1.0, 1.5, 2.0)


BREAK, FORM = 1.6, 1.0  # bond broken beyond 1.6x, new bond below 1.0x the sum of the covalent radii


def _bonds(atoms, scale=1.2):
    from ase.neighborlist import natural_cutoffs, neighbor_list

    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=scale))
    return frozenset((int(a), int(b)) for a, b in zip(i, j) if a < b)


def _graph_changes(atoms, bonds):
    """Bonds of the start lost (longer than BREAK x the covalent sum) and pairs newly bonded (shorter than FORM x),
    so that bond vibrations, however hot, change nothing."""
    from ase.data import covalent_radii

    r = covalent_radii[atoms.numbers]
    d = atoms.get_all_distances()
    s = r[:, None] + r[None, :]
    n = len(atoms)
    lost = {b for b in bonds if d[b] > BREAK * s[b]}
    formed = {(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in bonds and d[i, j] < FORM * s[i, j]}
    return lost, formed


def _aligned(x, ref):
    """``x`` centred and rotated onto the centred ``ref`` (Kabsch, proper rotations only)."""
    x = x - x.mean(0)
    u, _, vt = np.linalg.svd(x.T @ ref)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return x @ (u @ vt)


def _stretched(frames, ref, scale):
    """Frames whose displacement from the centred reference geometry ``ref``, after removing translation and
    rotation, is multiplied by ``scale``."""
    out = []
    for at in frames:
        x = _aligned(at.positions, ref)
        y = ref + scale * (x - ref)
        b = at.copy()
        b.positions = y
        out.append(b)
    return out


def _correction(f, fit):
    de = f.phi @ fit.d
    df = (f.jac @ fit.d).reshape(-1, 3)
    return float(np.sqrt(np.mean((de - de.mean()) ** 2))), float(np.sqrt(np.mean(df ** 2)))


def _dynamics(program, starts, temperature, steps, chunk, device, seed, ensemble):
    from turbomace.md import MD

    md = MD(program, ensemble=ensemble, timestep=0.5, seed=seed, noise="hash", log_interval=20, device=device,
            radial="exact")
    graphs = [_bonds(a) for a in starts]
    alive = [True] * len(starts)
    survived = [0] * len(starts)
    changes = [None] * len(starts)  # (bonds lost, bonds formed) at the first changed check
    current = [a.copy() for a in starts]
    logs = [[] for _ in starts]
    t0 = time.perf_counter()
    done = 0
    while done < steps and any(alive):
        n = min(chunk, steps - done)
        idx = [i for i in range(len(starts)) if alive[i]]
        res = md.run([current[i] for i in idx], steps=done + n, first_step=done, temperature=temperature,
                     structure_ids=idx)
        for i, r in zip(idx, res):
            logs[i].append(r.log)
            lost, formed = (None, None) if r.failed else _graph_changes(r.atoms, graphs[i])
            if r.failed or lost or formed:
                alive[i] = False
                if r.failed:
                    changes[i] = "engine failure"
                else:
                    sym = r.atoms.get_chemical_symbols()
                    name = lambda b: f"{sym[b[0]]}{b[0]}-{sym[b[1]]}{b[1]}"  # noqa: E731
                    changes[i] = (sorted(map(name, lost)), sorted(map(name, formed)))
                continue
            current[i] = r.atoms
            survived[i] = done + n
        done += n
    return survived, changes, logs, time.perf_counter() - t0


def _drift(logs, n_atoms):
    """Slope of the conserved energy, meV per atom per ps, per replica (0.5 fs steps)."""
    out = []
    for parts in logs:
        log = np.concatenate(parts)
        t = log["step"] * 0.5e-3
        out.append(float(np.polyfit(t, log["conserved"], 1)[0] / n_atoms * 1e3))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--molecules", nargs="+", default=["ethanol", "malonaldehyde", "uracil"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--replicas", type=int, default=16)
    p.add_argument("--steps", type=int, default=20000, help="NVT steps per run (0.5 fs)")
    p.add_argument("--nve-steps", type=int, default=10000, help="NVE steps per run (0: no NVE runs)")
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--temperatures", type=float, nargs="+", default=[500.0, 1000.0])
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch

    from turbomace.md import NVE, NVT, Langevin
    from turbomace.program import Program
    from turbomace.readout_fit import apply_fit, readout_features, ridge_path

    program = Program.load(a.model)
    rows = []
    for mol in a.molecules:
        tr, te_, tf, tid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(0, 64))
        va, ve, vf, vid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(64, 96))
        ts, se, sf, sid = _load(os.path.join(a.data, f"rmd17_{mol}_test_01.npz"), range(0, 96))
        assert not (set(tid) & set(vid) or set(tid) & set(sid) or set(vid) & set(sid)), "frames shared"
        feats = lambda s: readout_features(program, s, device=a.device, batch_size=a.batch_size)  # noqa: E731
        ftr, fva = feats(tr), feats(va)
        fits = ridge_path(ftr, te_, tf, LAMBDAS)
        scores = [_score(fva, *fit.predict(fva), ve, vf) for fit in fits]
        best = int(np.argmin(scores))
        ref = tr[0].positions - tr[0].positions.mean(0)
        ref = np.mean([_aligned(x.positions, ref) for x in tr], axis=0)  # mean training geometry
        sets = {s: feats(_stretched(ts, ref, s) if s != 1.0 else ts) for s in SCALES}
        sweep = []
        for fit, sc in zip(fits, scores):
            e, frc = fit.predict(sets[1.0])
            corr = {f"{s:g}": _correction(sets[s], fit) for s in SCALES}
            sweep.append(dict(lam=fit.lam, norm_d=fit.norm, val_score=sc,
                              test_mae=[float(np.abs(e - se).mean() * 1e3), float(np.abs(frc - sf).mean() * 1e3)],
                              correction_rms=corr))
            print(f"{mol} lambda {fit.lam:.0e}: |d| {fit.norm:8.1f}  val {sc:.2e}  test MAE "
                  f"{sweep[-1]['test_mae'][0]:6.2f}/{sweep[-1]['test_mae'][1]:6.2f}  correction RMS meV, meV/A "
                  + "  ".join(f"x{k} {v[0] * 1e3:.1f}/{v[1] * 1e3:.1f}" for k, v in corr.items()), flush=True)
        chosen = {"base": program, f"ridge {fits[best].lam:.0e} (selected)": apply_fit(program, fits[best], ftr)}
        for lam in STRONGER:
            k = int(np.argmin([abs(np.log10(f.lam / lam)) for f in fits]))
            chosen[f"ridge {fits[k].lam:.0e}"] = apply_fit(program, fits[k], ftr)
        starts = [ts[i] for i in np.linspace(0, len(ts) - 1, a.replicas).astype(int)]
        md_rows = []
        for name, prog in chosen.items():
            for temp in a.temperatures:
                survived, changes, _, secs = _dynamics(prog, starts, temp, a.steps, a.chunk, a.device, 1,
                                              NVT(Langevin(friction=0.01)))
                md_rows.append(dict(program=name, ensemble="NVT", temperature=temp, steps=a.steps,
                                    intact=int(sum(s == a.steps for s in survived)), replicas=len(starts),
                                    last_intact_ps=[s * 0.5e-3 for s in survived if s < a.steps],
                                    bond_changes=[c for c in changes if c is not None],
                                    seconds=secs))
                print(f"{mol} {name} NVT {temp:.0f} K: {md_rows[-1]['intact']}/{len(starts)} intact over "
                      f"{a.steps * 0.5e-3:g} ps; last intact checks {md_rows[-1]['last_intact_ps']} ps, changes "
                      f"{md_rows[-1]['bond_changes']} ({secs:.0f} s)",
                      flush=True)
            if a.nve_steps <= 0:
                continue
            survived, _, logs, secs = _dynamics(prog, starts, 500.0, a.nve_steps, a.nve_steps, a.device, 2, NVE())
            drift = _drift(logs, len(starts[0]))
            md_rows.append(dict(program=name, ensemble="NVE", temperature=500.0, steps=a.nve_steps,
                                intact=int(sum(s == a.nve_steps for s in survived)), replicas=len(starts),
                                drift_mev_atom_ps=drift, seconds=secs))
            print(f"{mol} {name} NVE: {md_rows[-1]['intact']}/{len(starts)} intact, drift median "
                  f"{np.median(drift):.3f} max |.| {np.max(np.abs(drift)):.3f} meV/atom/ps", flush=True)
        rows.append(dict(molecule=mol, atoms=len(tr[0]), condition=fits[0].condition, selected=fits[best].lam,
                         sweep=sweep, dynamics=md_rows))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(device=a.device, torch=torch.__version__, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
