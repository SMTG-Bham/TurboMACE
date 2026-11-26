"""MBAR barrier precision at matched force cost on replicated two-atom umbrella ladders (#526).

Run from the checkout with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 and
`python -m bench.pimd_exchange`. Add `--gated` for a radial double well whose
angular coordinate relaxes slowly near the barrier. Independent equilibrium
starts and a direct finite-bead shell integral are available for the gated case.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from turbomace.pimd import PILE, DistanceRestraint, ReplicaExchange, pimd
from turbomace.pimd.analysis import free_energy_profile, harmonic_bias

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from support.pimd_helpers import PairDoubleWell

from bench.pimd_exchange_gate import GatedDoubleWell, barrier_reference, equilibrium_paths


def measure(steps, groups, beads, interval, seed, barrier, kappa, gated=False, n_windows=8):
    centres = np.linspace(0.8, 2.2, n_windows)
    # Put the barrier and outer well at the centres of fixed, equal-width bins.
    edges = np.arange(0.85, 2.16, 0.1)
    all_centres = np.tile(centres, groups)
    windows = [Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]]) for r in all_centres]
    starts = None
    if gated:
        atoms = Atoms("HHe")
        starts = equilibrium_paths(centres, groups, beads, kappa, barrier, seed+1, atoms.get_masses())
        windows = [Atoms("HHe", positions=q.mean(0)) for q in starts]
    ladders = np.arange(len(windows)).reshape(groups, len(centres)).tolist()
    exchange = ReplicaExchange(interval=interval, groups=ladders)
    report = {}
    barriers = []
    for name, swaps in (("ordinary", None), ("exchange", exchange)):
        potential = (GatedDoubleWell if gated else PairDoubleWell)(v0=barrier)
        start = time.perf_counter()
        runs = pimd(windows, potential, beads=beads, temperature=300., steps=steps, seed=seed,
                    timestep=0.5, init="classical", initial_beads=starts, thermostat=PILE(tau=20),
                    bias=DistanceRestraint(0, 1, all_centres, kappa), exchange=swaps,
                    trajectory_interval=5, log_interval=steps)
        wall = time.perf_counter() - start
        values, flips = [], []
        for group in ladders:
            series = []
            for i in group:
                r = runs[i]
                if r.failed:
                    raise RuntimeError(f"walker {i} failed")
                positions = r.trajectory[r.trajectory_steps > steps // 3]
                separation = positions[:, 1] - positions[:, 0]
                series.append(np.linalg.norm(separation, axis=1))
                if gated and abs(all_centres[i] - 1.5) < .11:
                    positive = separation[:, 2] > 0
                    flips.append(np.count_nonzero(positive[1:] != positive[:-1]))
            # Each ladder gives one independent barrier. Keep correlated frames for the
            # point estimate and use the across-ladder uncertainty for the comparison.
            profile = free_energy_profile(series, harmonic_bias(centres, kappa), 300., bins=edges,
                                          decorrelate=False, n_bootstrap=0)
            b, w = (np.argmin(abs(profile.grid - r)) for r in (1.5, 2.0))
            values.append(float(profile.free_energy[b] - profile.free_energy[w]))
        values = np.asarray(values)
        if not np.isfinite(values).all():
            raise RuntimeError("empty barrier or well bin; increase sampling")
        barriers.append(values)
        report[name] = dict(barrier_eV=float(np.mean(values)), se_eV=float(np.std(values, ddof=1)/np.sqrt(groups)),
                            batch_force_calls=potential.calls, seconds=wall)
        if gated:
            if flips:
                report[name]["mean_central_window_sign_changes"] = float(np.mean(flips))
        if swaps is not None:
            attempted, accepted = np.sum([r.exchanges for r in runs], axis=0)
            report[name]["accepted_fraction"] = float(accepted/attempted)
    if gated:
        report["shell_integral"] = barrier_reference(edges, beads, barrier, windows[0].get_masses(), seed+2)
    if report["exchange"]["batch_force_calls"] != report["ordinary"]["batch_force_calls"]:
        raise RuntimeError("unequal force-call budgets")
    a, b = barriers
    rng = np.random.default_rng(seed)
    idx = rng.integers(groups, size=(4000, groups))
    ratio = np.std(b[idx], axis=1, ddof=1) / np.std(a[idx], axis=1, ddof=1)
    report["comparison"] = dict(se_ratio=float(np.std(b)/np.std(a)),
                                ratio_ci95=np.quantile(ratio[np.isfinite(ratio)], [.025, .975]).tolist(),
                                paired_difference_eV=float(np.mean(b-a)),
                                paired_difference_se_eV=float(np.std(b-a, ddof=1)/np.sqrt(groups)))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--groups", type=int, default=24)
    p.add_argument("--beads", type=int, default=4)
    p.add_argument("--barrier", type=float, default=.15, help="physical barrier height (eV)")
    p.add_argument("--kappa", type=float, help="window stiffness in eV/Å² (ordinary 2, gated 6)")
    p.add_argument("--gated", action="store_true", help="orientationally gated radial barrier with equilibrium starts")
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--n-windows", type=int, default=8)
    p.add_argument("--seed", type=int, default=105)
    args = p.parse_args()
    if args.kappa is None:
        args.kappa = 6.0 if args.gated else 2.0
    if args.kappa <= 0 or args.barrier <= 0 or args.beads < 1 or args.n_windows < 2:
        p.error("need positive stiffness and barrier, at least one bead and at least two windows")
    if not 1 <= args.interval <= args.steps:
        p.error("the swap interval must be between one step and the run length")
    if args.groups < 4 or args.steps < 30:
        p.error("need at least four independent ladders and 30 steps")
    torch.set_num_threads(1)
    print(json.dumps(dict(settings=vars(args), **measure(**vars(args))), indent=2))
