"""Noise of the mean-force labels: the replica estimators against ``centroid_forces`` on an anharmonic trap (#534).

``python -m bench.mean_force_variance [--beads 8 16 32] [--quartic 0 0.5 2] [--temperature 300] [--walkers 64]
[--steps 20000] [--json OUT]``

A hydrogen atom in the separable trap ``V = sum_c (k/2 x_c^2 + a x_c^4)`` (``k`` = 5 eV/A^2, ``a`` = ``--quartic``
eV/A^4), sampled by :func:`turbomace.pimd.pimd` (Trotter, the default thermostat, ``--walkers`` independent walkers
in one batch, every bead saved every 10 steps after a fifth of the run). For every frame and Cartesian axis (the
three are independent and identical, so they are pooled):

* ``centroid``: the bead-averaged force at the frame, :attr:`~turbomace.pimd.PIMDResult.centroid_forces`, the label
  of :func:`~turbomace.pimd.coarse_graining.export_centroid_forces`; its coordinate is the centroid;
* ``replica, bead``, ``replica, average`` and ``replica, harmonic optimum``:
  :func:`~turbomace.pimd.coarse_graining.replica_mean_force` with replica 0 and weights ``e_0`` (bead 0's force and
  springs), all ones, and the weights that cancel the noise exactly for the harmonic trap of curvature ``k`` (as in
  ``tests/pimd/test_pimd_coarse_graining.py``); their coordinate is bead 0;
* ``replica, run curvature``: the same weights for the run's mean curvature ``<-F . q> / <q . q>`` over every saved
  bead, one number measured from the run itself;
* ``replica, fitted``: :func:`~turbomace.pimd.coarse_graining.fit_replica_weights`, the weights that minimise the
  label's mean square (a least-squares fit needing no coordinate bins), cross-fitted: fitted on the even walkers for
  the odd ones and the reverse.

A label ``y`` estimates a mean force ``E[y | x]`` at its coordinate ``x``: the centroid's potential of mean force for
``centroid``, the quantum density's for the replica labels, so the targets differ. What force matching pays for is
the label's **noise** ``E[Var(y | x)]``, estimated as the mean variance about a straight line fitted within each of
50 equal-count bins of ``x``. Beside it are the **signal** ``Var(E[y | x])`` between the bins and the **correction
signal**, the same for ``y - F(x)`` with ``F`` the trap's force: what a correction potential fitted to the labels has
to represent. What curvature of the target remains within a bin still counts as noise: it is what the zero-noise
labels show at ``a = 0``. Errors are the spread over four groups of walkers. ``frames x walkers x 3`` samples per
row, correlated in time.
"""

from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np

K = 5.0  # eV/A^2


class Trap:
    """``k/2 x^2 + a x^4`` per Cartesian component about the origin: a stand-in for a model on the CPU in fp64."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"
    r_max = 0.1  # no pairs

    def __init__(self, k, a):
        self.k, self.a = k, a
        self.engine = SimpleNamespace(set_present_elements=lambda els: None)

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)

    def force(self, x):
        return -self.k * x - 4 * self.a * x ** 3

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        e = (0.5 * self.k * positions ** 2 + self.a * positions ** 4).sum(1)
        f = self.force(positions)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


def optimal_weights(beads, temperature, mass, k):
    """Weights cancelling the noise of the replica label exactly in the harmonic trap of curvature ``k``."""
    from turbomace import units

    spring = mass * (beads * temperature * units.kB / units.hbar) ** 2
    a = np.arccosh(1 + k / (2 * spring))
    return np.cosh((beads / 2 - np.arange(beads)) * a) / np.cosh(beads / 2 * a)


def noise_and_signal(x, y, bins=50):
    """``E[Var(y | x)]`` and ``Var(E[y | x])`` over equal-count bins of ``x``: the noise is the mean variance about a
    straight line fitted in each bin (so the target's slope across a bin does not count as noise), the signal the
    variance of the bin means. Small samples get fewer bins, at least ten values each."""
    bins = max(1, min(bins, len(x) // 10))
    order = np.argsort(x)
    xs, ys = np.array_split(x[order], bins), np.array_split(y[order], bins)
    means = np.array([g.mean() for g in ys])
    sizes = np.array([len(g) for g in ys], dtype=float)
    within = np.array([np.sum((v - np.polyval(np.polyfit(u, v, 1), u)) ** 2) / (len(v) - 2)
                       for u, v in zip(xs, ys)])
    noise = float(np.dot(sizes, within) / sizes.sum())
    signal = float(np.dot(sizes, (means - np.dot(sizes, means) / sizes.sum()) ** 2) / sizes.sum())
    return noise, signal


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--beads", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--quartic", type=float, nargs="+", default=[0.0, 0.5, 2.0])
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--walkers", type=int, default=64)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--json")
    a = p.parse_args(argv)
    from ase import Atoms

    from turbomace.pimd import pimd
    from turbomace.pimd.coarse_graining import fit_replica_weights, replica_mean_force

    rows = []
    for quartic in a.quartic:
        model = Trap(K, quartic)
        for beads in a.beads:
            atoms = Atoms("H", positions=[[0.05, -0.03, 0.02]])
            mass = atoms.get_masses()
            t0 = time.perf_counter()
            runs = pimd([atoms.copy() for _ in range(a.walkers)], model, beads=beads, temperature=a.temperature,
                        steps=a.steps, trajectory_interval=10, beads_in_trajectory=True, init="free", seed=534)
            seconds = time.perf_counter() - t0
            if any(r.failed for r in runs):
                raise RuntimeError("a walker failed")
            kept = [r.trajectory[r.trajectory_steps >= a.steps // 5] for r in runs]
            curvature = (sum(float(np.sum(-q * model.force(q))) for q in kept)
                         / sum(float(np.sum(q * q)) for q in kept))
            weights = {"replica, bead": np.eye(beads)[0], "replica, average": np.ones(beads),
                       "replica, harmonic optimum": optimal_weights(beads, a.temperature, mass[0], K),
                       "replica, run curvature": optimal_weights(beads, a.temperature, mass[0], curvature)}
            halves = [np.concatenate(kept[h::2]) for h in (0, 1)]
            fitted = [fit_replica_weights(q, model.force(q), mass, a.temperature) for q in halves]
            samples = {name: [] for name in ["centroid", *weights, "replica, fitted"]}
            for i, r in enumerate(runs):
                keep = r.trajectory_steps >= a.steps // 5
                q = r.trajectory[keep]  # [frames, beads, 1, 3]
                fc = np.asarray(r.centroid_forces)[keep]  # [frames, 1, 3]
                samples["centroid"].append((q.mean(1)[:, 0].ravel(), fc[:, 0].ravel()))
                f = model.force(q)
                for name, w in [*weights.items(), ("replica, fitted", fitted[1 - i % 2])]:
                    y = replica_mean_force(q, f, mass, a.temperature, w, replica=0)
                    samples[name].append((q[:, 0, 0].ravel(), y[:, 0].ravel()))
            row = dict(quartic=quartic, beads=beads, k=K, curvature=curvature, temperature=a.temperature,
                       walkers=a.walkers, fitted_weights=[w.tolist() for w in fitted],
                       run_curvature_weights=weights["replica, run curvature"].tolist(),
                       steps=a.steps, seconds=seconds, samples=int(sum(len(x) for x, _ in samples["centroid"])))
            for name, parts in samples.items():
                x = np.concatenate([u for u, _ in parts])
                y = np.concatenate([v for _, v in parts])
                noise, signal = noise_and_signal(x, y)
                correction = noise_and_signal(x, y - model.force(x))[1]
                groups = np.array_split(np.arange(len(parts)), 4)
                spread = [noise_and_signal(np.concatenate([parts[i][0] for i in g]),
                                           np.concatenate([parts[i][1] for i in g]))[0] for g in groups]
                row[name] = dict(noise=noise, noise_error=float(np.std(spread, ddof=1) / 2), signal=signal,
                                 correction_signal=correction, coordinate_std=float(x.std()))
            rows.append(row)
            print(f"a={quartic:g} P={beads}: {row['samples']} samples, {seconds:.0f} s; (eV/A)^2 noise, signal, "
                  "correction signal: " + "; ".join(
                      f"{n} {row[n]['noise']:.3g}±{row[n]['noise_error']:.1g}, {row[n]['signal']:.3g}, "
                      f"{row[n]['correction_signal']:.3g}" for n in samples), flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
