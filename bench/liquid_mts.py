"""Measure whether a cheap conservative split is worth testing in liquid MD (#1021).

Fit to force components and their changes in consecutive frames of separate
training trajectories. Never difference across a trajectory boundary. Reserve
independent trajectories for reporting error, spectral leakage and cost.
The small-cell reference uses all pairs, periodic orthorhombic boxes and one
CPU. A favourable force-call bound only warrants a stability test.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms
from scipy.interpolate import BSpline


@dataclass
class Trajectory:
    atoms: Atoms
    dt_fs: float
    positions: np.ndarray
    forces: np.ndarray

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as data:
            x, f = (np.asarray(data[key], dtype=float) for key in ("positions", "forces"))
            dt = float(data["dt_fs"])
            numbers, cell = data["numbers"], data["cell"]
        if x.ndim != 3 or x.shape != (len(x), len(numbers), 3) or x.shape != f.shape or len(x) < 4:
            raise ValueError("need at least four matching (atoms, 3) position and force frames")
        if not (np.isfinite(x).all() and np.isfinite(f).all() and 0 < dt < np.inf):
            raise ValueError("need finite trajectories and positive finite dt_fs")
        return cls(Atoms(numbers=numbers, cell=cell, pbc=True, positions=x[0]), dt, x, f)


class PairPotential:
    """One cubic radial force spline per unordered element pair, integrated to get its energy.

    The last three control points are zero. Force and its first two derivatives
    vanish at the cutoff. The fit only needs the projectors onto Cartesian
    forces. No energy offsets or labels are used.
    """

    def __init__(self, atoms, cutoff, intervals=32):
        self.lengths = np.diag(atoms.cell.array)
        if not np.array_equal(atoms.cell.array, np.diag(self.lengths)) or not atoms.pbc.all():
            raise ValueError("need a periodic axis-aligned orthorhombic cell")
        if not np.isfinite(self.lengths).all() or not 0 < cutoff <= self.lengths.min() / 2:
            raise ValueError("cutoff must be positive and at most half the shortest side")
        if len(atoms) < 2 or intervals < 2:
            raise ValueError("need two or more atoms and intervals")
        self.numbers = atoms.numbers.copy()
        self.cutoff = cutoff
        self.knots = np.arange(-3, intervals + 4) * (cutoff / intervals)
        self.knots[-4] = cutoff
        self.intervals = intervals
        i, j = np.triu_indices(len(atoms), k=1)
        keys = np.sort(np.column_stack((atoms.numbers[i], atoms.numbers[j])), axis=1)
        pairs, ids = np.unique(keys, axis=0, return_inverse=True)
        ids = ids.ravel()
        self.groups = [(i[ids == k], j[ids == k]) for k in range(len(pairs))]
        self.splines = None

    def _pairs(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self.numbers), 3):
            raise ValueError("expected one position per atom")
        for i, j in self.groups:
            d = x[i] - x[j]
            d -= np.rint(d / self.lengths) * self.lengths
            r = np.linalg.norm(d, axis=1)
            if np.any(r < 1.e-10) or not np.isfinite(r).all():
                raise ValueError("coincident atoms or nonfinite distance")
            keep = r < self.cutoff
            yield i[keep], j[keep], r[keep], d[keep] / r[keep, None]

    def _design(self, positions):
        n = self.intervals
        matrix = np.zeros((*positions.shape, n * len(self.groups)))
        for k, (i, j, r, unit) in enumerate(self._pairs(positions)):
            if not len(i):
                continue
            weights = BSpline.design_matrix(r, self.knots, 3).toarray()[:, :n]
            part = matrix[:, :, k*n:(k+1)*n]
            values = unit[:, :, None] * weights[:, None, :]
            np.add.at(part, i, values)
            np.add.at(part, j, -values)
        return matrix.reshape(-1, matrix.shape[-1])

    def fit(self, trajectories, *, change_weight=4., ridge=1.e-4):
        """Solve a small regularised least squares problem, streaming frames in time order."""
        if not (0 <= change_weight < np.inf and 0 < ridge < np.inf):
            raise ValueError("need nonnegative change_weight and positive ridge")
        size = self.intervals * len(self.groups)
        normal, rhs = np.eye(size) * ridge, np.zeros(size)
        frames = 0
        for batch in trajectories:
            self.check(batch.atoms)
            previous = None
            for x, forces in zip(batch.positions, batch.forces, strict=True):
                design, f = self._design(x), forces.ravel()
                normal += design.T @ design
                rhs += design.T @ f
                if previous is not None and change_weight:
                    diff = design - previous[0]
                    normal += change_weight * (diff.T @ diff)
                    rhs += change_weight * (diff.T @ (f - previous[1]))
                previous = design, f
                frames += 1
        if not frames:
            raise ValueError("no training frames")
        coeff = np.linalg.solve(normal, rhs).reshape(-1, self.intervals)
        self.splines = []
        for row in coeff:
            force = BSpline(self.knots, np.pad(row, (0, 3)), 3)
            primitive = force.antiderivative()
            self.splines.append((force, primitive, float(primitive(self.cutoff))))
        return self

    def check(self, atoms):
        if not (np.array_equal(atoms.numbers, self.numbers)
                and np.array_equal(atoms.cell.array, np.diag(self.lengths)) and atoms.pbc.all()):
            raise ValueError("need the same ordered atoms and periodic cell")

    def __call__(self, positions):
        if self.splines is None:
            raise ValueError("fit the inner potential first")
        energy, forces = 0., np.zeros_like(positions, dtype=float)
        for (i, j, r, unit), (f, primitive, shift) in zip(self._pairs(positions), self.splines, strict=True):
            value = f(r)[:, None] * unit
            np.add.at(forces, i, value)
            np.add.at(forces, j, -value)
            energy += np.sum(shift - primitive(r))
        return float(energy), forces


def _component_spectrum(series):
    """One-sided mean-square spectrum and normalised covariance for each atom and axis."""
    n = len(series)
    z = series - np.mean(series, axis=0)
    hann = np.hanning(n)
    power = np.abs(np.fft.rfft(hann[:, None, None] * z, axis=0))**2
    power *= 2 / (n * (hann @ hann))
    power[0] /= 2
    if not n % 2:
        power[-1] /= 2
    # Pad to avoid correlating the last frames with the first.
    fft = np.fft.rfft(z, n=2*n, axis=0)
    c = np.fft.irfft(np.abs(fft)**2, n=2*n, axis=0)[:n//2] / n
    acf = np.divide(c, c[:1], out=np.zeros_like(c), where=c[:1] > 0)
    return power, acf


def diagnostic(inner, frames, ratios=(2, 3, 4, 6, 8)):
    inner.check(frames.atoms)
    prediction = np.array([inner(x)[1] for x in frames.positions])
    residual = frames.forces - prediction
    power, acf = _component_spectrum(residual)
    full, _ = _component_spectrum(frames.forces)
    freq = np.fft.rfftfreq(len(residual), frames.dt_fs)
    # Peak, tail and RMS refer to absolute Cartesian components in eV / Angstrom.
    def rms(a):
        return float(np.sqrt(np.mean(a**2)))

    def ratio(x, y):
        return float(x / y) if y > 0 else None

    # A long residual kick undersamples frequencies above its own Nyquist limit.
    leakage = {}
    for m in ratios:
        fast = freq >= .5 / (m * frames.dt_fs)
        leakage[str(m)] = ratio(power[fast].sum(), full[fast].sum())
    summary = dict(frames=len(residual), dt_fs=frames.dt_fs,
                   full_rms=rms(frames.forces), residual_rms=rms(residual),
                   change_rms_ratio=ratio(rms(np.diff(residual, axis=0)), rms(np.diff(frames.forces, axis=0))),
                   high_band_power_ratio=leakage,
                   p999_abs=float(np.quantile(np.abs(residual), .999)),
                   max_abs=float(np.abs(residual).max()),
                   lag1_acf=float(acf[1].mean()))
    return summary, dict(residual=residual, frequency_per_fs=freq, power=power, full_power=full,
                         lag_fs=np.arange(len(acf)) * frames.dt_fs, acf=acf)


def _measure(evaluator, positions):
    times = []
    evaluator(positions[0])
    for x in positions:
        start = perf_counter()
        evaluator(x)
        times.append(perf_counter() - start)
    return float(np.median(times))


def _outer(model, reference):
    atoms = reference.copy()

    def evaluate(x):
        atoms.positions[:] = x
        result = model.compute(atoms, forces=True, stress=False)
        return float(np.asarray(result["energy"]).item()), result["forces"]

    return evaluate


def force_cost(inner, frames, model, ratios, samples):
    """Time both calls and report the best possible speed relative to full Verlet at the inner dt."""
    full = _outer(model, frames.atoms)
    positions = frames.positions[:samples]
    outer_s = _measure(full, positions)
    inner_s = _measure(inner, positions)
    return dict(outer_us=1.e6 * outer_s, inner_us=1.e6 * inner_s,
                upper_speedup={str(m): outer_s / (inner_s + outer_s / m) for m in ratios})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, nargs="+")
    parser.add_argument("--test", required=True, type=Path, nargs="+")
    parser.add_argument("--cutoff", required=True, type=float, help="Angstrom, at most half a box side")
    parser.add_argument("--model", help="fp64 outer model for timing and label checks")
    parser.add_argument("--output", required=True, type=Path, help="directory for per-component .npz files")
    parser.add_argument("--change-weight", type=float, default=4.)
    parser.add_argument("--intervals", type=int, default=32)
    parser.add_argument("--ratios", nargs="+", type=int, default=[2, 3, 4, 6, 8])
    parser.add_argument("--calls", type=int, default=64)
    args = parser.parse_args(argv)
    inputs = {p.resolve() for p in args.train + args.test}
    if any((args.output / f"residual-{i}.npz").resolve() in inputs for i in range(len(args.test))):
        parser.error("output path would overwrite an input trajectory")
    if len(inputs) != len(args.train) + len(args.test):
        parser.error("use distinct trajectory files for training and testing")
    if min(args.calls, *args.ratios) < 1:
        parser.error("calls and time step ratios must be positive")
    training = [Trajectory.read(path) for path in args.train]

    def identity(series):
        return hashlib.sha256(np.ascontiguousarray(series.positions)).digest()

    seen = {identity(series) for series in training}
    if len(seen) != len(training):
        parser.error("duplicate training trajectory")
    inner = PairPotential(training[0].atoms, args.cutoff, args.intervals)
    start = perf_counter()
    inner.fit(training, change_weight=args.change_weight)
    fit_s = perf_counter() - start
    args.output.mkdir(exist_ok=True, parents=True)
    # Screen all splits before accepting any measurements.
    held_out = [Trajectory.read(path) for path in args.test]
    for holdout in held_out:
        key = identity(holdout)
        if key in seen:
            parser.error("trajectory positions repeated in another file")
        seen.add(key)
    if args.model:
        from turbomace import load
        model = load(args.model, device="cpu", precision="fp64", num_threads=1)
        for frames in training + held_out:
            evaluate = _outer(model, frames.atoms)
            for i in (0, len(frames.positions) // 2, -1):
                np.testing.assert_allclose(evaluate(frames.positions[i])[1], frames.forces[i],
                                           rtol=1.e-8, atol=1.e-8, err_msg="check outer model and saved labels")
    for k, (path, holdout) in enumerate(zip(args.test, held_out, strict=True)):
        report, arrays = diagnostic(inner, holdout, args.ratios)
        if args.model:
            report.update(force_cost(inner, holdout, model, args.ratios, args.calls))
        np.savez(args.output / f"residual-{k}.npz", **arrays)
        print(json.dumps(dict(test=str(path), fit_s=fit_s, train=list(map(str, args.train)),
                              intervals=args.intervals, cutoff=args.cutoff, change_weight=args.change_weight,
                              **report), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
