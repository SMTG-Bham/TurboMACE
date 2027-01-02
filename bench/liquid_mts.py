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


class _BrokenMolecule(ValueError):
    """The projected step moved outside the fitted water topology."""


def _arms(x, lengths):
    triples = x.reshape(-1, 3, 3)
    arms = triples[:, 1:] - triples[:, :1]
    arms -= lengths * np.rint(arms / lengths)
    return arms


class _WaterTerms:
    """Symmetric intramolecular stretch and bend energy on intact O,H,H triples.

    Coordinates are the sum and difference of the O-H distances and the H-H
    distance. Interchanging the hydrogens negates just the second coordinate.
    Use powers through degree four, even in that coordinate, without a constant.
    """

    def __init__(self, numbers, lengths):
        order = 4
        if not len(numbers) or list(numbers) != [8, 1, 1] * (len(numbers) // 3):
            raise ValueError("the water fit requires ordered O,H,H triples")
        if np.min(lengths) <= 2.8:
            raise ValueError("the cell must be wider than two 1.4 Å O-H bonds")
        self.lengths = lengths
        self.exponents = np.array([(i, j, k) for i in range(order + 1) for j in range(0, order + 1, 2)
                                   for k in range(order + 1) if 1 <= i + j + k <= order])
        self.deriv = np.maximum(0, self.exponents[None] - np.eye(3, dtype=int)[:, None])
        self.basis, self.columns = np.unique(np.vstack((self.exponents, *self.deriv)), axis=0, return_inverse=True)
        self.columns = self.columns.reshape(4, -1)

    def set_coefficients(self, coeff):
        # Evaluate each distinct monomial once. Rows carry energy and the three derivatives.
        self.maps = np.zeros((4, len(self.basis)))
        self.maps[0, self.columns[0]] = coeff
        for i, exponent in enumerate(self.exponents.T, 1):
            np.add.at(self.maps[i], self.columns[i], 10 * exponent * coeff)

    def features(self, x, arms=None):
        if arms is None:
            arms = _arms(x, self.lengths)
        d = np.concatenate((arms, arms[:, 1:] - arms[:, :1]), axis=1)
        lengths = np.linalg.norm(d, axis=2)
        r, s, t = lengths.T
        if not (np.all((lengths[:, :2] > .6) & (lengths[:, :2] < 1.4)) and np.all(t > .5)):
            raise _BrokenMolecule("water fit outside its intact O,H,H geometry")
        unit = d / lengths[:, :, None]
        coords = np.array([r + s - 1.94, r - s, t - 1.52]) * 10
        square = coords * coords
        powers = np.stack([np.ones_like(coords), coords, square, coords * square, square * square])
        i, j, k = self.basis.T
        return powers[i, 0] * powers[j, 1] * powers[k, 2], unit

    @staticmethod
    def forces(gradient, unit):
        dsum, ddiff, dhh = gradient
        a, b, c = unit.transpose(1, 0, 2)
        ga = (dsum + ddiff)[..., None] * a
        gb = (dsum - ddiff)[..., None] * b
        gc = dhh[..., None] * c
        return np.stack((ga + gb, gc - ga, -gb - gc), axis=-2)

    def design(self, x, *, arms=None):
        terms, unit = self.features(x, arms)
        grad = terms[self.columns[1:]] * self.exponents.T[:, :, None] * 10
        return self.forces(grad, unit).reshape(len(self.exponents), -1).T

    def evaluate(self, x, *, arms=None):
        terms, unit = self.features(x, arms)
        values = self.maps @ terms
        return float(values[0].sum()), self.forces(values[1:], unit).reshape(x.shape)


class _WaterSites:
    """Linear intermolecular sites, with the transpose for Cartesian forces."""

    def __init__(self, offsets):
        offsets = np.asarray(offsets, dtype=float)
        if offsets.shape != (2,) or not np.isfinite(offsets).all():
            raise ValueError("use two finite water site offsets")
        o, h = offsets
        self.weights = np.array([[1 - 2*o, o, o], [-h, 1 + h, 0.], [-h, 0., 1 + h]])

    def positions(self, x, arms):
        # Both O-H arms start at the same periodic copy of the oxygen.
        sites = x[::3, None] + self.weights[:, 1:] @ arms
        return sites.reshape(x.shape)

    def forces(self, values):
        # Also transform every column of the linear fit before training.
        return (self.weights.T @ values.reshape(len(values) // 3, 3, -1)).reshape(values.shape)


class PairPotential:
    """One cubic radial force spline per unordered element pair, integrated to get its energy.

    The last three control points are zero. Force and its first two derivatives
    vanish at the cutoff. The fit only needs the projectors onto Cartesian
    forces. No energy offsets or labels are used.
    """

    def __init__(self, atoms, cutoff, intervals=32, *, water=False, all_images=False, water_sites=None):
        self.lengths = np.diag(atoms.cell.array)
        if not np.array_equal(atoms.cell.array, np.diag(self.lengths)) or not atoms.pbc.all():
            raise ValueError("need a periodic axis-aligned orthorhombic cell")
        limit = self.lengths.min() if all_images else self.lengths.min() / 2
        if not np.isfinite(self.lengths).all() or not 0 < cutoff <= limit:
            bound = "the shortest side" if all_images else "half the shortest side"
            raise ValueError(f"cutoff must be positive and at most {bound}")
        self.shifts = None
        if cutoff > self.lengths.min() / 2:
            self.masks = np.arange(8)
            self.bits = 1 << np.arange(3)
            self.shifts = ((self.masks[:, None] & self.bits) != 0) * self.lengths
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
        self.sites = _WaterSites(water_sites) if water_sites is not None else None
        self.water = _WaterTerms(self.numbers, self.lengths) if water or self.sites is not None else None
        if self.water is not None:
            # The polynomial already handles all three edges of each molecule.
            self.groups = [(a[a // 3 != b // 3], b[a // 3 != b // 3]) for a, b in self.groups]
        self.splines = None
        self.left = self.knots[3:-4]
        self.first, self.second = (np.concatenate(indices) for indices in zip(*self.groups))
        self.kind = np.repeat(np.arange(len(self.groups)), [len(a) for a, _ in self.groups])

    def _distances(self, d):
        """Return pair indices, translated vectors and lengths, once per image in range."""
        d -= np.rint(d / self.lengths) * self.lengths
        if self.shifts is not None:
            # At most one other image per axis is strictly closer than a
            # box side. From the nearest copy it lies across the origin.
            eligible = (self.lengths - np.abs(d) < self.cutoff) @ self.bits
            pair, mask = np.nonzero((eligible[:, None] & self.masks) == self.masks)
            d = d[pair]
            d -= np.copysign(self.shifts[mask], d)
        r = np.linalg.norm(d, axis=1)
        if not np.all((r >= 1.e-10) & np.isfinite(r)):
            raise ValueError("coincident atoms or nonfinite distance")
        keep = r < self.cutoff
        return (pair[keep] if self.shifts is not None else keep), d[keep], r[keep]

    def _pairs(self, x):
        """One distance pass for all species, in the order of the fitted splines."""
        if x.shape != (len(self.numbers), 3):
            raise ValueError("expected one position per atom")
        arms = None
        if self.sites is not None:
            arms = _arms(x, self.lengths)
            x = self.sites.positions(x, arms)
        keep, d, r = self._distances(x[self.first] - x[self.second])
        return self.first[keep], self.second[keep], self.kind[keep], d, r, arms

    def _design(self, positions):
        positions = np.asarray(positions, dtype=float)
        i, j, kind, d, r, arms = self._pairs(positions)
        n, columns = self.intervals, self.intervals * len(self.groups)
        matrix = np.zeros((*positions.shape, columns))
        if len(r):
            # A cubic spline touches at most four columns. Drop the fixed zeros
            # at the cutoff before expanding the weights to Cartesian forces.
            weights = BSpline.design_matrix(r, self.knots, 3)
            active = weights.indices < n
            pair = np.repeat(np.arange(len(r)), np.diff(weights.indptr))[active]
            column = n * kind[pair] + weights.indices[active]
            values = (d / r[:, None])[pair] * weights.data[active, None]
            # Accumulate all first endpoints before all second endpoints,
            # including repeated images, just as in the dense per-species fit.
            index = np.concatenate((i[pair] * columns + column, j[pair] * columns + column))
            for axis, value in enumerate(np.concatenate((values, -values)).T):
                totals = np.bincount(index, value, minlength=len(positions) * columns)
                matrix[:, axis] = totals.reshape(-1, columns)
        if self.sites is not None:
            matrix = self.sites.forces(matrix)
        matrix = matrix.reshape(-1, matrix.shape[-1])
        if self.water is not None:
            matrix = np.concatenate((matrix, self.water.design(positions, arms=arms)), axis=1)
        return matrix

    def fit(self, trajectories, *, change_weight=4., ridge=1.e-4):
        """Solve a small regularised least squares problem, streaming frames in time order."""
        if not (0 <= change_weight < np.inf and 0 < ridge < np.inf):
            raise ValueError("need nonnegative change_weight and positive ridge")
        pairs = self.intervals * len(self.groups)
        size = pairs + (len(self.water.exponents) if self.water is not None else 0)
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
        coeff = np.linalg.solve(normal, rhs)
        if self.water is not None:
            self.water.set_coefficients(coeff[pairs:])
        pieces = []
        for row in coeff[:pairs].reshape(-1, self.intervals):
            force = BSpline(self.knots, np.pad(row, (0, 3)), 3)
            primitive = force.antiderivative()
            # On an interval the force is exactly cubic. Use its integral for the energy
            # so all species share one distance pass and one lookup per pair.
            shift = primitive(self.cutoff) - primitive(self.left)
            pieces.append(np.column_stack((shift, force(self.left), force(self.left, nu=1),
                                           force(self.left, nu=2) / 2, force(self.left, nu=3) / 6)))
        self.splines = np.stack(pieces)
        return self

    def check(self, atoms):
        if not (np.array_equal(atoms.numbers, self.numbers)
                and np.array_equal(atoms.cell.array, np.diag(self.lengths)) and atoms.pbc.all()):
            raise ValueError("need the same ordered atoms and periodic cell")

    def __call__(self, positions):
        return self._evaluate(positions, with_energy=True)

    def forces(self, positions):
        """Only the gradient is needed for inner kicks and force diagnostics."""
        return self._evaluate(positions, with_energy=False)

    def _evaluate(self, positions, *, with_energy):
        if self.splines is None:
            raise ValueError("fit the inner potential first")
        positions = np.asarray(positions, dtype=float)
        i, j, kind, d, r, arms = self._pairs(positions)
        interval = np.searchsorted(self.left, r, side="right") - 1
        x = r - self.left[interval]
        shift, a, b, c, e = self.splines[kind, interval].T
        f = a + x * (b + x * (c + x * e))
        if with_energy:
            energy = np.sum(shift - x * (a + x * (b / 2 + x * (c / 3 + x * (e / 4)))))
        value = (f / r)[:, None] * d
        forces = np.zeros_like(positions)
        np.add.at(forces, i, value)
        np.add.at(forces, j, -value)
        if self.sites is not None:
            forces = self.sites.forces(forces)
        if self.water is not None:
            intra, correction = self.water.evaluate(positions, arms=arms)
            if with_energy:
                energy += intra
            forces += correction
        return (float(energy), forces) if with_energy else forces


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


def _inner_forces(inner):
    """Keep energy-and-force callables usable as reference potentials."""
    if isinstance(inner, PairPotential):
        return inner.forces
    return lambda x: inner(x)[1]


def diagnostic(inner, frames, ratios=(2, 3, 4, 6, 8)):
    inner.check(frames.atoms)
    evaluate = _inner_forces(inner)
    prediction = np.array([evaluate(x) for x in frames.positions])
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


def _measure_samples(evaluator, positions):
    times = []
    evaluator(positions[0])
    for x in positions:
        start = perf_counter()
        evaluator(x)
        times.append(perf_counter() - start)
    return times


def _measure(evaluator, positions):
    return float(np.median(_measure_samples(evaluator, positions)))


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
    inner_s = _measure(_inner_forces(inner), positions)
    return dict(outer_us=1.e6 * outer_s, inner_us=1.e6 * inner_s,
                upper_speedup={str(m): outer_s / (inner_s + outer_s / m) for m in ratios})


def _start(frames, velocities, hydrogen_mass):
    """Use the last held-out frame. Remove translation and preserve total kinetic energy under HMR."""
    atoms = frames.atoms.copy()
    atoms.positions[:] = frames.positions[-1]
    if velocities.shape != atoms.positions.shape or not np.isfinite(velocities).all():
        raise ValueError("velocities must be the final (atoms, 3) frame in ASE units")
    mass = atoms.get_masses()
    v = velocities - np.average(velocities, axis=0, weights=mass)
    if hydrogen_mass is not None:
        from turbomace.md import repartition_masses

        atoms = repartition_masses(atoms, hydrogen_mass=hydrogen_mass)
        new = atoms.get_masses()
        kinetic = (mass[:, None] * v**2).sum()
        v *= np.sqrt(mass / new)[:, None]
        v -= np.average(v, axis=0, weights=new)
        if kinetic:
            v *= np.sqrt(kinetic / (new[:, None] * v**2).sum())
    atoms.set_velocities(v)
    return atoms


def _integrate(atoms, full, inner, dt_fs, m, steps):
    """Symmetric residual kicks around m inner Verlet steps. Store endpoint energies and velocities."""
    from ase import units

    if inner is None and m != 1:
        raise ValueError("direct Verlet has no inner loop")
    start = perf_counter()
    h = units.fs * dt_fs
    mass = atoms.get_masses()[:, None]
    x, v = atoms.positions.copy(), atoms.get_velocities()
    positions, velocities = [x.copy()], [v.copy()]
    energy, f = full(x)
    total = [energy + .5 * np.sum(mass * v**2)]
    cheap = _inner_forces(inner) if inner else None
    fast = cheap(x) if inner else f
    unsafe = None
    for _ in range(steps):
        if inner:
            v += .5 * m * h * (f - fast) / mass
        for _ in range(m):
            v += .5 * h * fast / mass
            x += h * v
            if inner:
                try:
                    fast = cheap(x)
                except _BrokenMolecule:
                    unsafe = len(positions)  # first unsafe inner step, counted from one
                    del positions[1 + m * (len(total) - 1):]
                    break
            else:
                energy, fast = full(x)
            positions.append(x.copy())
            v += .5 * h * fast / mass
        if unsafe is not None:
            break
        if inner:
            energy, f = full(x)
            v += .5 * m * h * (f - fast) / mass
        velocities.append(v.copy())
        total.append(energy + .5 * np.sum(mass * v**2))
        # Abort large excursions even if the caller has looser tolerances.
        if not abs(total[-1] - total[0]) < .02 * len(atoms):
            break
    elapsed = perf_counter() - start
    delta = (np.asarray(total) - total[0]) * 1000 / len(atoms)
    passed = unsafe is None and np.isfinite(delta).all() and np.max(np.abs(delta)) < 20.
    output = dict(positions=np.array(positions), velocities=np.array(velocities), total_ev=np.array(total),
                  mass=mass[:, 0], cell=atoms.cell.array, numbers=atoms.numbers, inner_fs=dt_fs, m=m)
    drift = np.polyfit(np.arange(len(delta)) * dt_fs * m * .001, delta, 1)[0] if passed else None
    summary = dict(seconds=elapsed, outer_steps=len(delta) - 1, completed=bool(passed),
                   drift_mev_atom_ps=float(drift) if passed else None,
                   excursion_mev_atom=float(np.max(np.abs(delta))) if np.isfinite(delta).all() else None)
    if unsafe is not None:
        summary["unsafe_water_step"] = output["unsafe_water_step"] = unsafe
    return summary, output


def _sweep(args, initial, inner, model, k):
    full = _outer(model, initial)
    dt = args.inner_fs
    # Verify the limiting case before timing. No trajectories share a mutable initial state.
    check, one = _integrate(initial, full, inner, dt, 1, 12)
    control, ref = _integrate(initial, full, None, dt, 1, 12)
    if not check["completed"] or not control["completed"]:
        raise ValueError("m=1 energy guard failed")
    for field in ("positions", "velocities", "total_ev"):
        np.testing.assert_allclose(one[field], ref[field], atol=1.e-9, rtol=1.e-11)
    cases = [("full", q) for q in args.full_ratios] + [("split", q) for q in args.ratios]
    runs = {}
    for i in np.random.default_rng(1021 + k).permutation(len(cases)):
        mode, q = cases[i]
        direct = mode == "full"
        steps = round(args.nve_fs / (q * dt))
        result, output = _integrate(initial, full, None if direct else inner,
                                    dt * q if direct else dt, 1 if direct else q, steps)
        np.savez(args.output / f"{mode}-{k}-{q}.npz", **output, study_json=args.study_json,
                 start=k, mode=mode, ratio=q)
        runs[f"{mode}-{q}"] = result
    return dict(duration_fs=args.nve_fs, inner_fs=dt, hydrogen_mass=args.hydrogen_mass,
                study_sha256=hashlib.sha256(args.study_json.encode()).hexdigest(), runs=runs)


def _study_json(args):
    """Keep independent starts from the same fit together even if files move."""
    from bench.suite import _file_hash

    plan = dict(model_sha256=_file_hash(args.model), train_sha256=[_file_hash(p) for p in args.train],
                test_sha256=[_file_hash(p) for p in args.test], cutoff=args.cutoff, intervals=args.intervals,
                water=args.water, water_sites=args.water_sites, all_images=args.all_images,
                change_weight=args.change_weight,
                inner_fs=args.inner_fs, duration_fs=args.nve_fs,
                hydrogen_mass=args.hydrogen_mass, full_ratios=args.full_ratios, ratios=args.ratios)
    return json.dumps(plan, sort_keys=True, allow_nan=False)


def _fit_options(parser):
    parser.add_argument("--cutoff", required=True, type=float, help="fitted pair cutoff in Angstrom")
    parser.add_argument("--intervals", type=int, default=32)
    parser.add_argument("--change-weight", type=float, default=4.)
    parser.add_argument("--all-images", action="store_true",
                        help="include all pair images for cutoffs up to the shortest box side instead of half")
    parser.add_argument("--water", action="store_true",
                        help="replace intramolecular splines by a symmetric quartic on intact O,H,H triples")
    parser.add_argument("--water-sites", type=float, nargs=2, metavar=("A", "B"),
                        help="shift O by A times the sum of its O-H vectors and each H by B times its own "
                             "(implies --water)")


def _fit_checked(args, parser, *, device="cpu"):
    """Share held-out split and full-force label checks between the two studies."""
    training = [Trajectory.read(path) for path in args.train]

    def identity(series):
        return hashlib.sha256(np.ascontiguousarray(series.positions)).digest()

    seen = {identity(series) for series in training}
    if len(seen) != len(training):
        parser.error("duplicate training trajectory")
    if args.water_sites is not None:
        args.water = True
    inner = PairPotential(training[0].atoms, args.cutoff, args.intervals, water=args.water,
                          all_images=args.all_images, water_sites=args.water_sites)
    start = perf_counter()
    inner.fit(training, change_weight=args.change_weight)
    fit_s = perf_counter() - start
    # Screen all splits before accepting any measurements.
    held_out = [Trajectory.read(path) for path in args.test]
    for holdout in held_out:
        key = identity(holdout)
        if key in seen:
            parser.error("trajectory positions repeated in another file")
        seen.add(key)
    model = None
    if args.model:
        from turbomace import load
        model = load(args.model, device=device, precision="fp64", num_threads=1)
        for frames in training + held_out:
            evaluate = _outer(model, frames.atoms)
            for i in (0, len(frames.positions) // 2, -1):
                np.testing.assert_allclose(evaluate(frames.positions[i])[1], frames.forces[i],
                                           rtol=1.e-8, atol=1.e-8, err_msg="check outer model and saved labels")
    return inner, fit_s, held_out, model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, nargs="+")
    parser.add_argument("--test", required=True, type=Path, nargs="+")
    _fit_options(parser)
    parser.add_argument("--model", help="fp64 outer model for timing and label checks")
    parser.add_argument("--output", required=True, type=Path, help="directory for per-component .npz files")
    parser.add_argument("--ratios", nargs="+", type=int, default=[2, 3, 4, 6, 8])
    parser.add_argument("--calls", type=int, default=64)
    parser.add_argument("--nve-fs", type=float, help="also run NVE from the final held-out state for this time")
    parser.add_argument("--inner-fs", type=float, help="inner step and direct reference step")
    parser.add_argument("--full-ratios", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--hydrogen-mass", type=float, help="repartition H masses in amu in every NVE arm")
    args = parser.parse_args(argv)
    inputs = {p.resolve() for p in args.train + args.test}
    if len(inputs) != len(args.train) + len(args.test):
        parser.error("use distinct trajectory files for training and testing")
    if args.model:
        inputs.add(Path(args.model).resolve())
    if any((args.output / f"residual-{i}.npz").resolve() in inputs for i in range(len(args.test))):
        parser.error("output path would overwrite an input")
    if min(args.calls, *args.ratios, *args.full_ratios) < 1:
        parser.error("calls and time step ratios must be positive")
    if args.nve_fs is not None:
        if not args.model or not args.inner_fs or not 0 < args.inner_fs <= args.nve_fs < np.inf:
            parser.error("NVE requires --model, --inner-fs and a finite positive duration")
        # Ratios name files on disk. Repeating one silently replaces the earlier trial.
        for mode, ratios in (("full", args.full_ratios), ("split", args.ratios)):
            if len(set(ratios)) != len(ratios):
                parser.error(f"expected distinct {mode} ratios")
            for q in ratios:
                steps = args.nve_fs / (args.inner_fs * q)
                if steps < 1 or abs(round(steps) - steps) > 1.e-9:
                    parser.error("NVE duration must be divisible by every outer step")
                if any((args.output / f"{mode}-{i}-{q}.npz").resolve() in inputs for i in range(len(args.test))):
                    parser.error("NVE output path would overwrite an input")
    elif args.hydrogen_mass is not None or args.inner_fs is not None:
        parser.error("--hydrogen-mass and --inner-fs require --nve-fs")
    inner, fit_s, held_out, model = _fit_checked(args, parser)
    if args.nve_fs is not None:
        # Record the effective fit, including the quartic implied by --water-sites.
        args.study_json = _study_json(args)
    args.output.mkdir(exist_ok=True, parents=True)
    for k, (path, holdout) in enumerate(zip(args.test, held_out, strict=True)):
        report, arrays = diagnostic(inner, holdout, args.ratios)
        if args.model:
            report.update(force_cost(inner, holdout, model, args.ratios, args.calls))
        if args.nve_fs is not None:
            with np.load(path, allow_pickle=False) as data:
                if "velocities" not in data:
                    parser.error("NVE needs final velocities in each held-out file")
                initial = _start(holdout, data["velocities"], args.hydrogen_mass)
            report.update(_sweep(args, initial, inner, model, k))
        np.savez(args.output / f"residual-{k}.npz", **arrays)
        print(json.dumps(dict(test=str(path), fit_s=fit_s, train=list(map(str, args.train)),
                              intervals=args.intervals, cutoff=args.cutoff, change_weight=args.change_weight,
                              water=args.water, water_sites=args.water_sites, all_images=args.all_images,
                              **report), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
