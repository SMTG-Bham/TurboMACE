"""Fixed-cell stochastic self-consistent harmonic approximation for a finite crystal supercell.

The Gaussian variational functional is F_h + <V - V_h>. In mass-weighted internal coordinates its
gradients with respect to the centroid and position covariance C are -<f> and (<H_V> - D)/2, where
D is the trial dynamical matrix. Gaussian integration by parts estimates the latter from forces.
See Monacelli et al., J. Phys.: Condens. Matter 33, 363001 (2021).
"""

from dataclasses import dataclass

import numpy as np

from . import units
from ._displacement_store import _atomic_write, geometry_key, model_identity
from ._validation import count, finite, number, positive
from .model import resolve_potential
from .pimd.checkpoint import driver_record
from .pimd.crystal import HarmonicCrystal
from .pimd.instanton import _evaluate


@dataclass
class SSCHAResult:
    """Variational Helmholtz free energy (eV), sampling error and final auxiliary harmonic reference.

    `centroid_residual` (Å) is the largest proposed atomic Newton displacement and `curvature_residual`
    the relative Frobenius norm of the curvature update. `effective_samples` gives the Kish effective
    population at each iteration. `auxiliary` stores the final centroids in `atoms`, the force constants
    in eV/Å², and squared frequencies in internal units. These are the auxiliary phonons. If requested,
    `stress` and `stress_error` are symmetric Cartesian tensors in eV/Å³ using tension-positive ASE stress.
    `pressure_error` (GPa) uses the trace of each sample and includes correlations between diagonal elements.
    With `average=True`, `pooled_samples` is the final Kish count of configurations before pairing.
    `centroid_error` (Å) and `curvature_error` (relative) estimate the sampling noise of the averaged
    proposals using the same norms as the residuals. The free-energy error measures sampling within
    the fitted trial. Check independent seeds for the remaining uncertainty in the trial itself.
    """

    free_energy: float
    error: float
    auxiliary: HarmonicCrystal
    converged: bool
    iterations: int
    effective_samples: np.ndarray
    centroid_residual: float
    curvature_residual: float
    stress: np.ndarray | None = None
    stress_error: np.ndarray | None = None
    pressure_error: float | None = None
    pooled_samples: float | None = None
    centroid_error: float | None = None
    curvature_error: float | None = None


def _thermal(D, kt):
    w2, U = np.linalg.eigh(D)
    if np.any(w2 <= 0):
        raise ValueError("the SSCHA trial force constants must be stable")
    w = np.sqrt(w2)
    variance = units.hbar / (2 * w)
    vibrational = 0.5 * units.hbar * w.sum()
    if kt > 0:
        x = units.hbar * w / kt
        variance /= np.tanh(0.5 * x)
        vibrational += kt * np.log(-np.expm1(-x)).sum()
    return w2, U, variance, vibrational


def _weights(log_ratio):
    w = np.exp(log_ratio - log_ratio.max())
    w /= w.sum()
    return w, 1.0 / (w @ w)


@dataclass
class _Population:
    """Samples together with the Gaussian that generated them."""

    centre: np.ndarray
    modes: np.ndarray
    variance: np.ndarray
    z: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    norm: np.ndarray
    stress: np.ndarray | None

    def log_density(self, z):
        squared = (((z - self.centre) @ self.modes)**2 / self.variance).sum(1)
        return -0.5 * (squared + np.log(self.variance).sum())  # common normalisation cancels


def _pool(populations, basis, cart, volume):
    """Balance-heuristic weights for the final Gaussian and stress about its centroid."""
    final = populations[-1]
    z = np.concatenate([p.z for p in populations])
    energy = np.concatenate([p.energy for p in populations])
    force = np.concatenate([p.force for p in populations])
    target = final.log_density(z)
    denominator = np.log(len(final.z)) + target
    for p in populations[:-1]:
        denominator = np.logaddexp(denominator, np.log(len(p.z)) + p.log_density(z))
    weights, ess = _weights(target - denominator)
    tensors = None
    if final.stress is not None:
        corrected = []
        for p in populations:
            # Saved stress holds displacements relative to p.centre fixed. The final reference
            # differs by a constant displacement with zero mass-weighted sum. The omitted
            # translational force therefore makes no contribution to this change of virial.
            shift = ((p.centre - final.centre) @ cart).reshape(-1, 3)
            forces = (p.force @ basis.T).reshape(len(p.z), -1, 3)
            delta = np.einsum("pia,ib->pab", forces, shift) / volume
            corrected.append(p.stress + 0.5 * (delta + delta.transpose(0, 2, 1)))
        tensors = np.concatenate(corrected)
    return z, energy, force, tensors, weights, float(ess)


def _paired_statistics(values, weights, population):
    """Self-normalized estimate with one independent contribution per opposite pair."""
    mean = np.tensordot(weights, values, axes=1)
    shape = values.shape[1:]
    part = weights.reshape((-1,) + (1,) * len(shape)) * (values - mean)
    pairs = part.reshape(-1, 2, population // 2, *shape).sum(1).reshape(-1, *shape)
    n = len(pairs)
    return mean, np.sqrt((pairs**2).sum(0) * n / (n - 1))


def _update(z, force, weights, y, D, U, var, ops):
    """Undamped centroid and curvature steps, with the harmonic force as control variate."""
    u = z - y
    residual_force = force + u @ D
    force_mean = weights @ residual_force
    inv_cov = (U / var) @ U.T
    change = -(residual_force * weights[:, None]).T @ u @ inv_cov
    change = 0.5 * (change + change.T)
    if ops:
        force_mean = sum(O @ force_mean for O in ops) / len(ops)
        change = sum(O @ change @ O.T for O in ops) / len(ops)
    return np.linalg.solve(D, force_mean), change


def _symmetries(ref, B, symprec):
    if symprec is None:
        return []
    from ase.spacegroup.symmetrize import prep_symmetry

    rot, _, maps = prep_symmetry(ref.atoms, symprec=positive("symprec", symprec))
    cell = ref.atoms.cell.array.T
    modes = B.reshape(len(ref.atoms), 3, -1)
    masses = ref.atoms.get_masses()
    ops = []
    for r, mapping in zip(rot, maps):
        if not np.array_equal(masses[mapping], masses):
            continue  # retain the space-group subgroup of the isotope pattern
        rotation = cell @ r @ np.linalg.inv(cell)
        rotated = rotation @ modes[np.argsort(mapping)]
        ops.append(B.T @ rotated.reshape(B.shape))
    return ops


def sscha(reference, model, temperature=300., *, population=128, iterations=20, mixing=0.4,
          centroid_tol=1e-3, curvature_tol=0.02, reuse_fraction=0.6, symprec=None,
          seed=0, run_dir=None, max_atoms=None, stress=False, average=False):
    """Optimize the quantum Gaussian distribution at fixed cell by damped self-consistency.

    `reference` is a HarmonicCrystal. The harmonic force is a control variate for both gradients.
    `mixing` controls the damped centroid and force-constant updates. At 0 K the trial is the harmonic
    ground state. By default each fresh population is a batch of `population` independent supercells
    drawn with Philox. Reuse it while the effective population fraction is at least `reuse_fraction`.
    Stop at the requested residual tolerances or the iteration limit and evaluate the energy and
    error on an independent population.

    For lower sampling error, `average=True` draws fresh opposite pairs every iteration (even
    `population` of at least four, `reuse_fraction` ignored). Use the full iteration budget unless
    the initial trial is already stationary to roundoff. Average undamped proposals over the second
    half, then reweight all those samples and a final fresh population to the averaged Gaussian.
    Free energy and stress errors use the independent pairs. Check each pooled residual against its
    tolerance plus two standard errors of the corresponding proposal mean. Increase `population`
    and compare seeds to resolve smaller shifts. An unstable average is rejected and the last stable
    trial is returned with `converged=False`.

    `run_dir` retains each completed population,
    allowing deterministic replay after interruption. `symprec` (Å) optionally enforces the starting
    space group's isotope-preserving operations using ASE and spglib. The starting force constants must
    then already respect those operations.

    The size of the cell fixes the phonon wavevectors. The centre-of-mass translation contributes its
    analytic free-particle partition function in the same labelled-basin convention as crystal_free_energy.
    With `stress=True`, the model must provide a strain derivative. The tensor differentiates the
    variational free energy while the fractional centroids and the Cartesian trial force constants
    stay fixed. At a stationary trial this is the derivative of the optimized free energy.
    """
    if not isinstance(reference, HarmonicCrystal):
        raise TypeError("reference must be a HarmonicCrystal")
    temperature = number("temperature", temperature, positive=False, minimum=0)
    kt = units.kB * temperature
    population, iterations = count("population", population), count("iterations", iterations)
    if population < 2:
        raise ValueError("population must be at least two to estimate an error")
    if not isinstance(average, (bool, np.bool_)):
        raise TypeError("average must be a boolean")
    if average and (population < 4 or population % 2):
        raise ValueError("average=True requires an even population of at least four")
    if not isinstance(stress, (bool, np.bool_)):
        raise TypeError("stress must be a boolean")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    mixing, reuse_fraction = positive("mixing", mixing), positive("reuse_fraction", reuse_fraction)
    if mixing > 1 or reuse_fraction > 1:
        raise ValueError("mixing and reuse_fraction must be at most one")
    centroid_tol = positive("centroid_tol", centroid_tol)
    curvature_tol = positive("curvature_tol", curvature_tol)
    tm = resolve_potential(model, "sscha", needs=(("compute_torch", "engine"),))
    ref = reference
    m = ref.atoms.get_masses()
    B = ref.modes[:, 3:]
    D = np.diag(ref.omega2[3:])
    y = np.zeros(len(D))
    x0 = ref.atoms.positions.ravel()
    cart = B.T / ref.sqrt_mass
    basis = ref.sqrt_mass[:, None] * B
    translation = 0.
    if kt > 0:
        translation = -kt * (np.log(ref.atoms.get_volume()) +
                             1.5 * (np.log(kt) + np.log(m.sum() / (2 * np.pi * units.hbar**2))))
    ops = _symmetries(ref, B, symprec)
    if any(not np.allclose(O @ D @ O.T, D, rtol=1e-6, atol=1e-8 * abs(D).max()) for O in ops):
        raise ValueError("the starting force constants break the requested space-group symmetry")
    root = None
    if run_dir is not None:
        root = driver_record(run_dir, "sscha", dict(geometry=geometry_key(ref.atoms), hessian=ref.hessian,
                             model=model_identity(tm),
                             temperature=temperature, population=population, mixing=mixing, reuse_fraction=reuse_fraction,
                             centroid_tol=centroid_tol, curvature_tol=curvature_tol, seed=seed, symprec=symprec,
                             max_atoms=max_atoms, average=True if average else None))

    def draw(stream, U, variance, need_stress=False):
        rng = np.random.Generator(np.random.Philox(np.random.SeedSequence([seed, stream])))
        normal = rng.standard_normal((population // 2 if average else population, len(y)))
        if average:
            normal = np.concatenate((normal, -normal))
        z = y + (normal * np.sqrt(variance)) @ U.T
        path = root / f"population-{stream}.npz" if root else None
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["coordinates"], z):
                    raise ValueError(f"SSCHA population in {path} differs from the trial distribution")
                if not need_stress or "stress" in saved:
                    tensors = saved["stress"] if need_stress else None
                    return _Population(y.copy(), U, variance, z, saved["energy"], saved["forces"],
                                       (normal**2).sum(1), tensors)
        X = (x0 + z @ cart).reshape(population, -1, 3)
        out = _evaluate(tm, ref.atoms, X, m, max_atoms, strain=need_stress)
        energy, forces = out[:2]
        force = forces.reshape(population, -1) @ cart.T
        if not np.isfinite(energy).all() or not np.isfinite(force).all():
            raise ValueError("non-finite SSCHA population energy or force")
        tensors = None
        arrays = dict(coordinates=z, energy=energy, forces=force)
        if need_stress:
            # The model's affine derivative moves every atom with the cell. Hold its thermal
            # displacement in Cartesian coordinates instead. Free COM translation adds -kT I.
            u_cart = ((z - y) @ cart).reshape(X.shape)
            strain_energy = out[2] + np.einsum("pia,pib->pab", forces, u_cart)
            symmetric = 0.5 * (strain_energy + strain_energy.transpose(0, 2, 1))
            tensors = (symmetric - kt * np.eye(3)) / ref.atoms.get_volume()
            if not np.isfinite(tensors).all():
                raise ValueError("non-finite SSCHA population stress")
            arrays["stress"] = tensors
        if path is not None:
            _atomic_write(path, lambda stream: np.savez(stream, **arrays))
        return _Population(y.copy(), U, variance, z, energy, force, (normal**2).sum(1), tensors)

    def displacements(step):
        return np.linalg.norm((step @ cart).reshape(-1, 3), axis=1)

    samples = None
    history = []
    later = []
    # Keep running proposal means and sums of squared deviations. Only the generating
    # Gaussians and their samples are needed individually for the final reweighting.
    y_mean = D_mean = 0.
    centre_spread = curve_spread = 0.
    atom_error = 0.
    centre_error = curve_error = pooled_samples = None
    for it in range(iterations):
        w2, U, var, vibrational = _thermal(D, kt)
        collect = average and it >= iterations // 2
        if samples is not None and not average:
            norm = (((samples.z - y) @ U)**2 / var).sum(1)
            weights, ess = _weights(0.5 * (samples.norm - norm))
        if average or samples is None or ess < reuse_fraction * population:
            samples = draw(2 * it, U, var, need_stress=stress and collect)
            weights, ess = np.full(population, 1.0 / population), float(population)
        history.append(ess)
        dy, change = _update(samples.z, samples.force, weights, y, D, U, var, ops)
        centre_res = float(displacements(dy).max())
        curve_res = float(np.linalg.norm(change) / np.linalg.norm(D))
        converged = centre_res <= centroid_tol and curve_res <= curvature_tol
        if average:
            if it == 0 and converged and max(centre_res, curve_res) < 1.e-13:
                break
            if collect:
                later.append(samples)
                n = len(later)
                delta_y, delta_D = y + dy - y_mean, D + change - D_mean
                y_mean = y_mean + delta_y / n
                D_mean = D_mean + delta_D / n
                centre_spread += ((n - 1) / n) * displacements(delta_y)**2
                curve_spread += ((n - 1) / n) * np.linalg.norm(delta_D)**2
        if (converged and not average) or it + 1 == iterations:
            break
        # Bound the damping so that the new trial retains at least half the old curvature in every direction.
        whiten = (U / np.sqrt(w2)) @ U.T
        smallest = np.linalg.eigvalsh(whiten @ change @ whiten)[0]
        damping = min(mixing, -0.5 / smallest) if smallest < 0 else mixing
        y += damping * dy
        D += damping * change

    stable = True
    if later:
        n = len(later)
        stable = np.linalg.eigvalsh(D_mean)[0] > 0
        if stable:
            y, D = y_mean, D_mean
            w2, U, var, vibrational = _thermal(D, kt)
        if n > 1:
            atom_error = np.sqrt(centre_spread / (n * (n - 1)))
            centre_error = float(atom_error.max())
            curve_error = float(np.sqrt(curve_spread / (n * (n - 1))) / np.linalg.norm(D))

    # Even first-iteration convergence uses the sampled residuals to decide whether to accept the trial.
    final = draw(2 * it + 1, U, var, need_stress=stress)
    if average:
        later.append(final)
        z, energy, force, tensors, weights, pooled_samples = _pool(later, basis, cart, ref.atoms.get_volume())
        dy, change = _update(z, force, weights, y, D, U, var, ops)
        shifts = displacements(dy)
        centre_res = float(shifts.max())
        curve_res = float(np.linalg.norm(change) / np.linalg.norm(D))
        converged = bool(stable and np.all(shifts <= centroid_tol + 2 * atom_error)
                         and curve_res <= curvature_tol + 2 * (curve_error or 0.))
    else:
        z, energy, tensors = final.z, final.energy, final.stress
    u = z - y
    residual = energy - 0.5 * (u * (u @ D)).sum(1)
    tensor = tensor_error = pressure_error = None
    if average:
        mean, error = _paired_statistics(residual, weights, population)
        if stress:
            tensor, tensor_error = _paired_statistics(tensors, weights, population)
            trace = tensors.trace(axis1=1, axis2=2)
            pressure_error = float(_paired_statistics(trace, weights, population)[1] / (3 * units.GPa))
    else:
        mean, error = residual.mean(), residual.std(ddof=1) / np.sqrt(population)
        if stress:
            tensor, tensor_error = tensors.mean(0), tensors.std(0, ddof=1) / np.sqrt(population)
            pressure_error = float(tensors.trace(axis1=1, axis2=2).std(ddof=1) / (3 * units.GPa * np.sqrt(population)))
    free_energy = float(translation + vibrational + mean)
    at = ref.atoms.copy()
    at.set_positions((x0 + y @ cart).reshape(-1, 3), apply_constraint=False)
    # Get the energy at the optimized centroid so the returned reference can itself initialize a later TI.
    if np.any(y != 0):
        site_energy = float(_evaluate(tm, at, at.positions[None], m, max_atoms)[0][0])
    else:
        site_energy = ref.energy
    auxiliary = HarmonicCrystal(at, basis @ D @ basis.T, site_energy)
    return SSCHAResult(free_energy, float(error), auxiliary, converged, it + 1, np.asarray(history),
                       centre_res, curve_res, tensor, tensor_error, pressure_error, pooled_samples,
                       centre_error, curve_error)


@dataclass
class SSCHAVolumeRelaxation:
    """Last sampled SSCHA state and the sequence of volumes (Å³), pressures and errors (GPa)."""

    result: SSCHAResult
    converged: bool
    volumes: np.ndarray
    pressures: np.ndarray
    pressure_errors: np.ndarray


def relax_sscha_volume(reference, model, volume_bounds, temperature=300., *, pressure=0., pressure_tol=0.02,
                       max_steps=20, run_dir=None, **sscha_options):
    """Find the equilibrium volume minimizing F(V) + pV at fixed cell shape using bounded bisection.

    Give the two absolute volume bounds in Å³ and the target pressure and tolerance in GPa. The input
    shape and fractional sites initialize each trial. Each trial reoptimizes the centroids and internal
    force constants using sscha_options. The bounds must bracket the target in a mechanically stable
    crystal basin where pressure decreases with volume. max_steps limits the number of volumes sampled.

    Convergence requires a converged internal trial and a residual pressure plus two sampling standard
    errors within pressure_tol. A statistically unresolved sign or an unconverged internal solution
    stops the search and returns converged=False. The complete pressure history is included.
    """
    if not isinstance(reference, HarmonicCrystal):
        raise TypeError("reference must be a HarmonicCrystal")
    bounds = np.asarray(volume_bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
        raise ValueError("volume_bounds must be two increasing positive finite volumes in Å³")
    pressure = finite("pressure", pressure)
    pressure_tol = positive("pressure_tol", pressure_tol)
    max_steps = count("max_steps", max_steps)
    if max_steps < 2:
        raise ValueError("max_steps must allow both volume bounds")
    if "stress" in sscha_options:
        raise ValueError("relax_sscha_volume requests stress at each trial volume")
    tm = resolve_potential(model, "relax_sscha_volume", needs=(("compute_torch", "engine"),))
    root = None
    if run_dir is not None:
        root = driver_record(run_dir, "relax_sscha_volume", dict(geometry=geometry_key(reference.atoms),
                             hessian=reference.hessian, model=model_identity(tm), temperature=temperature,
                             pressure=pressure, volume_bounds=bounds))
    volumes, pressures, errors = [], [], []
    low, high = bounds
    volume = low
    converged = False
    for step in range(max_steps):
        at = reference.atoms.copy()
        at.set_cell(reference.atoms.cell * np.cbrt(volume / reference.atoms.get_volume()), scale_atoms=True)
        subdir = root / f"volume-{float(volume).hex()}" if root else None
        site_energy = _evaluate(tm, at, at.positions[None], at.get_masses(), sscha_options.get("max_atoms"))[0][0]
        ref = HarmonicCrystal(at, reference.hessian, site_energy)
        result = sscha(ref, tm, temperature, run_dir=subdir, stress=True, **sscha_options)
        internal = -float(result.stress.trace()) / (3 * units.GPa)
        residual = internal - pressure
        volumes.append(volume)
        pressures.append(internal)
        errors.append(result.pressure_error)
        if not result.converged:
            break
        if abs(residual) + 2 * result.pressure_error <= pressure_tol:
            converged = True
            break
        if abs(residual) <= 2 * result.pressure_error:
            break
        if (step == 0 and residual < 0) or (step == 1 and residual > 0):
            raise ValueError("volume bounds must bracket the target on a stable decreasing pressure branch")
        if residual > 0:
            low = volume
        else:
            high = volume
        volume = high if step == 0 else 0.5 * (low + high)
    return SSCHAVolumeRelaxation(result, converged, np.array(volumes), np.array(pressures), np.array(errors))


@dataclass
class SSCHACellRelaxation:
    """Last accepted SSCHA state, convergence, and accepted cells (Å) and stress tensors (GPa)."""

    result: SSCHAResult
    converged: bool
    cells: np.ndarray
    stresses: np.ndarray
    stress_errors: np.ndarray


def relax_sscha_cell(reference, model, temperature=300., *, pressure=0., stress_tol=0.02,
                     elastic_scale=100., max_strain=0.03, max_steps=30, run_dir=None, **sscha_options):
    """Relax all six cell strains against hydrostatic pressure by descending F+pV.

    Pressure, stress_tol and elastic_scale are in GPa. elastic_scale sets the initial stiffness
    estimate. max_strain bounds the absolute principal log strain in one trial; an uphill enthalpy
    change larger than twice its sampling error halves the proposed strain. Each trial reoptimizes
    the internal degrees of freedom. max_steps bounds the number of sampled cells, including retries.
    Convergence requires every residual stress component plus twice its standard error to meet stress_tol.
    """
    if not isinstance(reference, HarmonicCrystal):
        raise TypeError("reference must be a HarmonicCrystal")
    pressure = finite("pressure", pressure)
    stress_tol, elastic_scale = positive("stress_tol", stress_tol), positive("elastic_scale", elastic_scale)
    max_strain, max_steps = positive("max_strain", max_strain), count("max_steps", max_steps)
    if "stress" in sscha_options:
        raise ValueError("relax_sscha_cell requests stress at every cell")
    tm = resolve_potential(model, "relax_sscha_cell", needs=(("compute_torch", "engine"),))
    root = None
    if run_dir is not None:
        root = driver_record(run_dir, "relax_sscha_cell", dict(geometry=geometry_key(reference.atoms),
                             hessian=reference.hessian, model=model_identity(tm), temperature=temperature,
                             pressure=pressure, stress_tol=stress_tol, elastic_scale=elastic_scale,
                             max_strain=max_strain, options=sscha_options))
    cells, stresses, errors = [], [], []
    trial = reference
    accepted = None
    converged = False
    damping = 1.
    for iteration in range(max_steps):
        subdir = root / f"cell-{iteration}" if root else None
        result = sscha(trial, tm, temperature, run_dir=subdir, stress=True, **sscha_options)
        enthalpy = result.free_energy + pressure * units.GPa * trial.atoms.get_volume()
        if accepted is None or (result.converged and
                                enthalpy <= best_enthalpy + 2 * (accepted.error + result.error)):
            accepted, best_enthalpy = result, enthalpy
            cells.append(trial.atoms.cell.array.copy())
            stresses.append(result.stress / units.GPa)
            errors.append(result.stress_error / units.GPa)
            residual = stresses[-1] + pressure * np.eye(3)
            converged = result.converged and np.max(np.abs(residual) + 2 * errors[-1]) <= stress_tol
            if converged or not result.converged or np.all(np.abs(residual) <= 2 * errors[-1]):
                break
            values, axes = np.linalg.eigh(-residual / elastic_scale)
            values *= min(1., max_strain / np.max(np.abs(values)))
        else:
            damping *= 0.5
        if iteration + 1 < max_steps:
            origin = accepted.auxiliary
            at = origin.atoms.copy()
            strain = (axes * np.exp(damping * values)) @ axes.T
            at.set_cell(at.cell.array @ strain, scale_atoms=True)
            energy = _evaluate(tm, at, at.positions[None], at.get_masses(), sscha_options.get("max_atoms"))[0][0]
            trial = HarmonicCrystal(at, origin.hessian, energy)
    return SSCHACellRelaxation(accepted, converged, np.array(cells), np.array(stresses), np.array(errors))
