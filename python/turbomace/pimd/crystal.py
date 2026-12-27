"""Fixed-cell Helmholtz free energy of a crystal by harmonic-to-model and quantum mass integration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import units
from .._validation import count, finite, positive
from .bias import CentroidBias, original_walkers
from .config import array_digest
from .gle import require_canonical
from .isotopes import QuantumExcess, gauss_legendre, quantum_excess_free_energy
from .noise import stage_seed
from .rpmd import _stages
from .state import resolve_pbc
from .statistics import mean_and_error, pooled_mean


@dataclass
class CrystalSiteDistances:
    """Per-atom distances in Å after removing the mass-weighted translation of each frame.

    `labelled` measures continuous displacement from the original site.
    `matched` is the minimum-image distance to the assigned site. `sites`
    gives the zero-based reference index assigned to each atom, preserving
    element and mass. All arrays have shape `(..., n)`.
    """

    labelled: np.ndarray
    matched: np.ndarray
    sites: np.ndarray


def _site_distances(positions, reference, cell):
    """Squared minimum-image distances. Bound the working arrays used to enumerate periodic images."""
    from ase.geometry import find_mic

    n = len(reference)
    batch = max(1, 4096 // n)
    cost = np.empty((n, n))
    for i in range(0, n, batch):
        vectors = positions[i:i + batch, None] - reference[None]
        _, lengths = find_mic(vectors.reshape(-1, 3), cell)
        cost[i:i + batch] = lengths.reshape(-1, n)**2
    return cost


class HarmonicCrystal:
    """A harmonic reference about relaxed sites in one fully periodic simulation cell.

    `hessian` is the full Cartesian matrix in eV/Å² in atom-major xyz order and `energy` the
    potential at the sites (eV). The three translations must be zero modes. Small acoustic-sum-rule
    residuals are projected out, and all remaining mass-weighted eigenvalues must be positive.
    """

    def __init__(self, atoms, hessian, energy):
        from ase.constraints import FixCom

        if not resolve_pbc(atoms, "harmonic crystal") or len(atoms) < 2:
            raise ValueError("the harmonic crystal needs at least two atoms in a fully periodic cell")
        if any(type(c) is not FixCom for c in atoms.constraints):
            raise ValueError("the harmonic crystal supports only a fixed centroid centre of mass")
        self.atoms = atoms.copy()
        self.energy = finite("reference energy", energy)
        masses = np.asarray(atoms.get_masses(), dtype=float)
        if not np.isfinite(atoms.positions).all() or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("reference positions must be finite and masses positive and finite")
        n = 3 * len(atoms)
        H = np.asarray(hessian, dtype=float)
        if H.shape != (n, n) or not np.isfinite(H).all() or not np.allclose(H, H.T, rtol=1e-8, atol=1e-12):
            raise ValueError(f"hessian must be a finite symmetric ({n}, {n}) matrix")
        self.sqrt_mass = np.repeat(np.sqrt(masses), 3)
        dyn = (0.5 * (H + H.T) / self.sqrt_mass[:, None]) / self.sqrt_mass
        translations = self.sqrt_mass[:, None] * np.tile(np.eye(3), (len(atoms), 1))
        basis = np.linalg.qr(translations, mode="complete")[0]
        if np.linalg.norm(dyn @ basis[:, :3]) > 1e-6 * np.linalg.norm(dyn):
            raise ValueError("hessian must have three zero-frequency translations")
        internal = basis[:, 3:]
        w2, modes = np.linalg.eigh(internal.T @ dyn @ internal)
        if w2[0] <= n * np.finfo(float).eps * abs(w2).max():
            raise ValueError("the harmonic crystal has an unstable or extra zero-frequency mode")
        self.omega2 = np.concatenate([np.zeros(3), w2])
        self.modes = np.column_stack((basis[:, :3], internal @ modes))
        cart = self.sqrt_mass[:, None] * self.modes[:, 3:]
        self.hessian = (cart * w2) @ cart.T

    @classmethod
    def from_vibrations(cls, result):
        """Construct from an all-atom `turbomace.vibrations.Vibrations` result for the same supercell."""
        return cls(result.atoms, result.to_ase().get_hessian_2d(), result.energy)

    def site_distances(self, positions):
        """Compare labelled displacements with a periodic one-to-one assignment of equivalent sites.

        Pass continuous, unwrapped coordinates in Å with shape `(..., n, 3)`,
        in the same order and cell as the reference. Each frame is translated
        to the reference centre of mass. For each element and mass, minimise
        the sum of squared minimum-image distances, preferring the identity
        on ties. A different assignment is a reason to inspect the trajectory.
        The test does not determine the phase or change any free energy.

        Returns a :class:`CrystalSiteDistances`. Matching needs quadratic space
        in the largest group and can take cubic time for a displaced frame.
        """
        from ase.geometry import minkowski_reduce
        from scipy.optimize import linear_sum_assignment

        coords = np.asarray(positions, dtype=float)
        atoms = self.atoms
        if not coords.size or coords.shape[-2:] != (len(atoms), 3) or not np.isfinite(coords).all():
            raise ValueError("expected finite unwrapped positions of shape (..., n, 3)")
        masses = atoms.get_masses()
        delta = coords.reshape(-1, len(atoms), 3) - atoms.positions
        delta -= np.average(delta, axis=1, weights=masses)[:, None]
        labelled = np.linalg.norm(delta, axis=-1)
        matched = labelled.copy()
        sites = np.broadcast_to(np.arange(len(atoms)), labelled.shape).copy()
        cell, _ = minkowski_reduce(atoms.cell)
        shortest = np.linalg.norm(cell, axis=1).min()
        groups = {}
        for i, key in enumerate(zip(atoms.numbers, masses)):
            groups.setdefault(key, []).append(i)
        for group in groups.values():
            reference = atoms.positions[group]
            # Inside half the nearest separation every atom is closest to
            # its own site, including periodic images of the same site.
            distances = _site_distances(reference, reference, cell)
            np.fill_diagonal(distances, shortest**2)
            radius = .5 * np.sqrt(distances.min(axis=1))
            for frame in np.flatnonzero((labelled[:, group] >= radius).any(axis=1)):
                cost = _site_distances(reference + delta[frame, group], reference, cell)
                rows, cols = linear_sum_assignment(cost)
                if np.isclose(cost[rows, cols].sum(), np.trace(cost), rtol=1e-14, atol=0.):
                    cols = rows
                matched[frame, group] = np.sqrt(cost[rows, cols])
                sites[frame, group] = np.asarray(group)[cols]
        shape = coords.shape[:-1]
        return CrystalSiteDistances(labelled.reshape(shape), matched.reshape(shape), sites.reshape(shape))

    def classical_free_energy(self, temperature):
        """Classical reference in eV for one labelled crystal basin, including free translation in the cell."""
        kt = units.kB * positive("temperature", temperature)
        harmonic = kt * np.log(units.hbar * np.sqrt(self.omega2[3:]) / kt).sum()
        wavelength = np.sqrt(2 * np.pi * units.hbar**2 / (self.atoms.get_masses().sum() * kt))
        return float(self.energy + harmonic - kt * np.log(self.atoms.get_volume() / wavelength**3))


class _HarmonicMix(CentroidBias):
    """Add (1-lambda)(V_ref - V_model) and its force to a one-bead walker."""

    on_device = True
    chunk_safe = True

    def __init__(self, reference, lambdas):
        self.ref = reference
        self.lambdas = lambdas

    def describe(self):
        return dict(type="harmonic_mix", lambdas=self.lambdas.tolist(), energy=self.ref.energy,
                    reference=array_digest(self.ref.hessian, self.ref.atoms.positions))

    def setup(self, state, timestep_fs, restart=False, alive=None):
        import torch

        if state.P != 1:
            raise ValueError("classical harmonic integration needs one bead")
        _, idx = original_walkers(len(self.lambdas), state, alive, "lambdas")
        self.scale = torch.as_tensor(1.0 - self.lambdas[idx], device=state.device)
        self.sites = torch.as_tensor(self.ref.atoms.positions.ravel(), device=state.device)
        self.K = torch.as_tensor(self.ref.hessian, device=state.device)

    def drop(self, walkers):
        keep = np.setdiff1d(np.arange(len(self.scale)), walkers)
        self.scale = self.scale[keep.tolist()]

    def evaluate_with_model(self, step, state, energy, forces, checkpoint=False, centroids=None):
        d = state.q[0].reshape(state.W, -1) - self.sites
        grad = d @ self.K
        delta = self.ref.energy + 0.5 * (d * grad).sum(1) - energy[0]
        force = -self.scale[:, None] * (grad + forces[0].reshape(state.W, -1))
        return self.scale * delta, force.reshape(state.A, 3), None


@dataclass
class CrystalFreeEnergy:
    """Total Helmholtz free energy, sampling error and contributions in eV per simulation cell.

    `integrand` and `integrand_error` are means of V_model - V_ref and sampling errors at `lambdas`.
    The classical walkers also retain every sampled difference as `-log["bias"] / (1 - lambda)`.
    """

    free_energy: float
    error: float
    harmonic: float
    anharmonic: float
    anharmonic_error: float
    lambdas: np.ndarray
    weights: np.ndarray
    integrand: np.ndarray
    integrand_error: np.ndarray
    classical_results: list
    quantum: QuantumExcess


def crystal_free_energy(reference, model, beads, temperature=300.0, *, points=4, mass_points=6, replicas=1,
                        steps=20000, discard=1000.0, sample_interval=10, timestep=0.5, seed=0, run_dir=None,
                        checkpoint_interval=0, max_atoms=None, thermostat=None,
                        save_classical_trajectory=False):
    """Classical harmonic reference + classical anharmonic TI + quantum mass TI at a fixed cell.

    `reference` is a HarmonicCrystal for this model and relaxed geometry. Each quadrature node and replica
    runs as a walker of a batch. The classical walkers sample the linearly mixed potential at fixed COM.
    Free translation is restored in the harmonic reference. The quantum excess of a translationally invariant
    potential is independent of the centroid COM and is sampled with a free centroid. The stages use independent
    noise streams and resume under `run_dir`. Both estimates use multiples of `sample_interval` at times
    of at least `discard`. An extra final log row between samples is excluded. Times are in fs.
    The default thermostat is PILE-L.

    Set `save_classical_trajectory=True` to keep the classical centroid frames every
    `sample_interval` steps as well as the quantum trajectories. Use
    :meth:`HarmonicCrystal.site_distances` on these frames to check the site labels.

    The result describes one labelled, localized crystal basin in the supplied cell. Symmetry, permutation and
    disorder multiplicities depend on the chosen physical phase. Converge timestep, quadrature orders, bead
    count, cell size and sampling independently when comparing polymorphs.
    """
    from ase.constraints import FixCom
    from .driver import pimd
    from .thermostats import PILE

    if not isinstance(reference, HarmonicCrystal):
        raise TypeError("reference must be a HarmonicCrystal")
    points, mass_points = count("points", points), count("mass_points", mass_points)
    replicas, beads = count("replicas", replicas), count("beads", beads)
    steps, cadence = count("steps", steps), count("sample_interval", sample_interval)
    temperature, timestep = positive("temperature", temperature), positive("timestep", timestep)
    discard = finite("discard", discard)
    if discard < 0 or discard > (steps // cadence) * cadence * timestep or steps < cadence:
        raise ValueError("discard and sample_interval must leave production samples")
    require_canonical(thermostat, "crystal_free_energy")
    bath = PILE() if thermostat is None else thermostat
    atoms = reference.atoms.copy()
    atoms.set_constraint(FixCom())
    lam, weights = gauss_legendre(points)
    mix = _HarmonicMix(reference, np.repeat(lam, replicas))
    options = dict(steps=steps, timestep=timestep, thermostat=bath, max_atoms=max_atoms,
                   checkpoint_interval=checkpoint_interval)
    if not isinstance(save_classical_trajectory, (bool, np.bool_)):
        raise TypeError("save_classical_trajectory must be a boolean")
    record = dict(atoms=atoms, mix=mix.describe(), beads=beads, mass_points=mass_points, replicas=replicas,
                  temperature=temperature, cadence=cadence, seed=seed, **options)
    if save_classical_trajectory:
        record["save_classical_trajectory"] = True
    stage = _stages(run_dir, "crystal_free_energy", record)
    results = pimd([atoms.copy() for _ in mix.lambdas], model, beads=1, temperature=temperature, seed=seed,
                   bias=mix, log_interval=cadence, trajectory_interval=cadence if save_classical_trajectory else 0,
                   checkpoint_dir=stage("classical"), **options)
    integrand, errors = [], []
    for i, node in enumerate(lam):
        series = []
        for r in results[i * replicas:(i + 1) * replicas]:
            if r.failed:
                raise RuntimeError("a classical integration walker stopped with non-finite energy or force")
            # The log also includes the last step. Match the uniform grid used by the quantum stage.
            rows = r.log[(r.log["step"] % cadence == 0) & (r.log["time"] >= discard)]
            series.append(mean_and_error(-rows["bias"] / (1.0 - node)))
        mean, err = pooled_mean(series, f"anharmonic integrand at lambda = {node:.3g}")
        integrand.append(mean)
        errors.append(err)
    anharmonic = float(weights @ integrand)
    anh_error = float(np.linalg.norm(weights * errors))
    atoms.set_constraint()
    quantum = quantum_excess_free_energy(atoms, model, beads, temperature=temperature, points=mass_points,
                                         replicas=replicas, discard=discard, trajectory_interval=cadence,
                                         seed=stage_seed(seed, 1), run_dir=stage("quantum"), **options)
    harmonic = reference.classical_free_energy(temperature)
    return CrystalFreeEnergy(harmonic + anharmonic + quantum.delta_f, float(np.hypot(anh_error, quantum.error)),
                             harmonic, anharmonic, anh_error, lam, weights, np.array(integrand), np.array(errors),
                             results, quantum)


@dataclass
class CrystalGibbsEnergy:
    """Isotropic Gibbs free energy (eV) on a finite volume grid, sampling error and normalized volume weights."""

    free_energy: float
    error: float
    mean_volume: float
    volumes: np.ndarray
    volume_weights: np.ndarray
    helmholtz: np.ndarray
    helmholtz_errors: np.ndarray
    reference_volume: float
    results: list | None = None
    temperature: float | None = None
    pressure: float | None = None


def integrate_gibbs(volumes, helmholtz, errors, temperature, pressure, *, reference_volume=1.0):
    """Integrate a fixed-shape Helmholtz free-energy grid to an isotropic Gibbs free energy.

    Composite trapezoidal quadrature approximates the dimensionless partition integral over the supplied
    bounds, with measure dV/reference_volume and integrand exp[-(F(V)+pV)/kT]. Volumes are in Å³, Helmholtz
    energies and their independent standard errors in eV per cell, temperature in K, pressure in GPa.
    The returned volume weights are the derivative of G with respect to the tabulated Helmholtz energies.
    """
    V = np.asarray(volumes, dtype=float)
    F, se = np.asarray(helmholtz, dtype=float), np.asarray(errors, dtype=float)
    if V.ndim != 1 or len(V) < 2 or not np.isfinite(V).all() or (V <= 0).any() or (np.diff(V) <= 0).any():
        raise ValueError("volumes must be a strictly increasing grid of at least two finite positive values")
    if F.shape != V.shape or se.shape != V.shape or not np.isfinite([F, se]).all() or (se < 0).any():
        raise ValueError("supply one finite Helmholtz energy and nonnegative error per volume")
    temperature = positive("temperature", temperature)
    kt = units.kB * temperature
    pressure = finite("pressure", pressure)
    v0 = positive("reference_volume", reference_volume)
    spacing = np.diff(V)
    weights = (np.r_[spacing, 0.] + np.r_[0., spacing]) * 0.5
    enthalpy = F + pressure * units.GPa * V
    minimum = enthalpy.min()
    terms = weights * np.exp(-(enthalpy - minimum) / kt)
    probability = terms / terms.sum()
    gibbs = minimum - kt * (np.log(terms.sum()) - np.log(v0))
    return CrystalGibbsEnergy(float(gibbs), float(np.linalg.norm(probability * se)),
                             float(probability @ V), V.copy(), probability, F.copy(), se.copy(), v0,
                             temperature=temperature, pressure=pressure)


@dataclass
class CrystalPhaseDifference:
    """Gibbs difference B minus A and independent sampling error, both in eV per molecule.

    For each phase, endpoint_density_ratios contains the density at the two volume limits relative to
    its sampled maximum. coarsening_shifts gives the change in G per molecule when keeping every
    second volume and both limits. A two-volume grid has no coarser estimate.
    """

    delta_g: float
    error: float
    endpoint_density_ratios: np.ndarray
    coarsening_shifts: tuple[float | None, float | None]


def compare_crystal_phases(phase_a, phase_b, *, molecules_a, molecules_b):
    """Compare independent Gibbs grids for two phases at the same temperature, pressure and reference measure.

    Pass results from crystal_gibbs_free_energy or integrate_gibbs. Use the same molecular composition
    and energy origin in each phase, with the molecule counts of their respective simulation cells.
    The volume diagnostics assess the supplied grids; the reported sampling error excludes grid errors.
    """
    counts = count("molecules_a", molecules_a), count("molecules_b", molecules_b)
    phases = phase_a, phase_b
    if any(not isinstance(p, CrystalGibbsEnergy) or p.temperature is None or p.pressure is None for p in phases):
        raise ValueError("both phases need Gibbs grids with temperature and pressure")
    if (phase_a.temperature, phase_a.pressure, phase_a.reference_volume) != (
            phase_b.temperature, phase_b.pressure, phase_b.reference_volume):
        raise ValueError("phases must share temperature, pressure and reference_volume")

    endpoints, shifts = [], []
    for phase, n in zip(phases, counts):
        v = phase.volumes
        enthalpy = phase.helmholtz + phase.pressure * units.GPa * v
        endpoints.append(np.exp((enthalpy.min() - enthalpy[[0, -1]]) / (units.kB * phase.temperature)))
        shift = None
        if len(v) > 2:
            keep = np.r_[np.arange(0, len(v) - 1, 2), len(v) - 1]
            coarse = integrate_gibbs(v[keep], phase.helmholtz[keep], phase.helmholtz_errors[keep],
                                     phase.temperature, phase.pressure, reference_volume=phase.reference_volume)
            shift = (coarse.free_energy - phase.free_energy) / n
        shifts.append(shift)
    delta = phase_b.free_energy / counts[1] - phase_a.free_energy / counts[0]
    error = np.hypot(phase_a.error / counts[0], phase_b.error / counts[1])
    return CrystalPhaseDifference(delta, float(error), np.array(endpoints), tuple(shifts))


def crystal_gibbs_free_energy(references, model, beads, temperature, pressure, *,
                              reference_volume=1.0, run_dir=None, seed=0, **options):
    """Run fixed-cell crystal_free_energy independently at each volume, then integrate the volume distribution.

    Supply HarmonicCrystal references in increasing volume order. Relax the internal coordinates in the same
    phase and calculate the Hessian separately at each cell; their shapes, atoms and masses must match.
    Use the same volume convention for all phases. Each volume has its own restartable directory and independent
    random sequence. Increase the bounds and refine the spacing until the finite-grid free energy converges.
    `options` are the fixed-volume driver's sampling controls. The result includes each fixed-volume calculation.
    """
    refs = list(references)
    if len(refs) < 2 or any(not isinstance(r, HarmonicCrystal) for r in refs):
        raise ValueError("supply at least two HarmonicCrystal references for the volume integration")
    volumes = np.array([r.atoms.get_volume() for r in refs])
    # Validate the thermodynamic state and quadrature grid before sampling.
    integrate_gibbs(volumes, np.zeros_like(volumes), np.zeros_like(volumes), temperature, pressure,
                    reference_volume=reference_volume)
    atoms = refs[0].atoms
    shape = atoms.cell.array / np.cbrt(volumes[0])
    for ref, v in zip(refs[1:], volumes[1:]):
        if not (np.array_equal(atoms.numbers, ref.atoms.numbers)
                and np.array_equal(atoms.get_masses(), ref.atoms.get_masses())
                and np.allclose(ref.atoms.cell.array / np.cbrt(v), shape, rtol=1e-8, atol=1e-10)):
            raise ValueError("volume references must have the same cell shape, atoms and masses")
    require_canonical(options.get("thermostat"), "crystal_gibbs_free_energy")
    stage = _stages(run_dir, "crystal_gibbs_free_energy",
                    dict(volumes=volumes, geometries=[array_digest(r.atoms.positions, r.hessian) for r in refs],
                         beads=beads, temperature=temperature, seed=seed, **options))
    results = [
        crystal_free_energy(ref, model, beads, temperature, seed=stage_seed(seed, i+1),
                            run_dir=stage(f"volume-{i:04d}"), **options)
        for i, ref in enumerate(refs)
    ]
    out = integrate_gibbs(volumes, [r.free_energy for r in results], [r.error for r in results],
                          temperature, pressure, reference_volume=reference_volume)
    out.results = results
    return out
