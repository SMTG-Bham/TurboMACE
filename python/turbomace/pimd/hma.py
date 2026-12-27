"""Normal-mode harmonic mapping estimators for a fixed-cell crystal.

The normal modes of the reference Hessian and the bead Laplacian diagonalize the reference action. For a
physical mode with frequency w and a bead mode with spring frequency nu, the reference variance in a
mass-weighted coordinate is P / [beta (w² + nu²)]. When differentiating the partition function, carry each
mode with its reference standard deviation. Its Gaussian contribution then factors out exactly. Only the
residual potential U = V - V_ref varies along the mapped path. See Moustafa and Schultz, arXiv:2408.11214.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import units
from .._validation import count, finite, positive
from .crystal import HarmonicCrystal
from .normal_modes import frequencies, transform


@dataclass
class HarmonicEstimates:
    """Mapped total and kinetic energy per frame (eV), with the heat capacity in eV/K per cell.

    The heat capacity combines the mean of the fixed-mapped-coordinate derivative with the variance of the
    mapped total energy. Use production frames after equilibration for both terms.
    """

    steps: np.ndarray
    energy_hma: np.ndarray
    kinetic_hma: np.ndarray
    capacity_derivative: np.ndarray
    temperature: float

    @property
    def heat_capacity_hma(self):
        if len(self.energy_hma) < 2:
            return float("nan")
        return float(self.capacity_derivative.mean()
                     + self.energy_hma.var(ddof=1) / (units.kB * self.temperature**2))


class HMA:
    """Harmonic mapping for `pimd(..., hma=HMA(reference))` or analysis of a saved bead trajectory.

    `reference` is a HarmonicCrystal. After `discard` fs, evaluate the model at the recorded beads and at
    two displacements along the temperature mapping to obtain its directional curvature. `epsilon` is the
    dimensionless step on the mapping. Check its convergence at the model's precision. `chunk` limits the
    number of trajectory frames evaluated together.
    """

    def __init__(self, reference, *, epsilon=1e-3, discard=0., chunk=8):
        if not isinstance(reference, HarmonicCrystal):
            raise TypeError("HMA reference must be a HarmonicCrystal")
        self.reference = reference
        self.epsilon = positive("epsilon", epsilon)
        self.discard = finite("discard", discard)
        if self.discard < 0:
            raise ValueError("discard must be non-negative")
        self.chunk = count("chunk", chunk)

    def _check_structure(self, atoms, masses):
        from ase.constraints import FixCom

        ref = self.reference.atoms
        if not (np.array_equal(atoms.numbers, ref.numbers) and atoms.pbc.all()
                and np.array_equal(atoms.cell.array, ref.cell.array) and np.array_equal(masses, ref.get_masses())):
            raise ValueError("HMA needs the reference's atom order, masses and periodic cell")
        if any(type(c) is not FixCom for c in atoms.constraints):
            raise ValueError("HMA supports only free atoms or FixCom")

    def _check_ensemble(self, config):
        bath = config.get("thermostat")
        if (config.get("path_integral", "trotter") != "trotter" or bath is None or bath.get("type") == "PIGLET"
                or any(config.get(k) is not None for k in ("bias", "barostat", "freeze_centroid",
                                                            "constrain_centroid", "contraction", "fixed"))):
            raise ValueError("HMA needs unbiased fixed-cell Trotter sampling with a canonical thermostat and full-bead forces")

    def _check_potential(self, tm, result, walker, max_atoms):
        from .config import _legacy_spline, array_digest, dispersion_identity, model_identity
        from .forces import bead_input_identity

        cfg = result.config
        sampled = cfg["model"].copy()
        polar_inputs = sampled.pop("polar_inputs", None)  # version 1 stored one digest per input for the whole batch
        candidate = model_identity(tm)
        replay = _legacy_spline(cfg.get("version", 1), sampled, candidate)
        if candidate != sampled and not replay:
            raise ValueError("the model for HMA must match the sampled potential")
        if cfg.get("version", 1) >= 2:
            if dispersion_identity(tm) != cfg["dispersion"]:
                raise ValueError("the dispersion correction for HMA must match the sampled potential")
            saved = cfg["walker_inputs"]
            if bead_input_identity(tm, result.atoms) != ({} if saved is None else saved[walker]):
                raise ValueError(f"HMA model inputs differ from those sampled for walker {result.structure_id}")
            if not replay:
                return

        if cfg.get("version", 1) < 2 and polar_inputs is not None:
            from ..polar import inputs_from_atoms

            # A single result can reconstruct a legacy aggregate only if every walker used the same polar inputs.
            repeated = inputs_from_atoms([result.atoms] * len(cfg["structure_ids"]))
            if {key: array_digest(value) for key, value in repeated.items()} != polar_inputs:
                raise ValueError("cannot verify this walker's polar inputs against the legacy batch record")
        # Check endpoint energy for missing version-1 inputs or a pre-version-3 spline budget.
        from .instanton import _evaluate

        energy, _ = _evaluate(tm, result.atoms, result.beads, result.atoms.get_masses(), max_atoms)
        atol = 1e-5 if getattr(tm, "precision", "fp64") in ("fp32", "mixed") else 1e-9
        if not np.isclose(energy.mean(), result.energy, rtol=0, atol=atol):
            raise ValueError("the model for HMA differs from the legacy walker's sampled endpoint energy")

    def analyze(self, result, model, *, max_atoms=None):
        """Evaluate the estimators from one walker's continuous, unwrapped bead frames at its sampled temperature."""
        from ..model import resolve_potential
        from .instanton import _evaluate

        cfg = result.config
        self._check_ensemble(cfg)
        if result.failed or result.trajectory is None or result.trajectory.ndim != 4:
            raise ValueError("HMA needs a successful walker's full bead trajectory")
        self._check_structure(result.atoms, result.atoms.get_masses())
        tm = resolve_potential(model, "HMA", needs=(("compute_torch", "engine"),))
        ids = cfg["structure_ids"]
        wid = result.structure_id
        walker = ids.index(wid)
        self._check_potential(tm, result, walker, max_atoms)
        temperature = cfg["temperature"][walker]
        ref = self.reference
        p, n = result.trajectory.shape[1:3]
        beta = 1 / (units.kB * temperature)
        nu2 = (frequencies(p) * p / (units.hbar * beta))**2
        stiffness = ref.omega2[None, :] + nu2[:, None]
        h = np.divide(ref.omega2, stiffness, out=np.zeros_like(stiffness), where=stiffness > 0)
        # q' and q'' with respect to t = beta'/beta at 1, and q' with respect to a uniform mass multiplier.
        first = 0.5 - h
        second = first**2 - first - 2 * h * (1 - h)
        mass_velocity = -0.5 * (1 - h)
        for coefficient in (first, second, mass_velocity):
            coefficient[0, :3] = 0.0  # leave the free uniform centroid translation in place
        translation = 0.0 if wid in (cfg.get("fix_com") or []) else 1.5
        e0 = ref.energy + (h.sum() + translation) / beta
        k0 = (0.5 * h.sum() + translation) / beta
        c0 = units.kB * ((2 * h**2 - h).sum() + translation)

        C = transform(p)
        rows = np.flatnonzero(result.trajectory_steps * cfg["timestep"] >= self.discard)
        if not len(rows):
            raise ValueError("no HMA production frames remain after discard")
        energy, kinetic, capacity = (np.empty(len(rows)) for _ in range(3))
        for start in range(0, len(rows), self.chunk):
            idx = slice(start, start + self.chunk)
            q = result.trajectory[rows[idx]]
            shape = q.shape
            d = (q - ref.atoms.positions).reshape(len(q), p, -1)
            z = C.T @ ((d * ref.sqrt_mass) @ ref.modes)

            def field(coefficient):
                return (C @ ((z * coefficient) @ ref.modes.T)) / ref.sqrt_mass

            velocity = field(first)
            accel = field(second)
            dm = field(mass_velocity)
            dx = (self.epsilon * velocity).reshape(shape)
            paths = np.concatenate((q, q + dx, q - dx)).reshape(-1, n, 3)
            E, F = _evaluate(tm, result.atoms, paths, result.atoms.get_masses(), max_atoms)
            f, fp, fm = (-F).reshape(3, len(q), p, -1)
            ref_grad = d @ ref.hessian
            grad = f - ref_grad
            residual = E[:len(q)*p].reshape(len(q), p) - ref.energy - 0.5 * (ref_grad * d).sum(-1)
            energy[idx] = e0 + (residual + (grad * velocity).sum(-1)).mean(1)
            kinetic[idx] = k0 - (grad * dm).sum(-1).mean(1)
            # The directional derivative of grad(V - V_ref) needs two physical force evaluations.
            h_v = (fp - fm) / (2 * self.epsilon) - velocity @ ref.hessian
            curvature = (h_v * velocity + grad * (2 * velocity + accel)).sum(-1).mean(1)
            capacity[idx] = c0 - units.kB * beta * curvature
        return HarmonicEstimates(result.trajectory_steps[rows], energy, kinetic, capacity, temperature)
