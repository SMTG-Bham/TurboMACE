"""Exact normal-mode generalised Langevin thermostat for PIGLET static sampling (#135)."""

from __future__ import annotations

import re
from xml.etree import ElementTree

import numpy as np

from .. import units


def require_canonical(thermostat, method):
    """Reject use of a fitted GLE for methods assuming a canonical ring-polymer density."""
    if isinstance(thermostat, PIGLET):
        raise ValueError(f"{method} requires canonically sampled paths; PIGLET targets selected static observables")


def _factor(cov):
    """Symmetric square root, allowing only roundoff-scale negative eigenvalues."""
    values, vec = np.linalg.eigh((cov + cov.swapaxes(-2, -1)) * 0.5)
    scale = np.maximum(np.max(abs(values), axis=-1, keepdims=True), np.finfo(float).tiny)
    if (values < -1e-9 * scale).any():
        raise ValueError("GLE covariance must be positive semidefinite")
    return (vec * np.sqrt(np.maximum(values, 0))[:, None, :]) @ vec.swapaxes(-2, -1)


def _integrated_noise(a, c, dt):
    """Integrate exp(-At) (AC + CAᵀ) exp(-Aᵀt) over the step without subtracting covariances."""
    from scipy.linalg import expm

    ac = a @ c
    diffusion = ac + ac.T
    if not diffusion.any():
        return np.zeros_like(c)
    # Van Loan's block exponential gives Q(h) = block_12 @ exp(-Ah)ᵀ. The lower block exp(Aᵀh)
    # grows for strong damping, so take a bounded substep and compose the stable OU transition.
    halvings = int(np.ceil(np.log2(max(1., dt * np.linalg.norm(a, ord=1)))))
    h = np.ldexp(dt, -halvings)
    block = expm(h * np.block([[-a, diffusion], [np.zeros_like(a), a.T]]))
    n = len(a)
    drift = block[:n, :n]
    q = block[:n, n:] @ drift.T
    for _ in range(halvings):
        q = q + drift @ q @ drift.T
        drift = drift @ drift
    return q


class PIGLET:
    """Fitted GLE with a drift A (fs⁻¹) and mass-scaled momentum covariance C (kelvin).

    Arrays have shape [P, 1 + auxiliaries, 1 + auxiliaries] in ring-polymer mode order.
    C includes the bead factor P, as in the GLE4MD i-PI output. Both arrays belong to
    the specified physical temperature. For P=1 the same machinery is a single-bead GLE.
    """

    rescales = False

    def __init__(self, A, C, temperature):
        self.A, self.C = np.array(A, dtype=float), np.array(C, dtype=float)
        self.temperature = float(temperature)
        if self.A.ndim != 3 or self.C.shape != self.A.shape or self.A.shape[1] != self.A.shape[2] or not self.A.size:
            raise ValueError("A and C must have matching shape [beads, dimension, dimension]")
        if not np.isfinite(self.A).all() or not np.isfinite(self.C).all():
            raise ValueError("GLE matrices must be finite")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("GLE temperature must be finite and positive")
        skew = np.abs(self.C - self.C.swapaxes(-2, -1)).max(axis=(1, 2))
        if np.any(skew > 1e-11 * np.abs(self.C).max(axis=(1, 2))):
            raise ValueError("GLE covariance must be symmetric")
        if (np.linalg.eigvals(self.A).real < 0).any():
            raise ValueError("GLE drift must be stable")
        self.C = (self.C + self.C.swapaxes(-2, -1)) * 0.5
        self.root = _factor(self.C * units.kB)
        diffusion = self.A @ self.C
        _factor(diffusion + diffusion.swapaxes(-2, -1))
        self.A.setflags(write=False)
        self.C.setflags(write=False)

    @classmethod
    def from_xml(cls, file, *, temperature=None):
        """Read the GLE4MD i-PI XML form, either a thermostat element or a full input.

        Give temperature in K for a standalone thermostat. In a full i-PI input
        the ensemble's kelvin temperature supplies the default.
        """
        from ase.units import Hartree, _aut

        root = ElementTree.parse(file).getroot()
        baths = [node for node in root.iter("thermostat") if node.get("mode") in ("gle", "nm_gle", "piglet")]
        if len(baths) != 1:
            raise ValueError("expected one gle, nm_gle or piglet thermostat in the XML")
        temp = root.find(".//ensemble/temperature")
        if temp is not None and temp.get("units") == "kelvin":
            declared = float(temp.text)
            if temperature is not None and not np.isclose(temperature, declared, rtol=1e-8, atol=0):
                raise ValueError(f"GLE XML ensemble temperature is {declared:g} K, requested {temperature:g} K")
            temperature = declared
        elif temperature is None:
            raise ValueError("supply the physical temperature in kelvin for these GLE matrices")
        matrices = []
        for name in ("A", "C"):
            node = baths[0].find(name)
            if node is None or not re.fullmatch(r"\(\s*\d+(?:\s*,\s*\d+){1,2}\s*\)", node.get("shape", "")):
                raise ValueError(f"missing GLE matrix {name} or its shape")
            shape = tuple(int(x) for x in node.get("shape")[1:-1].split(","))
            raw = (node.text or "").strip().strip("[]").replace(",", " ").split()
            array = np.array(raw, dtype=float).reshape(shape)
            unit = node.get("units", "atomic_unit").lower()
            factors = ({"atomic_unit": 1e-15 / _aut, "inversefemtosecond": 1.0,
                        "inversepicosecond": 0.001} if name == "A" else
                       {"atomic_unit": Hartree / units.kB, "kelvin": 1.0, "electronvolt": 1 / units.kB})
            if unit not in factors:
                raise ValueError(f"unsupported GLE matrix {name} units {unit!r}")
            matrices.append((array if array.ndim == 3 else array[None]) * factors[unit])
        return cls(*matrices, temperature=temperature)

    def to_dict(self):
        """Include the fit itself so checkpoints can validate it on restart."""
        return dict(type="PIGLET", A=self.A.tolist(), C=self.C.tolist(), temperature=self.temperature)

    def propagator(self, delta_fs):
        """Return exp(-A Δt) and a factor of C - exp(-A Δt) C exp(-A Δt)ᵀ, in eV units."""
        from scipy.linalg import expm

        if not np.isfinite(delta_fs) or delta_fs <= 0:
            raise ValueError("GLE timestep must be positive and finite")
        drift = np.stack([expm(-a * delta_fs) for a in self.A])
        cov = self.C * units.kB
        q = cov - drift @ cov @ drift.swapaxes(-2, -1)
        # Keep the stationary-covariance formula for well-resolved steps. Any nearly deterministic
        # direction can lose its noise under that subtraction, even with strong damping in other modes.
        weakest = np.linalg.eigvalsh((q + q.swapaxes(-2, -1)) * .5)[:, 0]
        unresolved = weakest <= np.sqrt(np.finfo(float).eps) * np.max(abs(cov), axis=(1, 2))
        for i in np.flatnonzero(unresolved):
            q[i] = units.kB * _integrated_noise(self.A[i], self.C[i], delta_fs)
        return drift, _factor(q)


class ModeGLE:
    """Device coefficients and auxiliary momenta for the live walkers of one run."""

    def __init__(self, thermostat, state, delta_fs):
        import torch

        drift, noise = thermostat.propagator(delta_fs)
        self.drift, self.noise, self.root = [torch.as_tensor(a, device=state.device)
                                             for a in (drift, noise, thermostat.root)]
        self.sqrt_mass = state.masses.sqrt()[None, :, None, None]
        self.aux = state.q.new_zeros((*state.q.shape, len(drift[0]) - 1))

    @staticmethod
    def _mix(matrix, x):
        # Each (mode, atom, Cartesian component) has its own small matrix-vector product.
        return (matrix[:, None, None] * x.unsqueeze(-2)).sum(-1)

    def _noise(self, xi, keys, tag):
        import torch

        from .noise import normals_tagged

        # Stream zero is the physical thermostat or its initial draw. Auxiliary draws
        # use disjoint stream IDs, also separate for initialisation (negative counter).
        return torch.stack([xi] + [normals_tagged(keys, tag, 4 + i) for i in range(self.aux.shape[-1])], dim=-1)

    def initialise(self, xi, keys, tag):
        draws = self._noise(xi, keys, tag)
        momenta = self._mix(self.root, draws) * self.sqrt_mass
        self.aux.copy_(momenta[..., 1:])
        return momenta[..., 0]

    def apply(self, momenta, xi, keys, tag):
        import torch

        old = torch.cat((momenta[..., None], self.aux), dim=-1)
        new = self._mix(self.drift, old) + self.sqrt_mass * self._mix(self.noise, self._noise(xi, keys, tag))
        self.aux.copy_(new[..., 1:])
        return new[..., 0]

    def aux_kinetic(self):
        """Sum of auxiliary kinetic energies per atom (eV)."""
        return 0.5 * (self.aux / self.sqrt_mass).square().sum(dim=(0, 2, 3))
