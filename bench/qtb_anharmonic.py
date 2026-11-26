"""Quantum thermal bath leakage in a resonant anharmonic two-atom trap (#532).

Each Cartesian direction is an independent copy of the same coupled oscillator.
For dimensionless coordinates x, y the potential is
    V = hbar*w_h/2 (x - lambda*y**2)**2 + hbar*w_l/2 y**2.
Physical coordinates are ell_h*x and ell_l*y, ell=sqrt(hbar/(m*w)), with unit masses.
The cubic coupling transfers two low-frequency quanta into one high-frequency quantum.
The quartic term bounds the potential at large displacement. Energies below are
per Cartesian direction. The pair-distance distribution uses all three directions.
"""

import argparse
import json

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.signal import fftconvolve
from scipy.special import eval_hermite, factorial, roots_hermite

from turbomace import units
from turbomace.md import AdaptiveQTB, QTB
from turbomace.md.stepper import MDState

TEMPERATURE = 80.0
COUPLING = 0.08
FREQUENCIES = np.array([1400., 700.]) * 2 * np.pi * 299_792_458e-13  # rad/fs
QUANTA = units.hbar / units.fs * FREQUENCIES  # eV
LENGTHS = np.sqrt(units.hbar * units.fs / FREQUENCIES)  # Å at unit mass
RADII = np.array([0.2, 0.3, 0.4, 0.5])
FIELDS = ["K_high_eV", "K_low_eV", "V_eV", *[f"P(r<{r:.1f}A)" for r in RADII]]


def pair_cdf(vectors, weights, basis):
    """Quantum P(|r1-r2| < R). Each direction has the same independent separation distribution."""
    # Rotate the coordinate pair so s is its dimensionless separation. Integrate the orthogonal z
    # with Gauss-Hermite quadrature, exact for the basis polynomials; exp(-s²-z²) is rotationally invariant.
    s = np.linspace(-6, 6, 1201)
    z, wz = roots_hermite(2 * basis)
    length = np.linalg.norm(LENGTHS)
    a, b = LENGTHS / length
    x, y = a * s[:, None] + b * z, -b * s[:, None] + a * z
    def polynomials(q):
        return np.stack([eval_hermite(n, q) / np.sqrt(2.**n * factorial(n)) for n in range(basis)], axis=-1)

    hx, hy = polynomials(x), polynomials(y)
    density = np.zeros(len(s))
    for vec, w in zip(vectors[:, weights > 1e-12].T, weights[weights > 1e-12]):
        amplitude = ((hx @ vec.reshape(basis, basis)) * hy).sum(axis=-1)
        density += w * ((amplitude**2) @ wz)
    density *= np.exp(-s**2)
    # R² is the sum of three independent squared separations. Deposit on the two nearest
    # grid points and convolve their probabilities, then integrate up to each requested radius.
    spacing = 1e-4
    pos = (length * s)**2 / spacing
    idx = pos.astype(int)
    hist = np.zeros(idx.max() + 2)
    np.add.at(hist, idx, density * (1 - (pos - idx)))
    np.add.at(hist, idx + 1, density * (pos - idx))
    hist /= hist.sum()
    total = fftconvolve(fftconvolve(hist, hist), hist)
    return np.interp(RADII**2 / spacing, np.arange(len(total)) + 0.5, total.cumsum())


def quantum_reference(basis=16, beads=None):
    """Thermal trace in a product oscillator basis, or the symmetric primitive ring-polymer trace."""
    # Four extra levels give the exact matrix elements of y**4 before projecting onto the chosen basis.
    n = basis + 4
    upper = np.diag(np.sqrt(np.arange(1, n) / 2), 1)
    x = upper + upper.T
    powers = [np.linalg.matrix_power(x, j)[:basis, :basis] for j in range(5)]
    eye, x1, x2, _, x4 = powers
    kin = np.diag(np.arange(basis) + 0.5) - 0.5 * x2
    high, low = QUANTA
    kh = high * np.kron(kin, eye)
    kl = low * np.kron(eye, kin)
    v = (0.5 * high * (np.kron(x2, eye) - 2 * COUPLING * np.kron(x1, x2) + COUPLING**2 * np.kron(eye, x4))
         + 0.5 * low * np.kron(eye, x2))
    beta = 1 / (units.kB * TEMPERATURE)

    if beads is None:
        energy, vectors = eigh(kh + kl + v)
        weight = np.exp(-beta * (energy - energy[0]))
        weight /= weight.sum()
        rho_v = rho_k = (vectors * weight) @ vectors.T
    else:
        def half_step(op):
            energy, vec = eigh(op)
            return (vec * np.exp(-0.5 * beta / beads * energy)) @ vec.T

        # G = exp(-beta*T/2P) exp(-beta*V/2P). G.T G and G G.T have identical spectra.
        # Inserting V at a bead uses the former. Differentiating the kinetic propagator
        # w.r.t. mass inserts K into the latter, on the kinetic side of the splitting.
        g = half_step(kh + kl) @ half_step(v)
        u, singular, vt = np.linalg.svd(g, full_matrices=False)
        weight = (singular / singular[0])**(2 * beads)
        weight /= weight.sum()
        vectors = vt.T
        rho_v = (vectors * weight) @ vectors.T
        rho_k = (u * weight) @ u.T

    energies = [np.sum(rho_k * kh), np.sum(rho_k * kl), np.sum(rho_v * v)]
    return np.r_[energies, pair_cdf(vectors, weight, basis)]


def sample(bath, replicas, steps, seed):
    """Independent atom pairs under the MD mid-step component, with tensorized analytic force kicks."""
    st = MDState()
    st.timestep = 0.5
    st.dt = st.timestep * units.fs
    st.kt = torch.tensor([TEMPERATURE * units.kB], dtype=torch.float64)
    st.keys = torch.arange(2 * replicas)
    st.system = torch.zeros_like(st.keys)
    st.mass = st.inv_mass = torch.ones(2 * replicas, dtype=torch.float64)
    st.S, st.seed, st.fix_com = 1, seed, False
    rng = np.random.default_rng(10)
    shape = (replicas, 2, 3)
    positions = torch.tensor(rng.normal(size=shape) * LENGTHS[None, :, None] / np.sqrt(2))
    velocities = torch.tensor(rng.normal(size=shape) * np.sqrt(QUANTA[None, :, None] / 2))
    st.vel = velocities.reshape(-1, 3)
    st.cstate = bath.init_state(st)
    length = torch.tensor(LENGTHS)[None, :, None]
    high, low = QUANTA

    def force(q):
        a = q[:, 0] - COUPLING * q[:, 1].square()
        return torch.stack([-high * a, 2 * high * COUPLING * q[:, 1] * a - low * q[:, 1]], dim=1) / length

    f = force(positions / length)
    obs = np.zeros((replicas, len(FIELDS)))
    frames = 0
    for st.nstep in range(1, steps + 1):
        velocities.add_(f, alpha=0.5 * st.dt)
        positions.add_(velocities, alpha=0.5 * st.dt)
        bath.apply(st, None)
        positions.add_(velocities, alpha=0.5 * st.dt)
        q = positions / length
        f = force(q)
        velocities.add_(f, alpha=0.5 * st.dt)
        if st.nstep > steps // 2 and st.nstep % 16 == 0:
            potential = 0.5 * high * (q[:, 0] - COUPLING * q[:, 1].square()).square() + 0.5 * low * q[:, 1].square()
            obs[:, :2] += 0.5 * velocities.square().mean(-1).numpy()
            obs[:, 2] += potential.mean(-1).numpy()
            distance = torch.linalg.vector_norm(positions[:, 0] - positions[:, 1], dim=1).numpy()
            obs[:, 3:] += distance[:, None] < RADII
            frames += 1
    return obs / frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--replicas", type=int, default=48)
    args = parser.parse_args()
    if args.steps < 32 or args.replicas < 2:
        parser.error("use at least 32 steps and two replicas to estimate uncertainty")
    reference = {str(n): quantum_reference(n).tolist() for n in (12, 16)}
    primitive = {str(p): quantum_reference(16, beads=p).tolist() for p in (64, 128, 256)}
    result = dict(fields=FIELDS, steps=args.steps, replicas=args.replicas, temperature_K=TEMPERATURE,
                  exact_by_basis=reference, primitive_by_beads=primitive, baths={})
    for friction in (0.002, 0.01):
        common = dict(friction=friction, cutoff=3500, segment=256)
        values = {}
        for bath in [QTB(**common), AdaptiveQTB(**common, rate=0.09, memory=0.8)]:
            values[type(bath).__name__] = sample(bath, args.replicas, args.steps, seed=17)
        values["paired_adaptive_minus_qtb"] = values["AdaptiveQTB"] - values["QTB"]
        result["baths"][str(friction)] = {
            name: dict(mean=v.mean(axis=0).tolist(), se=(v.std(axis=0, ddof=1) / np.sqrt(len(v))).tolist())
            for name, v in values.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
