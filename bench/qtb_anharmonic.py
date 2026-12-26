"""Quantum thermal bath leakage in a resonant anharmonic two-atom trap.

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
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import eigh, solve_discrete_lyapunov
from scipy.signal import fftconvolve
from scipy.special import eval_hermite, factorial, gammainc, roots_hermite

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


def harmonic_reference():
    """Uncoupled oscillator energies and exact Maxwell distribution of the separation."""
    width = 0.5 / np.tanh(QUANTA / (2 * units.kB * TEMPERATURE))
    kinetic = 0.5 * QUANTA * width
    variance = LENGTHS**2 @ width
    return np.r_[kinetic, kinetic.sum(), gammainc(1.5, RADII**2 / (2 * variance))]


def potential_force(q, length, coupling=COUPLING):
    """Energy per Cartesian direction and physical forces for the same pair in both drivers."""
    high, low = QUANTA
    delta = q[:, 0] - coupling * q[:, 1].square()
    potential = 0.5 * high * delta.square() + 0.5 * low * q[:, 1].square()
    force = torch.stack([-high * delta, 2 * high * coupling * q[:, 1] * delta - low * q[:, 1]], dim=1)
    return potential, force / length


def correct_position_spectrum(theta, friction, dt):
    """Undo harmonic broadening of the position variance at the bath's active FFT bins.

    Discrete-time version of Mauger et al. (2021), SI Eq. 10. In (omega0*q, v)
    coordinates with unit mass the exact target variance is theta(omega0).
    Integrate the harmonic response to the actual finite impulse response noise filter.
    This diagnostic uses no information about the anharmonic potential or its reference.
    """
    segment = 2 * (len(theta) - 1)
    bins = np.flatnonzero(theta[1:] > 0) + 1
    phases = 2 * np.pi * bins / segment  # oscillator frequency times the MD step
    if not len(bins) or phases[-1] >= 2:
        raise ValueError("harmonic correction requires active oscillator bins within the stable Verlet range")
    gd = friction * dt
    response = []
    for phase in phases:
        drift = np.array([[1., phase / 2], [0., 1.]])
        kick = np.array([[1., 0.], [-phase / 2, 1.]])
        bath = np.diag([1., (1 - gd / 2) / (1 + gd / 2)])
        step = kick @ drift @ bath @ drift @ kick
        impulse = (kick @ drift)[:, 1] * np.sqrt(2 * gd) / (1 + gd / 2)
        # The impulse response is g_t = (step^t @ impulse)[0]. Its lag-k
        # autocorrelation is impulse.T @ gram @ step^k @ impulse. Convolution
        # with the filter below therefore gives the exact discrete stationary
        # variance even for a resonance much narrower than one frequency bin.
        gram = solve_discrete_lyapunov(step.T, np.diag([1., 0.]))
        projected = impulse @ gram
        state = impulse
        kernel = np.empty(segment)
        for lag in range(segment):
            kernel[lag] = projected @ state
            state = step @ state
        kernel[1:] *= 2
        response.append(kernel)
    response = np.asarray(response)
    amplitude = np.sqrt(theta)
    for _ in range(100):
        taps = np.roll(np.fft.irfft(amplitude), segment // 2)
        measured = response @ fftconvolve(taps, taps[::-1])[segment - 1:]
        ratio = theta[bins] / measured
        if np.max(abs(ratio - 1)) < 1e-7:
            return amplitude**2
        amplitude[bins] *= ratio**0.4
    raise RuntimeError("position-spectrum correction did not converge at all active bins")


class PositionCorrectedAdaptiveQTB(AdaptiveQTB):
    """Benchmark the predicted positional correction with the same production feedback."""

    def _spectrum(self, st):
        original = super()._spectrum(st)
        curves = [correct_position_spectrum(row, self.friction, st.timestep) for row in original.cpu().numpy()]
        return original.new_tensor(np.stack(curves))


class ResonantPair:
    """Analytic CPU potential for the public PIMD bead force adapter."""

    device, precision, r_max = "cpu", "fp64", 0.1
    is_cuda = is_metal = False

    def __init__(self):
        self.engine = SimpleNamespace(set_present_elements=lambda elements: None)

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                      version=-1, forces=True, virial=False, **kwargs):
        length = positions.new_tensor(LENGTHS)[None, :, None]
        q = positions.reshape(n_systems, 2, 3) / length
        energy, force = potential_force(q, length)
        return dict(energy=energy.sum(1), forces=force.reshape(-1, 3))


def sample_pimd(beads, replicas, steps, seed):
    """Independent PILE walkers. Kinetic energy is centroid-virial and the distance uses each bead."""
    from ase import Atoms
    from turbomace.pimd import PILE, pimd

    molecule = Atoms("H2", positions=[[.01, 0., 0.], [-.01, 0., 0.]], masses=[1., 1.])
    runs = pimd([molecule.copy() for _ in range(replicas)], ResonantPair(), temperature=TEMPERATURE,
                beads=beads, steps=steps, timestep=0.5, init="free", seed=seed, thermostat=PILE(tau=10),
                splitting="bcocb", free_ring="cayley", log_interval=16,
                trajectory_interval=16, beads_in_trajectory=True)
    rows = []
    for run in runs:
        if run.failed or run.steps != steps:
            raise RuntimeError("PIMD reference trajectory stopped before its final step")
        keep = run.trajectory_steps > steps // 2
        potential = run.log["potential"][run.log["step"] > steps // 2].mean() / 3
        kinetic = run.kinetic_cv_atoms[keep].mean(axis=0) / 3
        paths = run.trajectory[keep]
        distance = np.linalg.norm(paths[:, :, 0] - paths[:, :, 1], axis=-1)
        rows.append(np.r_[kinetic, potential, (distance[..., None] < RADII).mean(axis=(0, 1))])
    return np.array(rows)


def sample(bath, replicas, steps, seed, *, coupling=COUPLING, pairs_per_system=1):
    """Independent systems of resonant pairs with tensorized analytic force kicks.

    Each system has two site types (high and low frequency). When several
    pairs share feedback, average them before estimating the standard error.
    """
    if pairs_per_system < 1 or replicas % pairs_per_system:
        raise ValueError("pairs_per_system must divide replicas")
    systems = replicas // pairs_per_system
    st = MDState()
    st.timestep = 0.5
    st.dt = st.timestep * units.fs
    st.kt = torch.full((systems,), TEMPERATURE * units.kB, dtype=torch.float64)
    st.keys = torch.arange(2 * replicas)
    st.system = st.keys // (2 * pairs_per_system)
    st.items = [SimpleNamespace(numbers=np.tile([1, 2], pairs_per_system)) for _ in range(systems)]
    st.mass = st.inv_mass = torch.ones(2 * replicas, dtype=torch.float64)
    st.S, st.seed, st.fix_com = systems, seed, False
    rng = np.random.default_rng(10)
    shape = (replicas, 2, 3)
    positions = torch.tensor(rng.normal(size=shape) * LENGTHS[None, :, None] / np.sqrt(2))
    velocities = torch.tensor(rng.normal(size=shape) * np.sqrt(QUANTA[None, :, None] / 2))
    st.vel = velocities.reshape(-1, 3)
    st.cstate = bath.init_state(st)
    length = torch.tensor(LENGTHS)[None, :, None]
    _, f = potential_force(positions / length, length, coupling)
    obs = np.zeros((replicas, len(FIELDS)))
    frames = 0
    for st.nstep in range(1, steps + 1):
        velocities.add_(f, alpha=0.5 * st.dt)
        positions.add_(velocities, alpha=0.5 * st.dt)
        bath.apply(st, None)
        positions.add_(velocities, alpha=0.5 * st.dt)
        q = positions / length
        potential, f = potential_force(q, length, coupling)
        velocities.add_(f, alpha=0.5 * st.dt)
        if st.nstep > steps // 2 and st.nstep % 16 == 0:
            obs[:, :2] += 0.5 * velocities.square().mean(-1).numpy()
            obs[:, 2] += potential.mean(-1).numpy()
            distance = torch.linalg.vector_norm(positions[:, 0] - positions[:, 1], dim=1).numpy()
            obs[:, 3:] += distance[:, None] < RADII
            frames += 1
    return (obs / frames).reshape(systems, pairs_per_system, -1).mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--replicas", type=int, default=48)
    parser.add_argument("--segment", type=int, default=256)
    parser.add_argument("--cutoff", type=float, default=3500.)
    parser.add_argument("--friction", type=float, nargs="+", default=[0.002, 0.01])
    parser.add_argument("--rate", type=float, default=0.09)
    parser.add_argument("--memory", type=float, default=0.8)
    parser.add_argument("--element-pairs", type=int, default=0,
                        help="also test element feedback shared across this many pairs per independent system")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--position-correction", action="store_true",
                        help="also test harmonic finite-friction compensation of the random force")
    parser.add_argument("--harmonic-control", action="store_true",
                        help="repeat with uncoupled oscillators and the same noise to isolate the coupling response")
    parser.add_argument("--pimd-beads", type=int, nargs="+", help="also sample reference paths with native PILE")
    parser.add_argument("--pimd-replicas", type=int, default=8)
    parser.add_argument("--pimd-steps", type=int, default=2048)
    args = parser.parse_args()
    if args.steps < 32 or args.replicas < 2:
        parser.error("use at least 32 steps and two replicas to estimate uncertainty")
    if args.element_pairs and (args.element_pairs < 1 or args.replicas % args.element_pairs
                               or 2 * args.element_pairs > args.replicas):
        parser.error("--element-pairs must divide --replicas into at least two independent systems")
    if args.pimd_beads and (args.pimd_steps < 32 or args.pimd_replicas < 2):
        parser.error("PIMD needs two replicas and at least 32 steps")
    reference = {str(n): quantum_reference(n).tolist() for n in (12, 16)}
    primitive = {str(p): quantum_reference(16, beads=p).tolist() for p in (64, 128, 256)}
    result = dict(fields=FIELDS, steps=args.steps, replicas=args.replicas, temperature_K=TEMPERATURE,
                  exact_by_basis=reference, primitive_by_beads=primitive, baths={}, seed=args.seed,
                  segment=args.segment, cutoff_cm1=args.cutoff, rate=args.rate, memory=args.memory, smooth=False)
    def summarize(rows):
        return dict(mean=rows.mean(axis=0).tolist(), se=(rows.std(axis=0, ddof=1) / np.sqrt(len(rows))).tolist())

    if args.element_pairs:
        result["pairs_per_system"] = args.element_pairs
        result["independent_systems"] = args.replicas // args.element_pairs
    if args.harmonic_control:
        harmonic = harmonic_reference()
        quantum_shift = reference["16"] - harmonic
        result["harmonic_reference"] = harmonic.tolist()
        result["quantum_coupling_shift"] = quantum_shift.tolist()

    if args.pimd_beads:
        result["pimd_steps"] = args.pimd_steps
        result["pimd_replicas"] = args.pimd_replicas
        result["pimd"] = {str(p): summarize(sample_pimd(p, args.pimd_replicas, args.pimd_steps, args.seed))
                          for p in args.pimd_beads}
    for friction in args.friction:
        # The published comparison and the impulse response in correct_position_spectrum use the sharp cutoff.
        common = dict(friction=friction, cutoff=args.cutoff, segment=args.segment, smooth=False)
        values = {}
        feedback = dict(rate=args.rate, memory=args.memory)
        baths = [QTB(**common), AdaptiveQTB(**common, **feedback)]
        if args.position_correction:
            baths.append(PositionCorrectedAdaptiveQTB(**common, **feedback))
        if args.element_pairs:
            baths.append(AdaptiveQTB(**common, **feedback, group_by="element"))
        for bath in baths:
            name = "AdaptiveQTB_element" if getattr(bath, "group_by", None) == "element" else type(bath).__name__
            runs = dict(seed=args.seed, pairs_per_system=args.element_pairs or 1)
            rows = sample(bath, args.replicas, args.steps, **runs)
            values[name] = rows
            if args.harmonic_control:
                control = sample(bath, args.replicas, args.steps, coupling=0., **runs)
                values[name + "_harmonic_error"] = control - harmonic
                values[name + "_coupling_shift_error"] = rows - control - quantum_shift
        values["paired_adaptive_minus_qtb"] = values["AdaptiveQTB"] - values["QTB"]
        if args.element_pairs:
            values["paired_element_minus_atom"] = values["AdaptiveQTB_element"] - values["AdaptiveQTB"]
        result["baths"][str(friction)] = {name: summarize(v) for name, v in values.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
