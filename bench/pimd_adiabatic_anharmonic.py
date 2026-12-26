"""Two-bead anharmonic centroid spectra against the adiabatic limit, without a trained model.

The centroid c and half bead separation y have physical positions c±y in units of the
classical harmonic thermal width. Energy and time units are kBT and 1/omega_stretch.
With spring frequency s and internal fictitious mass mu=(s/Omega)^2 the internal
Hamiltonian is p_y²/(2 mu) + s² y²/2. Quadrature supplies the equilibrium initial
positions and the two conditional mean forces used as spectral references.
"""

import argparse

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import logsumexp

from turbomace import units
from turbomace.pimd.rpmd import C_CM_PER_FS


def polynomial(x):
    return x**2 * (0.5 + x * (1 / 6 + 0.04 * x))


def gradient(x):
    return x * (1 + x * (0.5 + 0.16 * x))


def centroid_reference(grid, spring, physical_weight):
    """Conditional physical force and marginal centroid PDF at physical T.

    physical_weight = T/Te gives the Te-PIGS PMF. The log partition function
    of the conditional internal integral is divided by that weight to convert
    its potential of mean force to physical-temperature units.
    """
    c, y = grid[:, None], grid[None, :]
    left, right = c - y, c + y
    energy = 0.5 * physical_weight * (polynomial(left) + polynomial(right)) + 0.5 * (spring * y)**2
    log_z = logsumexp(-energy, axis=1)
    conditional = np.exp(-energy - log_z[:, None])
    density = np.exp((log_z - log_z.max()) / physical_weight)
    force = -(conditional * (gradient(left) + gradient(right))).sum(axis=1) / 2
    return density, force, conditional


def quantile(grid, density, uniforms):
    cdf = cumulative_trapezoid(density, grid, initial=0)
    return np.interp(uniforms * cdf[-1], cdf, grid)


def centroid_velocity(grid, force, c, v, steps, dt, stride):
    history = [v.copy()]
    f = np.interp(c, grid, force)
    for step in range(1, steps + 1):
        v += dt / 2 * f
        c += dt * v
        f = np.interp(c, grid, force)
        v += dt / 2 * f
        if step % stride == 0:
            history.append(v.copy())
    return np.asarray(history)


def velocities(c, y, v, normal, spring, omega, steps, dt, stride, rng):
    """BCOCB with exact internal Langevin O; each C is the square root of the Cayley spring step."""
    mass = (spring / omega)**2
    w = normal / np.sqrt(mass)
    angle = np.arctan(omega * dt / 2)
    cosine, sine = np.cos(angle), np.sin(angle)
    decay = np.exp(-omega * dt)
    noise = np.sqrt(-np.expm1(-2 * omega * dt) / mass)

    def forces():
        l, r = gradient(c - y), gradient(c + y)
        return -(l + r) / 2, (l - r) / (2 * mass)

    fc, fy = forces()
    history = [v.copy()]
    for step in range(1, steps + 1):
        v += dt / 2 * fc
        w += dt / 2 * fy
        c += dt * v
        y, w = cosine * y + sine / omega * w, cosine * w - sine * omega * y
        w = decay * w + noise * rng.normal(size=len(c))
        y, w = cosine * y + sine / omega * w, cosine * w - sine * omega * y
        fc, fy = forces()
        v += dt / 2 * fc
        w += dt / 2 * fy
        if step % stride == 0:
            if not np.isfinite(v).all() or max(abs(c).max(), abs(y).max()) > 100:
                return None  # numerical escape outside the entire sampled thermal domain
            history.append(v.copy())
    return np.asarray(history)


def band_moment(history, stride_fs):
    """First moment of centroid velocity power between 1000 and 6500 cm^-1 per independent replica."""
    freq = np.fft.rfftfreq(len(history), stride_fs) / C_CM_PER_FS
    band = (freq >= 1000) & (freq <= 6500)
    power = abs(np.fft.rfft(history * np.hanning(len(history))[:, None], axis=0)[band])**2
    return (freq[band] @ power) / power.sum(axis=0)


def study(replicas=256, duration=200., seed=539):
    if replicas < 2 or duration < 40 or not np.isfinite(duration) or duration * 2 != int(duration * 2):
        raise ValueError("use at least two replicas and a duration of at least 40 fs on a 0.5 fs grid")
    step_fs, stretch, temperature, elevated = 0.5, 3600., 100., 600.
    physical = 2 * np.pi * C_CM_PER_FS * stretch
    # P=2 Trotter has one internal frequency 2 P kBT_e/hbar before spring rescaling.
    spring = 4 * units.kB * elevated * units.fs / (units.hbar * physical) * np.sqrt(temperature / elevated)
    grid = np.linspace(-12, 12, 1201)
    rng = np.random.default_rng(seed)
    u, uy = rng.uniform(size=(2, replicas))
    v, normal = rng.normal(size=(2, replicas))
    rows = {}
    for name, weight in (("Te-PIGS PMF", temperature / elevated), ("Modified PMF", 1.0)):
        density, force, conditional = centroid_reference(grid, spring, weight)
        c = quantile(grid, density, u)
        dt = 0.025
        history = centroid_velocity(grid, force, c.copy(), v.copy(), round(duration / dt), physical * dt,
                                    round(step_fs / dt))
        rows[name] = band_moment(history, step_fs)
    # Sample y given each continuous c by interpolating the conditional cumulative distribution.
    right = np.clip(np.searchsorted(grid, c), 1, len(grid) - 1)
    fraction = (c - grid[right - 1]) / (grid[right] - grid[right - 1])
    y = np.array([quantile(grid, (1 - f) * conditional[j-1] + f * conditional[j], val)
                  for j, f, val in zip(right, fraction, uy)])
    for omega, dt in ((40000, .01), (20000, .01), (10000, .01), (10000, .05), (10000, .25)):
        with np.errstate(over="ignore", invalid="ignore"):
            history = velocities(c.copy(), y.copy(), v.copy(), normal, spring, omega / stretch,
                                 round(duration / dt), physical * dt, round(step_fs / dt),
                                 np.random.default_rng(seed + 1))
        rows[f"{omega} cm^-1, {dt:g} fs"] = band_moment(history, step_fs) if history is not None else None
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replicas", type=int, default=256)
    p.add_argument("--duration", type=float, default=200., help="per-replica time in fs")
    p.add_argument("--seed", type=int, default=539)
    args = p.parse_args()
    rows = study(args.replicas, args.duration, args.seed)
    for name, values in rows.items():
        if values is None:
            print(f"{name:24s} unstable")
            continue
        difference = values - rows["Te-PIGS PMF"]
        error = difference.std(ddof=1) / np.sqrt(len(values))
        print(f"{name:24s} mean {values.mean():.1f} cm^-1; paired shift from Te-PIGS {difference.mean():+.1f} ± {error:.1f}")
