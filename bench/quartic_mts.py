"""Opt-in multiple time stepping experiment on elemental diamond lattices.

Use python -m bench.quartic_mts --experimental --model PATH --seed INTEGER.
A conservative fit supplies the inner force in a reversible split integrator.
Full model corrections act every 2, 4 or 8 fs. This study supports only the
specified periodic crystals of carbon, silicon and germanium. A passing run establishes limited NVE diagnostics for one trajectory.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.build import bulk

from bench.suite import _peak_rss_bytes
from turbomace import load
from turbomace.neighbors import build_graph


STEP = .04
RADIAL = .12
DEGREES = 5
AXES = (0, 1, 2)

# Fixed test geometries in Angstrom. Each lattice is fitted independently.
LATTICES = {"Si": 5.43, "Ge": 5.658, "C": 3.567}


def lattice(args):
    return bulk(args.element, "diamond", a=LATTICES[args.element], cubic=True)


def tensor(x):
    return torch.as_tensor(x, device="cuda")


def check_positions(y, reference):
    # A fixed cell and a 2 Å skin allow less than 1 Å per atom.
    displacement = np.linalg.norm(y - reference, axis=1).max()
    if not displacement < 1.0:
        raise ValueError("invalid coordinates or displacement outside the fixed list")
    return float(displacement)


def force_evaluator(model, atoms):
    host, *_ = build_graph([atoms], model.r_max + 2., model.species_of)
    graph = model.device_graph(host, repeated=False)
    reference = atoms.positions.copy()

    def full(y):
        full.peak = max(full.peak, check_positions(y, reference))
        graph.positions = y
        return model.compute_graph(graph, forces=True, virial=False)

    full.peak = 0.
    return full


class Tetrahedra:
    """Map both diamond sublattices to the same four outgoing bonds."""

    def __init__(self, model, atoms):
        # Diamond first and second shells lie at sqrt(3)/4 and sqrt(2)/2 times a.
        a0 = (8 * atoms.get_volume() / len(atoms)) ** (1 / 3)
        g, *_ = build_graph([atoms], .55 * a0, model.species_of)
        a, b = g.receiver, g.sender
        d = atoms.positions[b] - atoms.positions[a] - g.shifts
        orientation = np.sign(d.prod(axis=1))
        sign = np.empty(len(atoms))
        sign[a] = orientation
        directed = d * orientation[:, None]
        slot = ((directed[:, 0] > 0).astype(int) * 2 + (directed[:, 1] > 0))
        nbr = np.full((len(atoms), 4), -1, dtype=np.int64)
        nbr[a, slot] = b
        r = np.zeros((4, 3))
        r[slot] = directed
        if (len(g.sender) != 4 * len(atoms) or (nbr < 0).any()
                or not np.all(nbr[nbr, np.arange(4)] == np.arange(len(atoms))[:, None])
                or not np.allclose(directed, r[slot]) or not np.array_equal(sign[b], -sign[a])):
            raise ValueError("expected a diamond lattice with four matched nearest neighbours")
        self.sign = tensor(sign[:, None])
        self.nbr = tensor(nbr)
        self.other = tensor(nbr * 4 + np.arange(4))

    def features(self, displacement):
        return (displacement[self.nbr] - displacement[:, None]).flatten(1) * self.sign

    def force(self, gradients):
        # Both ends see the same signed bond difference, with opposite signs
        # in the force. This enforces exact translational invariance analytically.
        local = gradients.view(-1, 4, 3)
        incoming = gradients.view(-1, 3)[self.other]
        return self.sign * (local + incoming).sum(1)


def derivatives(order):
    terms = np.array(list(itertools.combinations_with_replacement(range(12), order)))
    return [(tensor(terms[:, k].copy()), tensor(np.delete(terms, k, axis=1))) for k in range(order)]


def design(tetra, z, terms):
    """Forces from each independent monomial of a shared site energy."""
    cols = torch.arange(len(terms[0][0]), device=z.device)
    design = z.new_zeros((len(z), 3, len(cols)))
    for axis, inputs in terms:
        grad = z[:, inputs].prod(-1)
        pair = grad + grad[tetra.nbr[:, axis // 3], cols]
        design.scatter_add_(1, (axis % 3)[None, None].expand(len(z), 1, -1), pair[:, None])
    return (design * tetra.sign[:, :, None]).flatten(0, 1)


def coefficients(weights, terms):
    """Turn independent energy coefficients into a dense gradient contraction."""
    mat = weights.new_zeros((12 ** (len(terms) - 1), 12))
    for axis, inputs in terms:
        row = inputs[:, 0]
        for col in inputs.T[1:]:
            row = row * 12 + col
        mat.index_put_((row, axis), weights, accumulate=True)
    return mat.view(144, -1)


def grad(z, mat):
    out = (z[:, :, None] * z[:, None, :]).flatten(1) @ mat
    if mat.shape[1] == 144:
        out = torch.bmm(z[:, None], out.view(-1, 12, 12)).squeeze(1)
    return out


class Radial:
    """Pair energy in bond stretch, separate for each reference shell.

    Its derivative begins at quadratic order to preserve the full Hessian.
    """
    def __init__(self, model, atoms):
        g, *_ = build_graph([atoms], model.r_max, model.species_of)
        i, j = g.receiver, g.sender
        vectors = atoms.positions[j] - atoms.positions[i] - g.shifts
        radius = np.linalg.norm(vectors, axis=1)
        keys = np.lexsort((radius, i))
        self.vectors = tensor(vectors[keys].reshape(len(atoms), -1, 3))
        self.j = tensor(j[keys].astype(np.int64).reshape(len(atoms), -1))
        lengths = radius[keys].reshape(len(atoms), -1)
        bins, shell, counts = np.unique(lengths[0].round(6), return_inverse=True, return_counts=True)
        if not len(bins) or not np.allclose(lengths, bins[shell]):
            raise ValueError("expected equivalent radial shells at every site")
        self.radius = tensor(lengths)
        self.counts = counts.tolist()
        self.shell = tensor(shell)

    def displacement(self, u):
        vec = self.vectors + (u[self.j] - u[:, None])
        r = torch.linalg.vector_norm(vec, dim=-1)
        return (r - self.radius) / RADIAL, vec / r[..., None]

    def design(self, u):
        z, axis = self.displacement(u)
        powers = torch.stack([z ** i for i in range(2, DEGREES + 2)], -1)
        chunks = [a.transpose(1, 2) @ b for a, b in
                  zip(axis.split(self.counts, dim=1), powers.split(self.counts, dim=1))]
        return torch.cat(chunks, -1).flatten(0, 1)

    def evaluate(self, u, weights, energy=False):
        z, axis = self.displacement(u)
        total = weights[-1]
        for w in reversed(weights[:-1]):
            total = w + z * total
        force = ((z.square() * total)[..., None] * axis).sum(1)
        if not energy:
            return force
        value = sum((z ** (j + 3) * w).sum() / (j + 3) for j, w in enumerate(weights))
        return force, value * (RADIAL * .5)


def harmonic(x, full, repeat):
    shape = (repeat,) * 3 + (24,)
    f0 = tensor(full(x)["forces"].copy())
    columns = []
    for i in range(24):
        d = np.zeros_like(x)
        d.flat[i] = 1.e-4
        plus = full(x + d)["forces"].copy()
        minus = full(x - d)["forces"]
        columns.append((plus - minus) / 2.e-4)
    matrix = tensor(np.stack(columns, -1)).view(*shape, 24)
    k = torch.fft.rfftn(matrix, dim=AXES)
    k = ((k + k.mH) * .5).contiguous()

    def force(u):
        q = torch.fft.rfftn(u.view(shape), dim=AXES)
        response = (k @ q.unsqueeze(-1)).squeeze(-1)
        return f0 + torch.fft.irfftn(response, s=shape[:3], dim=AXES).reshape_as(f0)

    force.matrix, force.zero = k, f0
    return force


def training(full, atoms):
    scale = [.015, .025, .035, .045, .055, .07]
    rng = np.random.default_rng(10017)
    x = atoms.positions
    for i in range(48):
        sigma = scale[i % len(scale)]
        dx = rng.normal(0, sigma, x.shape)
        yield dx, full(x + dx)['forces'], (STEP / sigma) ** 1.5
    mass = atoms.get_masses()[:, None]
    for t in (100, 300, 550):
        y = x.copy()
        v = rng.normal(size=x.shape)
        v -= v.mean(0)
        v *= np.sqrt(2 * t * units.kB * 3 * (len(x) - 1) / np.sum(mass * v**2))
        f = full(y)['forces']
        for i in range(256):
            v += f * (units.fs/2) / mass
            y += v * units.fs
            f = full(y)['forces']
            v += f * (units.fs/2) / mass
            if i >= 64 and i % 4 == 3:
                yield y - x, f, (300 / t) ** .65


def fit_correction(model, unit):
    atoms = unit * 4
    x = atoms.positions
    full = force_evaluator(model, atoms)
    reference = harmonic(x, full, 4)
    local, radial = Tetrahedra(model, atoms), Radial(model, atoms)
    terms = {i: derivatives(i) for i in (3, 4)}
    for i, (dx, forces, weight) in enumerate(training(full, atoms)):
        u = tensor(dx)
        target = tensor(forces) - reference(u)
        z = local.features(u) / STEP
        a = torch.cat([*(design(local, z, t) for t in terms.values()), radial.design(u)], dim=1)
        a = a * weight
        b = target.flatten() * weight
        if i == 0:
            gram, rhs = a.T @ a, a.T @ b
        else:
            gram.addmm_(a.T, a)
            rhs.addmv_(a.T, b)

    sizes = [len(t[0][0]) for t in terms.values()]
    gram.diagonal().mul_(1 + 1.e-8)
    weights = torch.linalg.solve(gram, rhs)
    if not torch.isfinite(weights).all():
        raise ValueError("non-finite coefficients in force fit")
    blocks = weights[:sum(sizes)].split(sizes)
    mats = {d: coefficients(v, terms[d]) for d, v in zip(terms, blocks)}
    return mats, weights[sum(sizes):].reshape(-1, DEGREES)


def correction(tetra, radial, params):
    mats, rad = params
    weights = rad[radial.shell].T.contiguous().unbind()

    def fn(u, energy=False):
        z = tetra.features(u) / STEP
        gradients = [grad(z, m) for m in mats.values()]
        force = tetra.force(sum(gradients))
        if energy:
            # Euler's identity for each homogeneous local polynomial.
            value = sum(STEP * (z * g).sum() / degree for degree, g in zip(mats, gradients))
            extra, e = radial.evaluate(u, weights, True)
            return force + extra, value + e
        return force + radial.evaluate(u, weights)

    return fn


def compose(reference, mass, jac, f0, m, repeat, stride=1.):
    """Combine m harmonic Verlet steps and two subtractions of the harmonic kick.

    Add a full-force half kick before and after this map. In each Fourier mode
    the state is (displacement, velocity, 1). The extra coordinate represents
    any finite reference force. Per-mode matrices use conventional column
    order, so the rightmost operation acts first.
    """
    if not np.all(mass == mass[0]):
        raise ValueError("this prototype requires one isotope")
    d = jac.shape[-1]
    dims = (0, 1, 2)
    shape = (repeat,) * 3
    h = units.fs * stride
    identity = torch.eye(2 * d + 1, dtype=jac.dtype, device=jac.device)
    kick = torch.zeros((*jac.shape[:3], 2 * d + 1, 2 * d + 1), dtype=jac.dtype, device=jac.device)
    kick[..., d:2*d, :d] = jac
    kick[..., d:2*d, -1] = torch.fft.rfftn(f0.reshape(*shape, d), dim=dims)
    kick *= .5 * h / mass[0, 0]
    drift = identity.clone()
    drift[:d, d:2*d] = identity[:d, :d] * h
    step = (identity + kick) @ drift @ (identity + kick)
    correction = identity - m * kick
    compiled = correction @ torch.linalg.matrix_power(step, m) @ correction
    linear = compiled[..., :-1, :-1].contiguous()
    shift = compiled[..., :-1, -1].contiguous()

    def advance(x, v):
        packed = np.stack((x - reference, v))
        z = torch.as_tensor(packed, device=jac.device).reshape(2, *shape, d)
        y = torch.fft.rfftn(z.movedim(0, -2).reshape(*shape, 2 * d), dim=dims)
        u = (linear @ y.unsqueeze(-1)).squeeze(-1) + shift
        out = torch.fft.irfftn(u, s=shape, dim=dims).reshape(*shape, 2, d)
        q, w = out.movedim(-2, 0).reshape(2, -1, 3).cpu().numpy()
        return q + reference, w

    return advance


def power(y):
    centered = y - np.mean(y, axis=0)
    trace = centered * np.hanning(len(y))[:, None, None]
    return np.square(np.abs(np.fft.rfft(trace, axis=0))).mean(axis=(1, 2))


def capture_interval(fn, m, x, mass, stride):
    # Full half kicks are applied on the host. The graph does m VV
    # steps with the two m-fold endpoint inner-force half kicks removed.
    dev = tensor(x)
    vel = torch.zeros_like(dev)
    ref = dev.clone()
    dt = units.fs * stride
    a = dt / mass[0, 0]

    def integrate():
        q, v = dev - ref, vel
        if m > 1:
            v = v - ((m - 1) * a / 2) * fn(q)
        for i in range(m):
            q = q + dt * v
            if i + 1 < m:
                v = v + a * fn(q)
        if m > 1:
            v = v - ((m - 1) * a / 2) * fn(q)
        return q + ref, v if m > 1 else v.clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            integrate()
    torch.cuda.current_stream().wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        y, w = integrate()

    def advance(x0, v0, _hold=(fn, ref)):
        dev.copy_(torch.from_numpy(x0))
        vel.copy_(torch.from_numpy(v0))
        g.replay()
        return y.cpu().numpy(), w.cpu().numpy()

    return advance


def trial(start, atoms, full, advance, m, duration, sample_fs):
    full.peak = 0.
    mass = atoms.get_masses()[:, None]
    x, v = [a.copy() for a in start]
    sample = np.random.default_rng(71).choice(len(x), 128, replace=False)
    t0 = perf_counter()
    result = full(x)
    energies, temperatures, rms, velocities = [], [], [], []
    for step in range(int(duration / m) + 1):
        i = step * m
        kinetic = .5 * (mass * v**2).sum()
        energies.append((result['energy'].item() + kinetic) * 1000 / len(x))
        if i % sample_fs == 0:
            temperatures.append(kinetic * 2 / units.kB / (3 * (len(x)-1)))
            rms.append(np.mean((x - atoms.positions)**2))
            velocities.append(v[sample].copy())
        if i == duration:
            break
        v += .5 * m * units.fs * result['forces'] / mass
        x, v = advance(x, v)
        result = full(x)
        v += .5 * m * units.fs * result['forces'] / mass
    elapsed = perf_counter() - t0
    times = np.arange(len(energies)) * m * .001
    spectrum = power(np.stack(velocities))
    if not 0 < spectrum.sum() < np.inf or not np.isfinite(energies).all():
        raise ValueError("invalid spectrum or energy")
    return dict(wall=elapsed, peak_displacement=full.peak,
                excursion=float(np.max(np.abs(energies - energies[0]))),
                drift=float(np.polyfit(times, energies, 1)[0]), temp=np.mean(temperatures),
                rms=np.sqrt(np.mean(rms))), x, spectrum / spectrum.sum()


def diagnostics(row, ref, spectrum, baseline):
    row.update(tv=float(np.abs(spectrum - baseline).sum() / 2),
               temperature_fraction=abs(row["temp"] / ref["temp"] - 1),
               rms_fraction=abs(row["rms"] / ref["rms"] - 1))
    limits = dict(excursion=.1, drift=.01, tv=.05, temperature_fraction=.02,
                  rms_fraction=.05, peak_displacement=1.)
    row["failed"] = [k for k, bound in limits.items() if not abs(row[k]) < bound]
    return not row["failed"]


def equilibrate(atoms, full, seed, temperature):
    x = atoms.positions.copy()
    mass = atoms.get_masses()[:, None]
    v = np.random.default_rng(seed).normal(size=x.shape)
    v -= v.mean(0)
    # Start at the unperturbed minimum with twice the target kinetic energy.
    v *= np.sqrt(2 * temperature * units.kB * 3 * (len(x) - 1) / np.sum(mass * v**2))
    f = full(x)["forces"]
    for _ in range(512):
        v += (units.fs / 2) * f / mass
        x += units.fs * v
        f = full(x)["forces"]
        v += (units.fs / 2) * f / mass
    return x, v


def check_fit(add, state, x):
    u = tensor(state[0] - x)
    direction = tensor(np.random.default_rng(71).normal(size=x.shape))
    direction /= direction.norm()
    eps = 1.e-5
    fd = (add(u + eps * direction, True)[1] - add(u - eps * direction, True)[1]) / (2 * eps)
    error = abs(float(fd + (add(u) * direction).sum()))
    if not error < 1.e-6:
        raise ValueError(f"failed directional force consistency check ({error})")
    return error


def perturbed_state(state):
    """Sensitivity control with the same centre of mass, velocities and total momentum."""
    x, v = state
    displaced = x.copy()
    displaced[0, 0] += 1.e-10
    displaced[1, 0] -= 1.e-10
    return displaced, v


def compare(model, args):
    unit = lattice(args)
    atoms = unit * args.repeat
    mass = atoms.get_masses()[:, None]
    x = atoms.positions.copy()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    full = force_evaluator(model, atoms)
    torch.cuda.synchronize()
    graph = perf_counter() - start
    state = equilibrate(atoms, full, args.seed, args.temperature)
    start = perf_counter()
    hp = harmonic(x, full, args.repeat)
    torch.cuda.synchronize()
    harmonic_s = perf_counter() - start
    start = perf_counter()
    params = fit_correction(model, unit)
    add = correction(Tetrahedra(model, atoms), Radial(model, atoms), params)
    torch.cuda.synchronize()
    fit_s = perf_counter() - start
    fd = check_fit(add, state, x)
    duration = args.ps * 1000
    rows, spectra = {}, {}
    names = ["reference", "verlet", "harmonic", "quartic"]
    intervals = dict(reference=.25 if args.fine else 1, verlet=.5 if args.fine else 2,
                     harmonic=4, quartic=args.outer_fs)
    harmonic_steps = {"harmonic": 1.}
    if args.controls:
        # Keep the original gates and reference. These extra arms measure
        # sampling sensitivity and whether the quartic fit earns its cost.
        names.extend(["harmonic_matched", "reference_perturbed"])
        intervals.update(harmonic_matched=args.outer_fs, reference_perturbed=intervals["reference"])
        harmonic_steps["harmonic_matched"] = args.inner_fs
        if args.inner_fs != intervals["reference"]:
            names.append("harmonic_fine")
            intervals["harmonic_fine"] = args.outer_fs
            harmonic_steps["harmonic_fine"] = intervals["reference"]
    for name in (names if args.seed % 2 else names[::-1]):
        m = intervals[name]
        setup = graph
        start = perf_counter()
        if name == "quartic":
            advance = capture_interval(lambda u: hp(u) + add(u), int(m / args.inner_fs),
                                       x, mass, args.inner_fs)
            setup += harmonic_s + fit_s
        elif name in harmonic_steps:
            stride = harmonic_steps[name]
            advance = compose(x, mass, hp.matrix, hp.zero, int(m / stride), args.repeat, stride)
            setup += harmonic_s
        else:
            def advance(q, v, dt=units.fs * m):
                return q + dt * v, v
        advance(*state)
        setup += perf_counter() - start
        try:
            initial = perturbed_state(state) if name == "reference_perturbed" else state
            row, _, spectra[name] = trial(initial, atoms, full, advance, m, duration, args.sample_fs)
        except ValueError as exc:
            raise ValueError(f"{name} trajectory failed ({exc})") from exc
        row.update(name=name, outer_fs=m, setup_s=setup, total_s=row["wall"] + setup,
                   atom_fs_per_s=duration * len(atoms) / (row["wall"] + setup))
        if name in harmonic_steps:
            row["inner_fs"] = harmonic_steps[name]
        rows[name] = row
    for name, row in rows.items():
        diagnostics(row, rows["reference"], spectra[name], spectra["reference"])
    return dict(results=rows, seed=args.seed, ps=args.ps, temperature=args.temperature, fit_s=fit_s,
                graph_s=graph, harmonic_s=harmonic_s, directional_error=fd, rss_bytes=_peak_rss_bytes(),
                peak_torch_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                torch_version=torch.__version__, job=os.getenv("SLURM_JOB_ID"),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())


def driver_control(model, args):
    """Time the standard driver on the same equilibrated state with its own list policy."""
    from turbomace.md import MD, NVE

    atoms = lattice(args) * args.repeat
    full = force_evaluator(model, atoms)
    x, v = equilibrate(atoms, full, args.seed, args.temperature)
    atoms.positions[:] = x
    atoms.set_velocities(v)
    del full
    torch.cuda.synchronize()
    start = perf_counter()
    dt = .5 if args.fine else 2.
    steps = int(args.ps * 1000 / dt)
    result = MD(model, ensemble=NVE(), timestep=dt, seed=args.seed).run(
        atoms, steps=steps, temperature=args.temperature)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if result.failed or result.steps != steps:
        raise ValueError("standard driver did not complete the full trajectory")
    log = result.log
    energies = log["conserved"] * 1000 / len(atoms)
    if not np.isfinite(energies).all():
        raise ValueError("non-finite energy in standard driver")
    return dict(**({"standard_2fs_s": elapsed} if not args.fine else {"standard_0p5fs_s": elapsed}),
                sampled_excursion=float(np.max(np.abs(energies - energies[0]))),
                sampled_drift=float(np.polyfit(log["step"] * (dt * .001), energies, 1)[0]),
                sampled_temperature=float(log["temperature"].mean()), ps=args.ps, seed=args.seed,
                temperature=args.temperature, job=os.getenv("SLURM_JOB_ID"),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())


def residual_screen(model, args):
    """Measure residuals on a held-out 1 fs reference segment before comparing integrators."""
    unit = lattice(args)
    atoms = unit * args.repeat
    full = force_evaluator(model, atoms)
    x, v = equilibrate(atoms, full, args.seed, args.temperature)
    mass = atoms.get_masses()[:, None]
    hp = harmonic(atoms.positions, full, args.repeat)
    params = fit_correction(model, unit)
    add = correction(Tetrahedra(model, atoms), Radial(model, atoms), params)
    f = full(x)["forces"]
    forces = {key: [] for key in ("full", "harmonic", "quartic")}
    for _ in range(1024):
        v += .5 * units.fs * f / mass
        x += units.fs * v
        f = full(x)["forces"]
        v += .5 * units.fs * f / mass
        u = tensor(x - atoms.positions)
        base = hp(u)
        forces["full"].append(f.copy())
        forces["harmonic"].append(f - base.cpu().numpy())
        forces["quartic"].append(f - (base + add(u)).cpu().numpy())
    high = np.fft.rfftfreq(1024, .001) >= 15.
    output = {}
    for key, values in forces.items():
        data = np.stack(values)
        spectrum = power(data)
        if key == "full":
            high_reference = spectrum[high].sum()
        residual = data - data.mean(axis=0)
        den = np.mean(residual**2)
        output[key] = dict(rms=float(np.sqrt(np.mean(data**2))),
                           p999=float(np.quantile(np.abs(data), .999)), peak=float(np.abs(data).max()),
                           high_ratio=float(spectrum[high].sum() / high_reference),
                           correlation={lag: float(np.mean(residual[:-lag] * residual[lag:]) / den)
                                        for lag in (1, 4, 8, 16, 32, 64)})
    return dict(residuals=output, seed=args.seed, temperature=args.temperature, job=os.getenv("SLURM_JOB_ID"),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())


def cost_screen(model, args):
    """Time inner forces and the host boundary separately from the long production runs."""
    unit = lattice(args)
    atoms = unit * args.repeat
    full = force_evaluator(model, atoms)
    x, v = equilibrate(atoms, full, args.seed, args.temperature)
    hp = harmonic(atoms.positions, full, args.repeat)
    params = fit_correction(model, unit)
    add = correction(Tetrahedra(model, atoms), Radial(model, atoms), params)
    mass = atoms.get_masses()[:, None]
    count = int(args.outer_fs / args.inner_fs)
    u = tensor(x - atoms.positions)
    stream = torch.cuda.Stream()

    def inner(d):
        return hp(d) + add(d)

    advance = capture_interval(inner, count, atoms.positions, mass, args.inner_fs)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            inner(u)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        force = inner(u)
    graph.replay()
    torch.testing.assert_close(force, inner(u), atol=1.e-10, rtol=1.e-10)

    calls = dict(outer=lambda: full(x), interval=lambda: advance(x, v), inner=graph.replay)
    samples = {name: [] for name in calls}
    for call in calls.values():
        for _ in range(8):
            call()
    for i in range(6):
        for name in (list(calls) if i % 2 else list(calls)[::-1]):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            begin.record()
            t0 = perf_counter()
            for _ in range(64):
                calls[name]()
            end.record()
            end.synchronize()
            elapsed = perf_counter() - t0
            samples[name].append(begin.elapsed_time(end) * 1000 / 64 if name == "inner"
                                 else elapsed * 1.e6 / 64)
    times = {name: float(np.median(values)) for name, values in samples.items()}
    return dict(seed=args.seed, temperature=args.temperature, inner_steps=count,
                median_us=times, blocks_us=samples, job=os.getenv("SLURM_JOB_ID"),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental", action="store_true", required=True,
                        help="acknowledge an approximate integrator restricted to diamond lattices")
    parser.add_argument("--element", choices=tuple(LATTICES), default="Si")
    parser.add_argument("--repeat", type=int, choices=(4, 8), default=8,
                        help="cubic conventional cells along each axis")
    parser.add_argument("--outer-fs", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--inner-fs", type=float, choices=(.25, .5, 1., 2.), default=2.)
    parser.add_argument("--controls", action="store_true",
                        help="in compare mode add harmonic controls at the same outer step and a perturbed reference")
    parser.add_argument("--fine", action="store_true",
                        help="use a 0.25 fs reference and 0.5 fs Verlet and standard MD controls")
    parser.add_argument("--sample-fs", type=int, choices=(8, 24), default=24,
                        help="common observation interval for spectral checks")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--temperature", type=int, choices=(300, 450, 600, 750, 900), default=600)
    parser.add_argument("--ps", type=int, default=24, help="production duration, a multiple of 3 ps")
    parser.add_argument("--mode", choices=("compare", "screen", "driver", "cost"), default="compare",
                        help="split NVE comparison, force screen, standard MD timing or inner cost screen")
    args = parser.parse_args(argv)
    if args.ps < 3 or args.ps % 3 or args.seed < 0:
        parser.error("choose a positive multiple of 3 ps and a non-negative seed")
    if args.outer_fs <= args.inner_fs:
        parser.error("choose an inner step shorter than the correction interval")
    if (args.outer_fs == 2 or args.inner_fs == .25) and not args.fine:
        parser.error("use --fine for 2 fs corrections or 0.25 fs inner steps")
    if args.element == "C" and args.sample_fs != 8:
        parser.error("carbon requires --sample-fs 8 to resolve high-frequency modes")
    return args


def main():
    args = parse_args()
    model = load(str(args.model), device="cuda", precision="fp64")
    if model.r_max != 6.:
        raise ValueError("this experiment requires a 6 Å potential")
    metadata = dict(element=args.element, lattice_A=LATTICES[args.element], atoms=8 * args.repeat ** 3,
                    sample_fs=args.sample_fs, outer_fs=args.outer_fs, inner_fs=args.inner_fs,
                    mode=args.mode, checkpoint=args.model.name, fine=args.fine)
    fn = dict(compare=compare, driver=driver_control, screen=residual_screen, cost=cost_screen)[args.mode]
    try:
        report = fn(model, args)
    except ValueError as exc:
        print(json.dumps(dict(metadata, error=str(exc), seed=args.seed, temperature=args.temperature,
                              ps=args.ps, job=os.getenv("SLURM_JOB_ID")), allow_nan=False))
        raise
    print(json.dumps(dict(metadata, **report), allow_nan=False))
    if args.mode != "compare":
        return
    if any(report["results"][arm]["failed"] for arm in ("reference", "quartic")):
        raise SystemExit("experimental trajectory or its full reference failed the NVE checks")


if __name__ == "__main__":
    main()
