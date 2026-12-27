"""Conservative inner energy and captured symmetric split for diamond NVE."""

import itertools

import numpy as np
import torch
from ase import units

from ..neighbors import build_graph


STEP = .04
RADIAL = .12
DEGREES = 5
AXES = (0, 1, 2)

# Fixed test geometries in Angstrom. Each lattice is fitted independently.
LATTICES = {"Si": 5.43, "Ge": 5.658, "C": 3.567}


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

    def full(y, *, virial=False):
        full.peak = max(full.peak, check_positions(y, reference))
        graph.positions = y
        return model.compute_graph(graph, forces=True, virial=virial)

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


def harmonic(x, full, repeat, *, on_host=False):
    # The validation benchmark can check the same FFT construction before allocating a GPU.
    convert = torch.from_numpy if on_host else tensor
    shape = (repeat,) * 3 + (24,)
    f0 = convert(full(x)["forces"].copy())
    columns = []
    for i in range(24):
        d = np.zeros_like(x)
        d.flat[i] = 1.e-4
        plus = full(x + d)["forces"].copy()
        minus = full(x - d)["forces"]
        columns.append((plus - minus) / 2.e-4)
    matrix = convert(np.stack(columns, -1)).view(*shape, 24)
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
