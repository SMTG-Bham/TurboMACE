"""Grand canonical sampling of a rigid molecular gas in a fixed periodic host (#1102)."""

import math
import operator
import time
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from .._validation import count, number
from ..units import GPa, kB
from ._adsorption_pairs import AdsorptionPairFit, _fit_pairs, _Pairs


@dataclass
class GrandCanonicalResult:
    """One column per pressure, even for one pressure.

    ``counts`` and ``energies`` are the number of guest molecules and total model
    energy (eV) after each block, including rejections. ``structures`` contains
    each final host with the guests appended in molecular order. ``proposed``
    counts changed endpoints and ``accepted`` counts those kept, by pressure.
    ``model_calls`` counts batches submitted to the model, including the initial
    host and isolated guest reference if evaluated. ``evaluations`` counts
    individual structures in those batches. ``exchange_attempts`` and
    ``exchange_accepted`` count exchanges between adjacent columns. Counts
    and energies are recorded after exchanges. ``seconds`` includes setup.
    """

    pressures: np.ndarray
    counts: np.ndarray
    energies: np.ndarray
    structures: list
    proposed: np.ndarray
    accepted: np.ndarray
    exchange_attempts: np.ndarray
    exchange_accepted: np.ndarray
    model_calls: int
    evaluations: int
    gas_energy: float
    seconds: float


def _rotation(rng):
    # A uniform quaternion gives Haar measure on SO(3), independent of the old orientation.
    q = rng.standard_normal(4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def _accept(log_ratio, rng):
    if math.isnan(log_ratio):
        raise ValueError("invalid grand canonical acceptance ratio")
    return log_ratio >= 0 or rng.random() < math.exp(log_ratio)


def _cheap(surrogate, xyz):
    view = xyz.view()
    view.flags.writeable = False
    return number("surrogate energy", surrogate(view), positive=False)


class _Box:
    def __init__(self, host, guest):
        if not isinstance(host, Atoms) or not host.pbc.all():
            raise ValueError("host must be a fully periodic ase.Atoms")
        if not np.isfinite(host.positions).all() or not np.isfinite(host.cell).all():
            raise ValueError("host positions and cell must be finite")
        self.cell = np.asarray(host.cell).copy()
        self.volume = abs(np.linalg.det(self.cell))
        if not 0 < self.volume < math.inf:
            raise ValueError("host needs a cell of nonzero volume")
        self.inverse = np.linalg.inv(self.cell)
        self.host = host.copy()
        self.guest = guest
        self.template = guest.positions - guest.positions.mean(axis=0)
        self.empty = np.empty((0, len(guest), 3))

    def structure(self, xyz):
        atoms = self.host.copy()
        if len(xyz):
            atoms.extend(Atoms(numbers=np.tile(self.guest.numbers, len(xyz)), positions=xyz.reshape(-1, 3)))
        return atoms

    def insert(self, xyz, rng):
        mol = self.template @ _rotation(rng) if len(self.template) > 1 else self.template
        mol = mol + rng.random(3) @ self.cell
        # Randomise the slot as well as the pose, so removing any labelled
        # molecule has a reverse proposal in the ordered array.
        i = rng.integers(len(xyz) + 1)
        return np.concatenate((xyz[:i], mol[None], xyz[i:]))

    def trial(self, xyz, log_activity, shift, rng):
        """Return an endpoint and its log ideal-gas weight and proposal ratio."""
        move = rng.integers(4)
        n = len(xyz)
        if move == 0:
            return self.insert(xyz, rng), log_activity - math.log(n + 1)
        # Keep all four probabilities fixed, including null moves at N = 0.
        if n == 0:
            return xyz, 0.
        i = rng.integers(n)
        if move == 1:
            return np.concatenate((xyz[:i], xyz[i+1:])), math.log(n) - log_activity
        if move == 3 and len(self.template) == 1:
            return xyz, 0.
        y = xyz.copy()
        centre = xyz[i].mean(axis=0)
        if move == 2:
            shifted = centre + rng.uniform(-shift, shift, 3)
            # Wrap molecular centres only. A bond can straddle a periodic face.
            y[i] += (shifted @ self.inverse % 1.) @ self.cell - centre
        else:
            y[i] = self.template @ _rotation(rng) + centre
        return y, 0.


@dataclass
class _State:
    xyz: np.ndarray
    energy: float
    cheap: float


def _propose(box, state, steps, log_activity, shift, beta, surrogate, rng):
    if surrogate is None:
        xyz, log_ratio = box.trial(state.xyz, log_activity, shift, rng)
        return xyz, 0., log_ratio
    xyz, h = state.xyz, state.cheap
    for _ in range(steps):
        trial, log_ratio = box.trial(xyz, log_activity, shift, rng)
        if trial is xyz:
            continue
        new = _cheap(surrogate, trial)
        if _accept(log_ratio - beta * (new - h), rng):
            xyz, h = trial, new
    # Reversibility of the fixed power of the cheap kernel cancels the activity
    # and factorials in the endpoint correction, leaving only the change of H.
    return xyz, h, beta * (h - state.cheap)


class _Energies:
    def __init__(self, model, max_atoms):
        self.model, self.max_atoms = model, max_atoms
        self.calls = self.evaluations = 0

    def __call__(self, structures):
        # An empty periodic box has zero energy and needs no neighbour graph.
        keep = [i for i, s in enumerate(structures) if len(s)]
        energies = np.zeros(len(structures))
        if keep:
            out = self.model.compute([structures[i] for i in keep], forces=False, stress=False, max_atoms=self.max_atoms)
            self.calls += 1
            self.evaluations += len(keep)
            values = np.asarray(out["energy"], dtype=float).reshape(-1)
            if len(values) != len(keep) or not np.isfinite(values).all():
                raise ValueError("grand canonical MC needs one finite model energy per structure")
            energies[keep] = values
        return energies


class GrandCanonicalMonteCarlo:
    """Sample rigid guests in a fixed host at an imposed ideal-gas fugacity.

    Parameters
    ----------
    model : object or str
        Model with a batched ``compute`` method or a file name. Use the same energy terms in the
        periodic system and the gas, including any dispersion correction.
    guest : ase.Atoms
        One isolated molecule in Å, with intact bonds across its coordinates.
        Only elements and positions are used.
    gas_energy : float, optional
        Model energy of one isolated rigid molecule in eV. If omitted, the
        driver evaluates the guest without periodic images.
    seed : int, optional
        Nonnegative random seed.
    max_atoms : int, optional
        Limit on the number of atoms in a model batch.
    device, precision : str, optional
        Passed to the model loader for a path.
    """

    def __init__(self, model, guest, *, gas_energy=None, seed=0, max_atoms=None, device=None, precision=None):
        from ..model import resolve_potential

        if not isinstance(guest, Atoms) or not len(guest) or not np.isfinite(guest.positions).all():
            raise ValueError("guest must be a nonempty ase.Atoms with finite positions")
        self.guest = Atoms(numbers=guest.numbers, positions=guest.positions)
        self.model = resolve_potential(model, "GrandCanonicalMonteCarlo", needs=("compute",), device=device,
                                       precision=precision)
        self.gas_energy = None if gas_energy is None else number("gas_energy", gas_energy, positive=False)
        self.seed = operator.index(seed)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        self.max_atoms = max_atoms

    def _references(self, box, evaluate):
        if self.gas_energy is None:
            return evaluate([box.host, self.guest])
        return evaluate([box.host])[0], self.gas_energy

    def fit(self, host, *, samples=128, max_guests=2, cutoff=5., knots=16, scale=.2, ridge=1.e-6, batch=8):
        """Fit a frozen pair energy from random insertions before sampling.

        Parameters
        ----------
        host : ase.Atoms
            The same fixed, periodic host used for sampling.
        samples : int, optional
            Number of independently drawn configurations.
        max_guests : int, optional
            Pilot counts cycle from one up to this many molecules.
        cutoff : float, optional
            Pair distance in Å at which the fitted energy vanishes.
        knots : int, optional
            Number of free values per element pair, uniformly spaced from
            zero to just below the cutoff, with linear interpolation.
        scale : float, optional
            Energy scale in eV. Divide residuals by
            ``sqrt(1 + (interaction_energy / scale)**2)`` to limit the effect of overlaps.
        ridge : float, optional
            Positive penalty on the sum of squared coefficients.
        batch : int, optional
            Pilot structures per batched model call.

        Returns
        -------
        AdsorptionPairFit
            Callable energy with separate pair functions for host contacts
            and between different guest molecules, including periodic images.
        """
        start = time.perf_counter()
        box = _Box(host, self.guest)
        pairs = _Pairs(box, cutoff, knots)
        samples, batch = count("samples", samples), count("batch", batch)
        max_guests = count("max_guests", max_guests)
        ridge, scale = number("ridge", ridge), number("scale", scale)
        rng = np.random.default_rng([self.seed, 1])
        evaluate = _Energies(self.model, self.max_atoms)
        host_energy, gas = self._references(box, evaluate)
        pilot = []
        for i in range(samples):
            xyz = box.empty
            for _ in range(1 + i % max_guests):
                xyz = box.insert(xyz, rng)
            pilot.append(xyz)
        interaction = np.empty(samples)
        for i in range(0, samples, batch):
            chunk = pilot[i:i + batch]
            values = evaluate([box.structure(xyz) for xyz in chunk])
            interaction[i:i + batch] = values - host_energy - gas * np.array([len(xyz) for xyz in chunk])
        weights, rmse = _fit_pairs(pairs, pilot, interaction, ridge, scale)
        return AdsorptionPairFit(samples, rmse, time.perf_counter() - start, pairs, weights)

    def run(self, host, *, temperature, pressure, blocks, steps=1, surrogate=None, shift=1.,
            exchange_interval=None):
        """Start with an empty host and sample one state per block.

        Parameters
        ----------
        host : ase.Atoms
            Fixed, fully periodic host. The cell can be empty.
        temperature : float
            Temperature in K.
        pressure : float or sequence of float
            Positive ideal-gas pressures or fugacities in bar. All changed
            endpoints in a block share a batched model call.
        blocks : int
            Number of observations, including rejections.
        steps : int, optional
            Fixed number of cheap trials in each block. Rejections and null
            moves count. Without a surrogate only one trial is allowed.
        surrogate : callable, optional
            Frozen function of guest coordinates in Å, shape (molecules, atoms
            per guest, 3), including zero molecules. Return a finite interaction
            energy in eV relative to the host and isolated molecules. Omitting
            this argument gives direct Metropolis sampling.
        shift : float, optional
            Maximum translation per Cartesian component in Å.
        exchange_interval : int, optional
            Number of blocks between neighbour exchange attempts, alternating
            disjoint pairs in input order. By default chains are independent.

        Returns
        -------
        GrandCanonicalResult
            Counts, total energies and final structures in pressure order.
        """
        start = time.perf_counter()
        box = _Box(host, self.guest)
        temperature = number("temperature", temperature)
        pressures = np.atleast_1d(np.asarray(pressure, dtype=object))
        if pressures.ndim != 1 or not len(pressures):
            raise ValueError("pressure must be a scalar or a nonempty vector")
        pressures = np.array([number("pressure", p) for p in pressures])
        if exchange_interval is not None:
            exchange_interval = count("exchange_interval", exchange_interval)
            if len(pressures) < 2:
                raise ValueError("exchange_interval requires at least two pressures")
        steps, blocks = count("steps", steps), count("blocks", blocks)
        shift = number("shift", shift)
        if surrogate is None and steps != 1:
            raise ValueError("steps must be 1 without a surrogate")
        if surrogate is not None and not callable(surrogate):
            raise TypeError("surrogate must be callable")
        if isinstance(surrogate, AdsorptionPairFit):
            surrogate._check(box)
        beta = 1 / (kB * temperature)
        log_activity = np.log(pressures) + math.log(1.e-4 * GPa * box.volume * beta)
        rng = np.random.default_rng([self.seed, 0])
        evaluate = _Energies(self.model, self.max_atoms)
        host_energy, gas = self._references(box, evaluate)
        h0 = 0. if surrogate is None else _cheap(surrogate, box.empty)
        states = [_State(box.empty, host_energy, h0) for _ in pressures]
        proposed = np.zeros(len(states), dtype=np.int64)
        accepted = np.zeros_like(proposed)
        exchange_attempts = np.zeros(len(states) - 1, dtype=np.int64)
        exchange_accepted = np.zeros_like(exchange_attempts)
        parity = 0
        counts = np.empty((blocks, len(states)), dtype=np.int64)
        energies = np.empty_like(counts, dtype=float)
        for b in range(blocks):
            pending = []
            for i, state in enumerate(states):
                xyz, h, log_ratio = _propose(box, state, steps, log_activity[i], shift, beta, surrogate, rng)
                if not np.array_equal(xyz, state.xyz):
                    proposed[i] += 1
                    pending.append((i, xyz, h, log_ratio))
            values = evaluate([box.structure(xyz) for _, xyz, _, _ in pending])
            for (i, xyz, h, log_ratio), energy in zip(pending, values):
                old = states[i]
                delta = (energy - old.energy) - (len(xyz) - len(old.xyz)) * gas
                if _accept(log_ratio - beta * delta, rng):
                    states[i] = _State(xyz, energy, h)
                    accepted[i] += 1
            if exchange_interval is not None and (b + 1) % exchange_interval == 0:
                # At fixed T, all energies and factorials cancel in a pair exchange.
                for i in range(parity, len(states) - 1, 2):
                    exchange_attempts[i] += 1
                    dn = len(states[i].xyz) - len(states[i + 1].xyz)
                    if _accept(dn * (log_activity[i + 1] - log_activity[i]), rng):
                        states[i], states[i + 1] = states[i + 1], states[i]
                        exchange_accepted[i] += 1
                if len(states) > 2:
                    parity ^= 1
            for i, state in enumerate(states):
                counts[b, i], energies[b, i] = len(state.xyz), state.energy
        structures = []
        for state in states:
            atoms = box.structure(state.xyz)
            atoms.calc = SinglePointCalculator(atoms, energy=state.energy)
            structures.append(atoms)
        return GrandCanonicalResult(
            pressures, counts, energies, structures, proposed, accepted, exchange_attempts,
            exchange_accepted, evaluate.calls, evaluate.evaluations, float(gas), time.perf_counter() - start,
        )
