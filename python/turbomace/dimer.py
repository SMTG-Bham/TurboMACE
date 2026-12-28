"""Matrix-free minimum-mode searches from one structure and a trial direction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixCartesian

from ._batching import _structure_list
from ._validation import count, number
from .model import TurboMACE, resolve_potential
from .neb import _batch_size, _copy_image, _Images, _mix


@dataclass
class SaddleResult:
    """One saddle search with a fresh two-sided curvature measurement.

    The single-point calculator on ``atoms`` stores physical energy (eV) and
    raw forces (eV/Angstrom). ``mode`` is a unit Cartesian vector of shape
    (atoms, 3). ``curvature`` and ``mode_residual`` are in eV/Angstrom².
    ``fmax`` is the maximum free-atom force norm in eV/Angstrom. ``steps``
    counts search iterations including any final orientation refinement.
    ``evaluations`` includes displaced probes.
    """

    atoms: Atoms
    energy: float
    mode: np.ndarray
    curvature: float
    mode_residual: float
    fmax: float
    converged: bool
    steps: int
    evaluations: int

    def sides(self, displacement=0.15):
        """Return two independent structures displaced along the measured mode.

        Parameters
        ----------
        displacement : float
            Positive length in Angstrom on each side of the saddle.

        Returns
        -------
        tuple of ase.Atoms
            Minus and plus displacements, ready for a batched fixed-cell relaxation.
        """
        step = number("displacement", displacement) * self.mode
        sides = (_copy_image(self.atoms), _copy_image(self.atoms))
        for a, sign in zip(sides, (-1, 1)):
            a.set_positions(a.positions + sign * step)
        return sides


@dataclass(frozen=True)
class SearchStats:
    """Numbers of structures evaluated and native batch submissions across all searches."""

    evaluations: int
    calls: int


def _dispatch(jobs, engine):
    """Advance each independent search to its next force request. No worker threads."""
    active = [(i, job, next(job)) for i, job in enumerate(jobs)]
    results = [None] * len(active)
    while active:
        frames = [a for _, _, group in active for a in group]
        answers = list(engine.compute(frames))
        if len(answers) != len(frames) or any(not np.isfinite(e) or not np.isfinite(f).all()
                                              or f.shape != a.positions.shape
                                              for (e, f), a in zip(answers, frames)):
            raise FloatingPointError("invalid saddle energy or force")
        next_active = []
        i = 0
        for index, job, group in active:
            try:
                more = job.send(answers[i:i + len(group)])
            except StopIteration as done:
                results[index] = done.value
            else:
                next_active.append((index, job, more))
            i += len(group)
        active = next_active
    return results


class _Space:
    """Orthogonal Cartesian projector shared by displacements, forces and mode products."""

    def __init__(self, atoms, remove_translation):
        self.free = np.ones_like(atoms.positions)
        for c in atoms.constraints:
            if type(c) not in (FixAtoms, FixCartesian):
                raise ValueError("saddle searches support only FixAtoms and FixCartesian constraints")
            c.adjust_forces(atoms, self.free)
        self.translation = remove_translation and len(atoms) > 1 and self.free.all()

    def project(self, x):
        y = self.free * x
        if self.translation:
            y -= y.mean(axis=0)
        return y.ravel()

    def unit(self, direction):
        d = np.asarray(direction, dtype=float)
        if d.shape != self.free.shape or not np.isfinite(d).all():
            raise ValueError("direction must be a finite (atoms, 3) array")
        y = self.project(d)
        length = np.linalg.norm(y)
        if not np.isfinite(length) or length <= 1.e-14:
            raise ValueError("direction must have a nonzero component in the free subspace")
        return y / length


def _shift(atoms, d):
    a = atoms.copy()
    a.positions[:] += d.reshape(-1, 3)
    return a


def _rayleigh(axis, product):
    curvature = float(axis @ product)
    residual = product - curvature * axis
    return curvature, residual, float(np.linalg.norm(residual))


def _descent(history, x, f, last, scale):
    """Safeguarded Anderson step in the field with the uphill mode reversed."""
    if last is not None:
        s, y = x - last[0], f - last[1]
        yy, sy = y @ y, s @ y
        if yy > 0 and sy < 0:
            scale = np.clip(-sy / yy, .01 * scale, 2.5 * scale)
        if yy <= 1.e-26 or s @ s <= 1.e-26 or f @ f > 4 * (last[1] @ last[1]):
            history.clear()
        else:
            history.append((s, y))
    if history:
        try:
            step = _mix(history, f, scale)
        except np.linalg.LinAlgError:
            pass
        else:
            if np.isfinite(step).all() and step @ f > 0:
                return step
        history.clear()
    return scale * f


class Dimer:
    """Search for a saddle by rotating a dimer and climbing along its axis.

    Uses the dimer method of Henkelman and Jónsson (JCP 111, 7010, 1999).
    Each rotation solves the two-dimensional Rayleigh problem in the plane
    of the current direction and its residual. The force along a negative
    mode is reversed for translation. In a convex well the lowest mode
    can point along a soft spectator motion. The default follows the
    supplied direction there until a negative mode is found.

    Parameters
    ----------
    model : TurboMACE, program, path-like or potential
        Model or a potential with batched ``compute`` returning energies
        and concatenated forces. No product structure is needed.
    separation : float
        Distance from the centre to each displaced probe in Angstrom.
    rotation_tol : float
        Target norm of the mode residual in eV/Angstrom².
    max_rotations : int
        Maximum number of two-dimensional minimisations per translation.
    rotation_interval : int
        Maximum steps between rotations of a resolved negative mode. One
        refreshes every step. Convergence always requires a fresh measurement.
    two_sided : bool
        Use both ends at every iteration. By default the centre and plus end
        suffice during search. The final measurement always uses both ends.
    escape : {"direction", "mode"}
        Follow the initial direction in positive curvature (default), or
        climb the instantaneous lowest mode. The choice affects the path.
    maxstep : float
        Limit on the displacement of any atom per step in Angstrom.
    scale : float
        Initial displacement per unit force in Angstrom²/eV.
    memory : int
        Maximum number of secant pairs for translation. Zero disables mixing.
    remove_translation : bool
        Remove uniform translations in unconstrained multi-atom systems.
        Disable this for potentials with a preferred origin.
    batch_size : int or None
        Limit structures per inference call across searches and probes.
        The default packs up to 64. A single CPU thread uses one at a
        time if any starting structure has at least 24 atoms.
    skin : float
        Optional CPU neighbour-list skin in Angstrom. Default zero.
    **load_options
        Options for a model loaded from a file.

    Notes
    -----
    A negative Rayleigh quotient and a small residual do not establish
    that the Hessian has just one negative eigenvalue. Check the spectrum
    and both downhill paths before assigning a reaction.
    """

    def __init__(self, model, *, separation=1.e-3, rotation_tol=0.02, max_rotations=2, rotation_interval=1,
                 two_sided=False, escape="direction",
                 maxstep=0.15, scale=0.05, memory=8, remove_translation=True, batch_size=None, skin=0.,
                 **load_options):
        self.separation = number("separation", separation)
        self.rotation_tol = number("rotation_tol", rotation_tol)
        self.max_rotations = count("max_rotations", max_rotations)
        self.rotation_interval = count("rotation_interval", rotation_interval)
        self.maxstep = number("maxstep", maxstep)
        self.scale = number("scale", scale)
        self.memory = number("memory", memory, integer=True, positive=False, minimum=0)
        self.skin = number("skin", skin, positive=False, minimum=0)
        if not all(isinstance(v, (bool, np.bool_)) for v in (two_sided, remove_translation)):
            raise TypeError("two_sided and remove_translation must be booleans")
        self.two_sided = two_sided
        if escape not in ("direction", "mode"):
            raise ValueError("escape must be 'direction' or 'mode'")
        self.escape = escape
        self.remove_translation = remove_translation
        self.batch_size = None if batch_size is None else count("batch_size", batch_size)
        self.model = resolve_potential(model, "Dimer", needs=("compute",), **load_options)
        if self.skin and (not isinstance(self.model, TurboMACE) or self.model.device != "cpu"):
            raise ValueError("a positive dimer skin requires a CPU TurboMACE model")

    def _probes(self, atoms, axis, both):
        step = self.separation * axis
        out = [_shift(atoms, step)]
        if both:
            out.append(_shift(atoms, -step))
        return out

    def _product(self, space, centre, probes):
        # H u is minus the directional derivative of the physical force.
        minus = probes[1][1] if len(probes) == 2 else centre
        return space.project(minus - probes[0][1]) / (len(probes) * self.separation)

    def _orient(self, axis, product, apply, space):
        for _ in range(self.max_rotations):
            a, r, norm = _rayleigh(axis, product)
            if norm <= self.rotation_tol:
                break
            v = r / norm
            hv = yield from apply(v)
            b, c = (norm + axis @ hv) * .5, v @ hv
            angle = .5 * np.arctan2(-2 * b, c - a)
            co, si = np.cos(angle), np.sin(angle)
            axis = co * axis + si * v
            product = co * product + si * hv
        return axis / np.linalg.norm(axis), product

    def _search(self, atoms, axis, space, target, steps):
        history, last = deque(maxlen=self.memory), None
        evaluations = hold = 0
        seed = axis
        refine = False
        curvature = residual = 0.
        for iteration in range(steps + 1):
            both = self.two_sided or refine or iteration == steps
            if not refine:
                probes = [] if hold and iteration < steps else self._probes(atoms, axis, both)
                predictions = yield [atoms, *probes]
                evaluations += len(predictions)
                energy, raw = predictions[0]
                f = space.project(raw)
                force_norm = float(np.linalg.norm(space.free * raw, axis=1).max())
                product = self._product(space, raw, predictions[1:]) if probes else None

            def apply(direction, centre=raw, symmetric=both):
                nonlocal evaluations
                displaced = self._probes(atoms, direction, symmetric)
                values = yield displaced
                evaluations += len(values)
                return self._product(space, centre, values)

            refine = False
            before = axis
            if product is None and force_norm < target:
                both = True
                product = yield from apply(axis, symmetric=True)
            if product is None:
                hold -= 1
            else:
                axis, product = yield from self._orient(axis, product, apply, space)
                curvature, _, residual = _rayleigh(axis, product)
                if axis @ before < 0:
                    axis = -axis
                hold = self.rotation_interval - 1 if curvature < -4 * residual else 0
            if force_norm < target or iteration == steps:
                # Finite differences are not linear on a general potential.
                # Re-measure at the actual final axis instead of trusting a
                # linear combination from the rotation plane.
                if not both or not np.array_equal(axis, before):
                    product = yield from apply(axis, symmetric=True)
                    curvature, _, residual = _rayleigh(axis, product)
                ok = force_norm < target and curvature < 0 and residual <= self.rotation_tol
                if ok or iteration == steps:
                    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=raw)
                    return SaddleResult(atoms, energy, axis.reshape(-1, 3), curvature, residual,
                                        force_norm, ok, iteration, evaluations)
                if residual > self.rotation_tol:
                    # Refine the orientation without leaving a stationary point.
                    history.clear()
                    last = None
                    refine = True
                    hold = 0
                    continue
            parallel = f @ axis
            if curvature >= 0:
                history.clear()
                last = None
                hold = 0
                # A soft spectator can remain the lowest eigenvector for
                # arbitrarily large displacements without leading to a saddle.
                if self.escape == "direction":
                    axis, parallel = seed, f @ seed
                sign = -1 if self.escape == "mode" and parallel > target else 1
                step = sign * max(self.scale * abs(parallel), .5 * self.maxstep) * axis
            else:
                if abs(axis @ before) < .7:
                    history.clear()
                    last = None
                effective = f - 2 * parallel * axis
                x = atoms.positions.flatten()
                step = _descent(history, x, effective, last, self.scale)
                last = x, effective
            step = step.reshape(-1, 3)
            longest = np.linalg.norm(step, axis=1).max()
            if not np.isfinite(longest):
                raise FloatingPointError("non-finite saddle displacement")
            if longest > self.maxstep:
                step *= self.maxstep / longest
            atoms.positions[:] += step

    def run(self, structures, directions, *, displacement=0., fmax=0.01, steps=150, return_stats=False):
        """Follow a trial mode from each starting point, in input order.

        Parameters
        ----------
        structures : ase.Atoms or iterable of ase.Atoms
            Initial geometries. FixAtoms and FixCartesian are supported.
        directions : array-like or sequence of arrays
            One Cartesian (atoms, 3) trial direction per structure. The free
            component is normalised after removing fixed degrees of freedom.
        displacement : float
            Optional initial shift in Angstrom along each unit direction.
        fmax : float
            Maximum allowed physical force per free atom in eV/Angstrom.
        steps : int
            Translation iteration limit. Zero measures the starting geometry.
        return_stats : bool
            Return the result and a :class:`SearchStats` instance together.

        Returns
        -------
        SaddleResult or list of SaddleResult
            One result per start, or a pair with statistics if requested.
            The input atoms and their calculators remain unchanged.
        """
        starts, single = _structure_list(structures)
        modes = [directions] if single else list(directions)
        if len(modes) != len(starts) or not starts:
            raise ValueError("provide one direction per structure and at least one structure")
        shift = number("displacement", displacement, positive=False)
        target = number("fmax", fmax)
        steps = number("steps", steps, integer=True, positive=False, minimum=0)
        jobs = []
        for start, direction in zip(starts, modes):
            if not isinstance(start, Atoms) or not len(start) or not np.isfinite(start.positions).all():
                raise ValueError("a search needs a nonempty structure with finite positions")
            a = _copy_image(start)
            space = _Space(a, self.remove_translation)
            axis = space.unit(direction)
            a.positions[:] += shift * axis.reshape(-1, 3)
            jobs.append(self._search(a, axis, space, target, steps))
        size = self.batch_size
        if size is None:
            size = _batch_size(starts, self.model, samples=3) if isinstance(
                self.model, TurboMACE) else 3 * len(jobs)
            size = min(size, 64)
        engine = _Images([], self.model, size, self.skin)
        results = _dispatch(jobs, engine)
        answer = results[0] if single else results
        if return_stats:
            return answer, SearchStats(engine.evaluations, engine.calls)
        return answer


class MinimumModeFollowing(Dimer):
    """Follow a low Hessian mode using a short, fully reorthogonalised Krylov basis.

    The basis starts from the previous direction. Project the Hessian onto
    this space, choose the lowest Ritz pair and expand along its residual.
    Only directional force differences and a small symmetric eigensolve
    are needed. The final measurement is independent of the projected fit.

    Parameters
    ----------
    model : TurboMACE, program, path-like or potential
        As in :class:`Dimer`.
    subspace : int
        Maximum number of vectors per update, at least two. Memory is
        linear in system size for a fixed subspace.
    seed : int or None
        If the starting subspace is stable and the residual has already
        vanished, try one independent free direction. This allows escape
        from a positive mode orthogonal to an instability. None disables
        the extra direction. The default seed is zero, local to each solve.
    two_sided : bool
        Use both ends when building each product (default true). False
        uses a cheaper one-sided difference during search.
    **options
        Translation, convergence and inference settings of :class:`Dimer`.
        Use ``subspace`` in place of ``max_rotations``.

    Notes
    -----
    The method follows the minimum mode in the explored subspace. Convergence
    does not certify a global minimum eigenvalue or an index-one saddle.
    """

    def __init__(self, model, *, subspace=5, seed=0, two_sided=True, **options):
        self.subspace = count("subspace", subspace)
        if self.subspace < 2 or "max_rotations" in options:
            raise ValueError("choose subspace >= 2 instead of max_rotations")
        self.seed = None if seed is None else number("seed", seed, positive=False, integer=True, minimum=0)
        super().__init__(model, max_rotations=subspace - 1, two_sided=two_sided, **options)

    def _orient(self, axis, product, apply, space):
        size = min(self.subspace, axis.size)
        vectors = np.empty((size, axis.size))
        products = np.empty_like(vectors)
        vectors[0], products[0] = axis, product
        explored = False
        for i in range(1, size):
            value, residual, norm = _rayleigh(axis, product)
            if norm <= self.rotation_tol:
                if value < 0 or self.seed is None:
                    break
                if explored:
                    # The locked eigenpair can remain the lowest Ritz
                    # pair after the new direction. Continue the second
                    # Krylov chain until it improves the fit or closes.
                    residual = products[i - 1].copy()
                else:
                    rng = np.random.default_rng(self.seed)
                    residual = space.project(rng.standard_normal(space.free.shape))
                    explored = True
            # Reorthogonalise, including against all earlier trial vectors.
            # The previous residual may be in the span for a noisy finite difference.
            basis = vectors[:i]
            for _ in range(2):
                residual -= (basis @ residual) @ basis
            length = np.linalg.norm(residual)
            if length <= 1.e-12:
                break
            vectors[i] = residual / length
            products[i] = yield from apply(vectors[i])
            basis = vectors[:i + 1]
            hv = products[:i + 1]
            small = basis @ hv.T
            _, rotation = np.linalg.eigh(.5 * (small + small.T))
            axis = rotation[:, 0] @ basis
            product = rotation[:, 0] @ hv
        return axis, product
