"""Simultaneous finite differences on verified local force fields.

The supported energy programs have two message-passing steps. Density
normalisation and the optional pair repulsion only read edges at their
own sites. Thus two coordinates in one site energy are at most four
undirected hops apart. Disjoint four-hop balls can be displaced together.

Balls of two or three hops give more sites per group and approximate forces:
the rows beyond them are taken from equilibrium, and the rows inside also
respond, weakly, to the other sites of the group.
"""

from dataclasses import dataclass
import hashlib

import numpy as np

from ._displacement_evaluation import DisplacementJob
from ._displacement_store import geometry_key
from ._displacement_symmetry import displacement_name
from .neighbors import _single_nl

# OFF23 small has a non-residual first interaction. Moving the site-local
# element map and omitting the first skip leave the same two neighbour reads.
_OFF_SMALL = "embed radial linear conv linear elem_linear symcon linear elem_linear " \
             "linear conv linear symcon linear add linear linear act linear energy"


def _radius(model):
    """Fail closed for custom compute methods, extra inputs and nonlocal terms."""
    from .model import TurboMACE

    if (type(model) is not TurboMACE or "compute" in vars(model) or model.precision != "fp64"
            or model.is_hip or model.is_metal or model.dispersion is not None
            or model.takes_system_inputs or model._hx_id is not None or model._head_id is not None
            or getattr(model.engine, "alchemical", False)
            or (model.is_cuda and not getattr(model.engine, "_repeated_allowed", False))):
        return None
    from ._crystal import _MP, _MPA

    ops = " ".join(op.op for op in model.program.ops)
    if model.r_max == 6. and ops in (_MP, _MPA):
        return 4
    if not model.is_cuda and (model.r_max, ops) in ((5., _MPA), (4.5, _OFF_SMALL)):
        return 4
    return None


def _supports(atoms, cutoff, delta, radius):
    # Each endpoint can move by delta. Include every periodic image before
    # collapsing edges onto the corresponding simulation-cell coordinates.
    left, right, _ = _single_nl(atoms, cutoff + 2 * delta + 1e-8, images=True)
    if len(left) > 1 << 20:  # bound the Python adjacency before expanding integer arrays
        return None
    neighbors = [{i} for i in range(len(atoms))]
    for i, j in zip(left.tolist(), right.tolist()):
        neighbors[i].add(j)
        neighbors[j].add(i)
    masks = [1 << i for i in range(len(atoms))]
    for _ in range(radius):
        prev, masks = masks, []
        for row in neighbors:
            mask = 0
            for site in row:
                mask |= prev[site]
            masks.append(mask)
    return masks


def _colors(masks, sites):
    """Greedy packing without constructing a dense intersection graph."""
    sites = list(sites)
    groups = _first_fit(masks, sorted(sites, key=lambda i: -masks[i].bit_count()))
    # Refilling them from the last group backwards never needs more groups, and often a few less.
    best = _first_fit(masks, [site for group in reversed(groups) for site in group])
    if len(best) < 2:
        return best
    # Along a repeated cell the first fit can leave a short tail that cannot
    # pair across the periodic boundary. Interleave equally spaced sections of
    # the input order. Even the smallest mask takes up this many rows, so at
    # most 'width' sites can fit. A second try pairs opposite halves when
    # irregular supports leave more than half the sites in separate groups.
    n = len(sites)
    width = len(masks) // min(masks[i].bit_count() for i in sites)
    if width < 2:
        return best
    for count in dict.fromkeys((min(width, n), 2)):
        stride = (n + count - 1) // count
        if stride >= len(best):
            continue
        order = (sites[j] for i in range(stride) for j in range(i, n, stride))
        trial = _first_fit(masks, order)
        if len(trial) < len(best):
            best = trial
    return best


def _first_fit(masks, sites):
    taken, groups = [], []
    for site in sites:
        mask = masks[site]
        for idx, used in enumerate(taken):
            if not mask & used:
                groups[idx].append(site)
                taken[idx] |= mask
                break
        else:
            groups.append([site])
            taken.append(mask)
    return groups


def plan(model, atoms, selected, delta, hops=None):
    """Return compact row masks and site groups, or keep ordinary batching. ``hops`` replaces the exact support."""
    # Bound the two generations of bit masks. Avoid planning tiny systems,
    # extreme coordinate scales or a displacement outside the screened range.
    if (atoms.constraints or len(selected) < 32 or len(atoms) > 8192 or delta > 0.1
            or np.max(np.abs(atoms.positions)) > 1e6 or np.max(np.abs(atoms.cell)) > 1e6):
        return None
    radius = _radius(model)
    if radius is None:
        return None
    masks = _supports(atoms, model.r_max, delta, radius if hops is None else hops)
    if masks is None:
        return None
    groups = _colors(masks, selected)
    # A near-dense coloring rarely pays back planning and reconstruction.
    if len(groups) * 10 >= len(selected) * 9:
        return None
    return masks, groups


def checked_sites(atoms, groups):
    """The first site of each element that moves together with others."""
    first = {}
    for site in sorted(i for group in groups if len(group) > 1 for i in group):
        first.setdefault(int(atoms.numbers[site]), site)
    return sorted(first.values())


@dataclass(frozen=True)
class Group(DisplacementJob):
    """A transient force evaluation. Only its individual columns are cached."""

    equilibrium: object
    axis: int
    step: float
    sites: tuple  # every displaced site
    members: tuple  # (site, ASE label, force-row bit mask) of the columns to record

    def individual(self):
        """Isolate failures using the original single-displacement geometries."""
        for site, label, _ in self.members:
            image = self.equilibrium.copy()
            image.positions[site, self.axis] += self.step
            yield DisplacementJob(self.parent, label, image)

    def decode(self, forces, equilibrium):
        for _, label, mask in self.members:
            if len(self.sites) == 1:
                yield label, forces
                continue
            raw = equilibrium.copy()
            bits = mask.to_bytes((len(raw) + 7) // 8, "little")
            rows = np.flatnonzero(np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little"))
            raw[rows] = forces[rows]
            yield label, raw


def grouped_jobs(parent, eq, selected, delta, support, records, seen, store, stats, wanted=None, hops=None):
    """Pack only missing columns, preserving a separate key per sign and axis. ``wanted`` restricts them to the given
    ``(site, axis, sign)``, those that crystal symmetry does not relate. ``hops`` marks the supports as truncated.

    Returns the jobs and the columns ``(site, axis)`` to evaluate alone as well, as a check of truncated supports."""
    masks, all_groups = support
    wanted = None if wanted is None else set(wanted)
    eq_key = geometry_key(eq)
    n = len(eq)
    batches, checks = [], []

    def absent(label, tag=""):
        """Register the record of a displacement; whether it is still to be evaluated."""
        # This key names a force-only record, never the energy of the jointly displaced system. The columns of exact
        # supports do not depend on the grouping. Those of truncated ones do, so ``tag`` names their group.
        key = f"force-{tag}{eq_key}-{delta.hex()}-{label}"
        records[label] = (key, n)
        if key in seen:
            return False
        seen.add(key)
        if store.get_by_key(key, n) is not None:
            stats.cached += 1
            return False
        return True

    def grouping(columns):
        return all_groups if len(columns) == len(selected) else _colors(masks, columns)

    for axis in range(3):
        labels = {site: {sign: displacement_name(site, axis, sign) for sign in (-1, 1)
                         if wanted is None or (site, axis, sign) in wanted} for site in selected}
        labels = {site: signs for site, signs in labels.items() if signs}
        columns, used, moved = set(), 0, []
        if hops is None:  # only the missing columns need a place in a group
            labels = {site: {sign: label for sign, label in signs.items() if absent(label)}
                      for site, signs in labels.items()}
            labels = {site: signs for site, signs in labels.items() if signs}
        for group in grouping(labels):
            before = len(batches)
            for sign in (-1, 1):
                members = sites = tuple(i for i in group if sign in labels[i])
                moved.append(sites)
                if hops is not None:  # a resumed run repeats the whole group, for the same truncated columns
                    group_id = hashlib.sha256(",".join(map(str, sites)).encode()).hexdigest()[:16]
                    tag = f"{hops}hops-{group_id}-"
                    members = [i for i in sites if absent(labels[i][sign], tag)]
                if members:
                    columns.update(members)
                    batches.append((axis, sign * delta, sites, tuple((i, labels[i][sign], masks[i]) for i in members)))
            used += len(batches) > before
        stats.colored_columns += len(columns)
        stats.color_groups += used
        if hops is not None:
            checks += [(site, axis) for site in checked_sites(eq, moved)]

    def jobs():
        # Count all colors before the first compute, but build geometries only
        # as the bounded evaluator pulls another batch.
        for axis, step, sites, members in batches:
            image = eq.copy()
            image.positions[list(sites), axis] += step
            yield Group(parent, members[0][1], image, eq, axis, step, sites, members)

    return jobs(), checks
