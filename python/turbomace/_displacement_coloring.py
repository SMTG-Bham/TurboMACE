"""Simultaneous finite differences on verified local force fields.

The supported energy programs have two message-passing steps. Density
normalisation and the optional pair repulsion only read edges at their
own sites. Thus two coordinates in one site energy are at most four
undirected hops apart. Disjoint four-hop balls can be displaced together.
"""

from dataclasses import dataclass

import numpy as np

from ._displacement_evaluation import DisplacementJob
from ._displacement_store import geometry_key
from ._displacement_symmetry import displacement_name
from .neighbors import _single_nl


def _radius(model):
    """Fail closed for custom compute methods, extra inputs and nonlocal terms."""
    from .model import TurboMACE

    if (type(model) is not TurboMACE or "compute" in vars(model) or model.precision != "fp64"
            or model.is_hip or model.is_metal or model.dispersion is not None
            or model.takes_system_inputs or model._hx_id is not None or model._head_id is not None
            or model.r_max != 6.0 or getattr(model.engine, "alchemical", False)
            or (model.is_cuda and not getattr(model.engine, "_repeated_allowed", False))):
        return None
    from ._repeated import _MP, _MPA

    ops = [op.op for op in model.program.ops]
    if ops != _MP.split() and ops != _MPA.split():
        return None
    return 2 * ops.count("conv")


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
    taken, groups = [], []
    for site in sorted(sites, key=lambda i: -masks[i].bit_count()):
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


def plan(model, atoms, selected, delta):
    """Return compact row masks and site groups, or keep ordinary batching."""
    # Bound the two generations of bit masks. Avoid planning tiny systems,
    # extreme coordinate scales or a displacement outside the screened range.
    if (atoms.constraints or len(selected) < 32 or len(atoms) > 8192 or delta > 0.1
            or np.max(np.abs(atoms.positions)) > 1e6 or np.max(np.abs(atoms.cell)) > 1e6):
        return None
    radius = _radius(model)
    if radius is None:
        return None
    masks = _supports(atoms, model.r_max, delta, radius)
    if masks is None:
        return None
    groups = _colors(masks, selected)
    # A near-dense coloring rarely pays back planning and reconstruction.
    if len(groups) * 10 >= len(selected) * 9:
        return None
    return masks, groups


@dataclass(frozen=True)
class Group(DisplacementJob):
    """A transient force evaluation. Only its individual columns are cached."""

    equilibrium: object
    axis: int
    step: float
    members: tuple  # (site, ASE label, force-row bit mask)

    def individual(self):
        """Isolate failures using the original single-displacement geometries."""
        for site, label, _ in self.members:
            image = self.equilibrium.copy()
            image.positions[site, self.axis] += self.step
            yield DisplacementJob(self.parent, label, image)

    def decode(self, forces, equilibrium):
        for _, label, mask in self.members:
            if len(self.members) == 1:
                yield label, forces
                continue
            raw = equilibrium.copy()
            bits = mask.to_bytes((len(raw) + 7) // 8, "little")
            rows = np.flatnonzero(np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little"))
            raw[rows] = forces[rows]
            yield label, raw


def grouped_jobs(parent, eq, selected, delta, support, records, seen, store, stats, wanted=None):
    """Pack only missing columns, preserving a separate key per sign and axis. ``wanted`` restricts them to the given
    ``(site, axis, sign)``, those that crystal symmetry does not relate."""
    masks, all_groups = support
    wanted = None if wanted is None else set(wanted)
    eq_key = geometry_key(eq)
    n = len(eq)
    batches = []
    for axis in range(3):
        missing = {}
        for site in selected:
            for sign in (-1, 1):
                if wanted is not None and (site, axis, sign) not in wanted:
                    continue
                label = displacement_name(site, axis, sign)
                # This key names a force-only record, never the energy of the
                # jointly displaced system. It is independent of the grouping.
                key = f"force-{eq_key}-{delta.hex()}-{label}"
                records[label] = (key, n)
                if key in seen:
                    continue
                seen.add(key)
                if store.get_by_key(key, n) is not None:
                    stats.cached += 1
                else:
                    missing.setdefault(site, {})[sign] = label
        groups = all_groups if len(missing) == len(selected) else _colors(masks, missing)
        stats.colored_columns += len(missing)
        stats.color_groups += len(groups)
        for group in groups:
            for sign in (-1, 1):
                members = tuple((i, missing[i][sign], masks[i]) for i in group if sign in missing[i])
                if not members:
                    continue
                batches.append((axis, sign * delta, members))

    def jobs():
        # Count all colors before the first compute, but build geometries only
        # as the bounded evaluator pulls another batch.
        for axis, step, members in batches:
            image = eq.copy()
            image.positions[[i for i, _, _ in members], axis] += step
            yield Group(parent, members[0][1], image, eq, axis, step, members)

    return jobs()
