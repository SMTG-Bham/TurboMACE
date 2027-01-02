"""The constraints of a batch (:class:`BatchConstraints`) and the drivers' ``constraints`` argument
(:func:`per_structure`, :func:`bind_all`, :func:`removed_dof`, ...).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
import torch

from .ase import constraints_from_ase
from .atoms import FixAtoms, _PackedFixAtoms
from .base import Constraint
from .symmetry import FixSymmetry


# ---------------------------------------------------------------- the batch

def _apart(bound, classes):
    """Whether no atom has constraints of two of ``classes`` (:meth:`~.base.Constraint.touched`), as with fixed atoms
    of a slab and an adsorbate that keeps to a line, or with structures of unlike constraints in one batch. Their
    projections then do not disturb each other."""
    for cons in bound:
        atoms: Dict[type, list] = {}
        for c, data in cons:
            if type(c) in classes:
                atoms.setdefault(type(c), []).append(c.touched(data))
        if len(atoms) < 2:
            continue
        if any(a is None for parts in atoms.values() for a in parts):
            return False
        each = np.concatenate([np.unique(np.concatenate(parts)) for parts in atoms.values()])
        if len(np.unique(each)) < len(each):
            return False
    return True


class BatchConstraints:
    """The constraints of a batch, packed per class (``bound``: one list of ``(constraint, data)`` per system,
    ``offsets``: the first atom of each system).

    ``w`` is the metric of the projections per atom (the inverse masses in MD, ones in a relaxation); ``mass`` the
    atoms' masses (for :class:`FixCom`). The drivers keep ``system``, ``S``, ``cell`` up to date on the batch they
    pass as ``ctx``; this object adds ``w``, ``w_bonds`` (``w`` with zeros at atoms fixed by :class:`FixAtoms`) and
    ``mass``.
    """

    def __init__(self, bound, offsets, S, device, w, mass):
        groups: Dict[type, list] = {}
        for j, cons in enumerate(bound):
            for c, data in cons:
                groups.setdefault(type(c), []).append((c, data, int(offsets[j]), j))
        self.device, self.S = device, S
        self.w, self.mass = w, mass
        free = torch.ones_like(w)
        for c, data, off, _ in groups.get(FixAtoms, []):
            free[torch.as_tensor(data["idx"] + off, dtype=torch.int64, device=device)] = 0.0
        self.w_bonds = w * free
        ordered = sorted(groups.items(), key=lambda kv: kv[0].order)
        self.packed = [cls.pack(entries, self) for cls, entries in ordered]
        self.proj = [p for p in self.packed if p.projects]
        kinds = {cls for (cls, _), p in zip(ordered, self.packed) if p.projects}
        self.one_pass = _apart(bound, kinds)
        if not self.one_pass and FixAtoms in kinds:
            # bonds and internal coordinates do not move a fixed atom (zero weight), so after the fixed atoms they need
            # no second pass
            others = [p for p in self.proj if not isinstance(p, _PackedFixAtoms)]
            if all(p.internal for p in others) and _apart(bound, kinds - {FixAtoms}):
                self.proj = [p for p in self.proj if isinstance(p, _PackedFixAtoms)] + others
                self.one_pass = True
        self.zero_drift = self.one_pass and all(p.zero_drift for p in self.proj)
        self.graph_safe = self.one_pass and all(p.graph_safe for p in self.packed)
        # a variable-cell relaxation moves the atoms with the cell and then applies these in Cartesian coordinates
        # (ASE's cell filters); without them the reference-frame step gives the same result
        self.cartesian_steps = any(p.projects and cls.cell_frame == "cartesian" for (cls, _), p in zip(ordered,
                                                                                                         self.packed))
        self.has_cell = FixSymmetry in groups
        self.has_restraint_virial = any(p.restraint_virial for p in self.packed)
        self._every_cell = all(c.adjust_cell for c, *_ in groups.get(FixSymmetry, []))
        self._bound, self._offsets = bound, offsets
        self.internal = [p for p in self.proj if p.internal]
        self._bond_tree = _bond_tree(bound, offsets, device)
        self.has_bonds = bool(self.internal) and self._bond_tree is not None
        # where FixAtoms holds bonded atoms: the free atoms (1 or 0), and what _bond_virial needs for the reactions
        self._free = self._held = None
        self.several_held = False
        if self.has_bonds and FixAtoms in groups:
            held, self.several_held = _held_clusters(self._bond_tree, free)
            if held is not None:
                self._free, self._held = free, held

    @staticmethod
    def build(bound, offsets, S, device, w, mass) -> Optional["BatchConstraints"]:
        """A :class:`BatchConstraints`, or ``None`` when no system has a constraint."""
        if not any(bound):
            return None
        return BatchConstraints(bound, offsets, S, device, w, mass)

    class _Ctx:
        __slots__ = ("system", "S", "cell", "w", "w_bonds", "mass", "device")

    def _ctx(self, batch, cell=None):
        ctx = BatchConstraints._Ctx()
        ctx.system, ctx.S, ctx.cell = batch.system, self.S, batch.cell if cell is None else cell
        ctx.w, ctx.w_bonds, ctx.mass, ctx.device = self.w, self.w_bonds, self.mass, self.device
        return ctx

    # Several constraint classes in one batch (e.g. a bond whose atom also lies in a fixed plane): the projections
    # are applied in turn until nothing changes (alternating projections, which converge to the projection onto the
    # intersection; J. von Neumann, Functional Operators II, Princeton 1950, Thm. 13.7). A single pass where
    # no atom has constraints of two classes, and for fixed atoms with fixed bonds (``one_pass``).
    ALTERNATE_TOL = 1e-12  # relative to the field's largest entry (positions: to at least 1 Angstrom)
    ALTERNATE_MAX = 1000

    def _alternate(self, apply, x, floor=1e-300):
        apply()
        for _ in range(self.ALTERNATE_MAX):
            prev = x.clone()
            apply()
            change = float((x - prev).abs().max()) if x.numel() else 0.0
            if change <= self.ALTERNATE_TOL * max(float(x.abs().max()) if x.numel() else 0.0, floor):
                return
        warnings.warn("constraints: the alternating projections of several constraints did not converge "
                      f"({self.ALTERNATE_MAX} rounds); are they compatible?", RuntimeWarning, stacklevel=3)

    def forces(self, batch, pos, forces, energy, virial=None, cell=None, bond_virial=True, molecular=False):
        """Add the restraint forces and energies, then project the forces (in place): ``f <- P(w f) / w``.

        ``virial``: a per-system ``(S, 3, 3)`` ``dE/dstrain`` to which the virial of the bond constraints' forces is
        added (in place; not with ``bond_virial=False``), ``-sum_i x_i f_c,i`` over the atoms of bonded clusters with
        each cluster made whole, so a barostat sees the pressure of the constrained system (as GROMACS adds the
        constraint virial), and the virial ``-r (x) f`` of the atom-pair restraints (:class:`Hookean`,
        :class:`ExternalForce`). ``cell``: the current cells, when ``batch.cell`` is not them (a variable-cell
        relaxation keeps the reference cells there). ``molecular``: the barostat scales the bonded clusters as rigid
        bodies, so the virial gets the molecular correction instead of the bond constraints' own virial."""
        ctx = self._ctx(batch, cell)
        for p in self.packed:
            p.add_forces(ctx, pos, forces, energy, virial)
        if not self.proj:
            return
        if virial is not None and bond_virial and self.has_bonds and molecular:
            # a molecular barostat moves the rigid molecules as wholes: the engine's atomic virial plus the
            # intramolecular part of the physical forces (the constraint forces are internal and drop out)
            virial.add_(self.molecular_virial(batch, pos, self.mass, forces))
        elif virial is not None and bond_virial and self.has_bonds:
            # the bond-type constraints' own forces (projected alone: other constraints' corrections are not
            # internal forces and would make the virial depend on the origin)
            f = forces if self._free is None else forces * self._free[:, None]  # (a fixed atom does not accelerate)
            b = f * self.w[:, None]
            for p in self.internal:
                p.project(ctx, b, pos)
            virial.add_(self._bond_virial(batch, pos, b / self.w[:, None] - f))
        if self.one_pass:
            for p in self.proj:
                p.project_forces(ctx, forces, pos)
            return
        a = forces * self.w[:, None]
        self._alternate(lambda: [p.project(ctx, a, pos) for p in self.proj], a)
        forces.copy_(a / self.w[:, None])

    def restraint_energy(self, batch, pos, cell):
        """The restraints' energy per system ``(S,)`` at positions ``pos`` and cells ``cell`` (a trial geometry of a
        Monte-Carlo volume move): no forces, no virial."""
        ctx = self._ctx(batch, cell)
        energy = torch.zeros(self.S, dtype=pos.dtype, device=pos.device)
        for p in self.packed:
            if not p.projects:
                p.restraint_energy(ctx, pos, energy)
        return energy

    def configuration_dof(self):
        """Per system the position degrees of freedom the constraints leave: ``3 n`` less what they remove
        (``removed_dof``), as a float64 tensor ``(S,)``. The exponent (times 3) of the volume in the configurational
        integral of a Monte-Carlo volume move, where every free Cartesian coordinate scales with ``V^(1/3)``."""
        if getattr(self, "_cfg_dof", None) is None:
            starts = [int(o) for o in self._offsets]
            ends = starts[1:] + [len(self.mass)]
            m = self.mass.detach().cpu().numpy()
            self._cfg_dof = torch.tensor(
                [3.0 * (e - s) - removed_dof(cons, m[s:e]) for cons, s, e in zip(self._bound, starts, ends)],
                dtype=torch.float64, device=self.device)
        return self._cfg_dof

    def relax_forces(self, batch, pos, cell, energy, forces, virial, restraint_virial):
        """``(energy, forces, virial)`` that a relaxation minimises with, from the engine's (``virial`` ``None`` at a
        fixed cell): with the restraints, and the forces projected onto the constraints. The inputs stay as they are."""
        energy, forces = energy.clone(), forces.clone()
        if virial is None:
            self.forces(batch, pos, forces, energy)
        elif restraint_virial and self.has_restraint_virial:
            # the atom-pair restraints' virial joins the engine's (TM_RELAX_RESTRAINT_VIRIAL=0 leaves it out)
            virial = virial.clone()
            self.forces(batch, pos, forces, energy, virial=virial, cell=cell, bond_virial=False)
        else:  # as ASE's cell filters: the forces at the current cell; no constraint or restraint term in the
            # cell force
            self.forces(batch, pos, forces, energy, cell=cell)
        return energy, forces, virial

    def linear_steps(self, variable_cell):
        """Whether a relaxation's steps stay on the constraints without a projection of their own when they are built
        from projected forces, with one factor per system: linear projections in the frame of the steps that do not
        disturb each other. With a variable cell the group average of :class:`FixSymmetry` must cover the cell of every
        system that has it."""
        if not self.one_pass or not all(p.linear for p in self.proj):
            return False
        return not variable_cell or (not self.cartesian_steps and self._every_cell)

    def only_fixed(self):
        """The atoms that :class:`FixAtoms` holds, or ``None`` if the batch has any other constraint."""
        if all(type(c) is FixAtoms for cons in self._bound for c, _ in cons):
            return self.packed[0].idx
        return None

    def shake_virial(self, batch, x_old, x_free, h, dt):
        """Virial of the bond-type constraints' position corrections in a drift of ``h`` within a step ``dt``:
        the SHAKE correction ``dx`` of a velocity-Verlet drift is the displacement of a constraint force
        ``G = 2 m dx / (h dt)`` acting over the step (the centripetal tension of rotating rigid molecules, which
        the force projection does not see). Returns ``-sum_i x_i G_i`` per system ``(S, 3, 3)``."""
        ctx = self._ctx(batch)
        x = x_free.clone()
        for p in self.internal:
            p.adjust_positions(ctx, x_old, x)
        return self.impulse_virial(batch, x, (x - x_free) / h, dt, x_old)

    def impulse_virial(self, batch, x, dv, dt, x_old=None):
        """The same from the change ``dv`` of the velocities, at the corrected positions ``x``. ``x_old``: the positions
        before the drift, whose bond vectors the correction follows (needed with ``several_held``)."""
        return self._bond_virial(batch, x, (2.0 / dt) * self.mass[:, None] * dv, x_old)

    def _lattice_shift(self, batch):
        """The lattice vectors ``(n, 3)`` that make every bonded cluster whole when added to its atoms
        (``self._bond_tree[0]``): those of the constraints' own periodic images, which the drivers' unwrapped
        positions keep for the whole run."""
        atoms, image, _ = self._bond_tree
        return torch.einsum("ni,nij->nj", image, batch.cell[batch.system[atoms]])

    def _molecules(self, batch):
        """``(atoms, index, K, system, count)``: the bonded clusters' atoms, each atom's cluster number, the number of
        clusters, their systems and the number of scaling centres per system (clusters plus the atoms in none)."""
        if getattr(self, "_mol", None) is None:
            atoms, _, roots = self._bond_tree
            uniq, index = torch.unique(roots, return_inverse=True)
            n_all = torch.zeros(self.S, dtype=torch.float64, device=self.device).index_add_(
                0, batch.system, torch.ones(len(batch.system), dtype=torch.float64, device=self.device))
            in_cl = torch.zeros(self.S, dtype=torch.float64, device=self.device).index_add_(
                0, batch.system[atoms], torch.ones(len(atoms), dtype=torch.float64, device=self.device))
            k_sys = torch.zeros(self.S, dtype=torch.float64, device=self.device).index_add_(
                0, batch.system[uniq], torch.ones(len(uniq), dtype=torch.float64, device=self.device))
            self._mol = (atoms, index, len(uniq), batch.system[uniq], n_all - in_cl + k_sys)
        return self._mol

    def scaled_centres(self, batch):
        """Per system ``(S,)`` the number of centres a volume move scales with :meth:`scale_molecules`: the bonded
        clusters (each as one rigid body) plus the atoms in no cluster."""
        return self._molecules(batch)[4]

    def _centre(self, batch, field, mass):
        """The mass-weighted mean ``(K, 3)`` of ``field`` (rows of the clustered atoms) over each bonded cluster."""
        atoms, index, k, _, _ = self._molecules(batch)
        m = mass[atoms]
        com = torch.zeros((k, 3), dtype=field.dtype, device=field.device).index_add_(0, index, m[:, None] * field)
        return com / torch.zeros(k, dtype=field.dtype, device=field.device).index_add_(0, index, m)[:, None]

    def scale_molecules(self, batch, pos, mass, scale):
        """``pos`` after a volume move that scales the centre of mass of every bonded cluster (made whole along its
        bonds) and moves its atoms rigidly with it, so bond lengths and internal coordinates are unchanged; atoms in
        no cluster scale about the origin (the exact move for rigid molecules, Frenkel and Smit Sec. 5.4 for
        molecular systems). ``scale``: a linear factor per system ``(S,)``, or a deformation per system ``(S, 3, 3)``
        acting on row vectors, ``x <- x M`` (anisotropic barostats). The cell must change by the same ``scale``: every
        atom stays in its periodic image."""
        atoms, index, _, _, _ = self._molecules(batch)
        shift = self._lattice_shift(batch)
        centre = self._centre(batch, pos[atoms] + shift, mass)[index] - shift  # of the cluster at each atom's image
        if scale.dim() == 1:
            scale = scale[batch.system][:, None]
            out = pos * scale
            out[atoms] = pos[atoms] + (scale[atoms] - 1.0) * centre
            return out
        scale = scale[batch.system]
        eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
        out = torch.einsum("ni,nij->nj", pos, scale)
        out[atoms] = pos[atoms] + torch.einsum("ni,nij->nj", centre, scale[atoms] - eye)
        return out

    def centre_velocity(self, batch, vel, mass):
        """``vel`` with the velocity of every atom of a bonded cluster replaced by its cluster's centre-of-mass
        velocity (atoms in no cluster keep theirs): the velocities of the scaled centres of a molecular barostat."""
        atoms, index, _, _, _ = self._molecules(batch)
        out = vel.clone()
        out[atoms] = self._centre(batch, vel[atoms], mass)[index]
        return out

    def molecular_virial(self, batch, pos, mass, forces):
        """``sum_i f_i (x) (x_i - R_i)`` per system ``(S, 3, 3)`` over the atoms of bonded clusters, ``R_i`` the centre
        of mass of the atom's cluster (made whole) and ``f`` the physical forces: added to the engine's virial
        ``W_ab = dE/d eps_ab`` (``-sum f_a x_b``) it gives the virial of a strain that moves the molecules rigidly,
        ``-sum_clusters F_a R_b`` (the constraint forces cancel inside a cluster)."""
        atoms, index, _, _, _ = self._molecules(batch)
        x = pos[atoms] + self._lattice_shift(batch)
        rel = x - self._centre(batch, x, mass)[index]
        full = torch.zeros((len(pos), 3, 3), dtype=pos.dtype, device=pos.device)
        full[atoms] = forces[atoms][:, :, None] * rel[:, None, :]  # [a, b] = f_a (x - R)_b, as dE/d eps_ab = -f_a x_b
        return self._per_system(batch, full)

    def molecular_dof(self, batch, dof):
        """The degrees of freedom of the scaled centres per system ``(S,)``, given the structure's ``dof``: three per
        centre less the translations the run removes (``dof`` against ``configuration_dof``)."""
        return 3.0 * self.scaled_centres(batch) - (self.configuration_dof() - dof.to(torch.float64))

    def _bond_virial(self, batch, pos, f_c, at=None):
        """``-sum_i x_i f_c,i`` per system over the bonded atoms, positions made whole along each cluster's tree.

        ``f_c`` is zero on atoms that :class:`FixAtoms` holds: the projections do not give the force of a bond on its
        fixed end. In a cluster with one fixed atom that force is minus the sum of the others, so positions count from
        that atom. With several (``several_held``) see :meth:`_held_virial`. ``at``: the positions whose bond vectors
        ``f_c`` follows (default ``pos``)."""
        atoms = self._bond_tree[0]
        xb, fb = pos[atoms] + self._lattice_shift(batch), f_c[atoms]
        if self.several_held:
            return self._held_virial(batch, xb, f_c, pos if at is None else at)
        if self._held is not None:
            xb = xb - xb[self._held]
        full = torch.zeros((len(pos), 3, 3), dtype=pos.dtype, device=pos.device)
        full[atoms] = xb[:, :, None] * fb[:, None, :]
        return -self._per_system(batch, full)

    def _per_system(self, batch, full):
        return batch.sum(full) if hasattr(batch, "sum") else torch.zeros(
            (self.S, 3, 3), dtype=full.dtype, device=full.device).index_add_(0, batch.system, full)

    def _held_virial(self, batch, xb, f_c, at):
        """The virial of the bond-type constraints from the work of ``f_c`` on the free atoms, for clusters with more
        than one fixed atom, whose forces on the fixed atoms do not follow from a sum.

        The displacement ``u_i = x_i,a e_b`` changes constraint ``k`` by ``sum_i grad_i s_k . u_i``. Its projection
        ``P u`` changes no constraint and equals ``u`` on the fixed atoms, so ``v = u - P u`` changes each as ``u`` does
        and is zero on the fixed atoms. With ``f_c,i = sum_k l_k grad_i s_k``, the sum of ``f_c,i . v_i`` over the free
        atoms is the sum of ``f_c,i . u_i`` over all atoms: minus the entry ``(a, b)`` of the virial."""
        ctx, atoms = self._ctx(batch), self._bond_tree[0]
        work = torch.zeros((len(at), 3, 3), dtype=at.dtype, device=at.device)
        for a in range(3):
            for b in range(3):
                u = torch.zeros_like(at)
                u[atoms, b] = xb[:, a]
                rest = u.clone()
                for p in self.internal:
                    p.project(ctx, rest, at)
                work[:, a, b] = (f_c * (u - rest)).sum(-1)
        return -self._per_system(batch, work)

    def project(self, batch, u, pos):
        """Project a displacement-like field ``u`` (velocities, steps) in place."""
        ctx = self._ctx(batch)
        if self.one_pass:
            for p in self.proj:
                p.project(ctx, u, pos)
            return
        self._alternate(lambda: [p.project(ctx, u, pos) for p in self.proj], u)

    def adjust_velocities(self, batch, x, v, h):
        """Change the projected velocities ``v`` in place so that a drift ``x + h v`` keeps the constraints: what
        :meth:`adjust_positions` does for a drift, with the RATTLE change of the velocities it implies (``zero_drift``)."""
        ctx = self._ctx(batch)
        for p in self.proj:
            p.adjust_velocities(ctx, x, v, h)

    def check(self):
        """Issue the warnings of corrections that ran on the device since the last call. Reads from the device."""
        for p in self.proj:
            p.check()

    def adjust_positions(self, batch, x_old, x_new, cell=None):
        """Move ``x_new`` back onto the constraints (in place), from ``x_old``; ``cell`` as in :meth:`forces`."""
        ctx = self._ctx(batch, cell)
        if self.one_pass:
            for p in self.proj:
                p.adjust_positions(ctx, x_old, x_new)
            return
        delta = x_new - x_old  # alternate on the displacement (its scale sets the tolerance)

        def apply():
            x_new.copy_(x_old + delta)
            for p in self.proj:
                p.adjust_positions(ctx, x_old, x_new)
            delta.copy_(x_new - x_old)

        self._alternate(apply, delta, floor=1.0)
        x_new.copy_(x_old + delta)

    def axes_invariant(self, e, mask):
        """Per system ``(S,)`` bool: whether the symmetry operations of :class:`FixSymmetry` map each selected cell axis
        (``mask``, rows of the unit vectors ``e`` ``(S, 3, 3)``) onto a selected one; all true without symmetry."""
        ok = torch.ones(e.shape[0], dtype=torch.bool, device=e.device)
        for p in self.packed:
            if hasattr(p, "axes_invariant"):
                ok &= p.axes_invariant(None, e, mask)
        return ok

    def cell(self, batch, g):
        """Symmetrise a per-system cell gradient, step or deformation ``(S, 3, 3)`` (identity without
        :class:`FixSymmetry`): the group average ``(1/|G|) sum_g Q_g^T g Q_g``, which commutes with every operation."""
        if not self.has_cell:
            return g
        ctx = self._ctx(batch)
        for p in self.packed:
            g = p.cell(ctx, g)
        return g


def _bond_tree(bound, offsets, device):
    """The atoms ``(n,)`` of the bonded clusters of a batch (from the constraints' ``links``), the integer images
    ``(n, 3)`` that make each cluster whole around its lowest atom along a spanning tree, and that atom ``(n,)``;
    ``None`` without bonds."""
    adj: Dict[int, List[tuple]] = {}
    for off, cons in zip(offsets, bound):
        for c, d in cons:
            links = c.links(d)
            if links is None:
                continue
            pairs, image = np.asarray(links[0]) + int(off), np.asarray(links[1])
            for (a, b), up, down in zip(pairs.tolist(), image.tolist(), (-image).tolist()):
                adj.setdefault(a, []).append((b, down))
                adj.setdefault(b, []).append((a, up))
    if not adj:
        return None
    root_of, image_of = {}, {}
    for root in sorted(adj):
        if root in root_of:
            continue
        root_of[root], image_of[root] = root, (0, 0, 0)
        queue = [root]
        for p in queue:  # breadth first: the queue grows while it is read
            for c, step in adj[p]:
                if c not in root_of:
                    root_of[c] = root
                    image_of[c] = tuple(m + n for m, n in zip(image_of[p], step))
                    queue.append(c)
    atoms = sorted(root_of)
    index = torch.as_tensor(atoms, dtype=torch.int64, device=device)
    image = torch.as_tensor([image_of[a] for a in atoms], dtype=torch.float64, device=device)
    return index, image, torch.as_tensor([root_of[a] for a in atoms], dtype=torch.int64, device=device)


def _held_clusters(tree, free):
    """``(held, several)`` of the clusters of :func:`_bond_tree`, with ``free`` zero at the atoms held by
    :class:`FixAtoms`: per bonded atom the row (in the tree) of its cluster's first fixed atom, or of its lowest atom
    without one (``None`` if no cluster has a fixed atom), and whether a cluster has free atoms and several fixed
    ones."""
    atoms, _, roots = (t.cpu().numpy() for t in tree)
    fixed = free.cpu().numpy()[atoms] == 0
    if not fixed.any():
        return None, False
    _, cluster = np.unique(roots, return_inverse=True)
    count, size = np.bincount(cluster, weights=fixed), np.bincount(cluster)
    rows = np.lexsort((atoms, ~fixed, cluster))  # the fixed atoms of each cluster first
    first = rows[np.concatenate([[0], np.cumsum(size)[:-1]])]
    return (torch.as_tensor(first[cluster], dtype=torch.int64, device=tree[0].device),
            bool(np.any((count > 1) & (count < size))))


# ---------------------------------------------------------------- the constraints argument

def _is_list_of_constraints(x):
    return isinstance(x, (list, tuple)) and all(isinstance(c, Constraint) for c in x)


def is_per_structure(constraints, n) -> bool:
    """Whether ``constraints`` is one list per structure (``n`` of them) rather than one list for all."""
    if constraints is None or isinstance(constraints, (str, Constraint)):
        return False
    seq = list(constraints)
    return (len(seq) == n and len(seq) > 0 and not all(isinstance(c, Constraint) for c in seq)
            and all(x is None or _is_list_of_constraints(x) for x in seq))


def per_structure(constraints, structures) -> List[List[Constraint]]:
    """The constraints of every structure from a driver's ``constraints`` argument.

    ``"auto"`` (the drivers' default): each structure's ``atoms.constraints`` (:func:`constraints_from_ase`);
    ``None`` or ``[]``: none; a :class:`Constraint` or a list of them: the same for every structure (indices refer
    to each structure's atoms); a list with one entry per structure, each a list of constraints or ``None``.
    """
    n = len(structures)
    if isinstance(constraints, str):
        if constraints != "auto":
            raise ValueError(f"constraints must be 'auto', None, a list of constraints or one list per structure, "
                             f"got {constraints!r}")
        return [constraints_from_ase(at, i) for i, at in enumerate(structures)]
    if constraints is None:
        return [[] for _ in range(n)]
    if isinstance(constraints, Constraint):
        return [[constraints] for _ in range(n)]
    try:
        seq = list(constraints)
    except TypeError:
        raise ValueError(f"constraints must be a list of turbomace constraints, got {constraints!r}") from None
    if all(isinstance(c, Constraint) for c in seq):
        return [list(seq) for _ in range(n)]
    if is_per_structure(seq, n):
        return [list(x or []) for x in seq]
    raise ValueError("constraints must be 'auto', None, a list of turbomace constraints (FixAtoms(...), ...) for every "
                     f"structure, or one list per structure ({n}), got {constraints!r}")


def bind_all(per_struct, structures, driver, variable_cell=False):
    """``(constraint, data)`` lists per structure, checked for ``driver`` (``"md"`` or ``"relax"``)."""
    out = []
    for i, (cons, at) in enumerate(zip(per_struct, structures)):
        bound = []
        for c in cons:
            if driver == "md" and not c.in_md:
                raise NotImplementedError(f"{type(c).__name__} is implemented for relax only, not md")
            if driver == "relax" and not c.in_relax:
                raise NotImplementedError(f"{type(c).__name__} is implemented for md only, not relax")
            if variable_cell and not c.variable_cell:  # (every class can: kept for future ones)
                raise NotImplementedError(f"{type(c).__name__} with a variable cell is not implemented; use "
                                          "cell=NoCell() (structure {i})".replace("{i}", str(i)))
            try:
                data = c.bind(at)
                if driver == "md":
                    c.check_md(data)
                bound.append((c, data))
            except ValueError as exc:
                raise ValueError(f"structure {i}: {exc}") from None
        out.append(bound)
    return out


SYMMETRY_DOF_MAX_ATOMS = 1500  # FixSymmetry with other constraints: dense rank of a 3n x 3n projector


def _removed_with_symmetry(bound, masses):
    """``removed_dof`` of FixSymmetry together with other constraints: ``3n`` less the dimension of the symmetric
    subspace (range of the group average ``P``) on which the other constraints' linearised rows vanish."""
    sym = [(c, d) for c, d in bound if isinstance(c, FixSymmetry)]
    others = [(c, d) for c, d in bound if not isinstance(c, FixSymmetry) and c.removed_dof(d)]
    if len(sym) > 1:
        raise NotImplementedError("more than one FixSymmetry on a structure in MD")
    rot, perm = sym[0][1]["rot"], sym[0][1]["perm"]
    g, n = perm.shape
    if n > SYMMETRY_DOF_MAX_ATOMS:
        raise NotImplementedError(f"FixSymmetry with other constraints in MD counts the degrees of freedom with a "
                                  f"dense {3 * n} x {3 * n} projector; up to {SYMMETRY_DOF_MAX_ATOMS} atoms")
    p = np.zeros((n, 3, n, 3))
    for k in range(g):  # u'_i = (1/|G|) sum_g Q_g^T u_{g(i)}
        p[np.arange(n), :, perm[k], :] += rot[k].T[None] / g
    p = p.reshape(3 * n, 3 * n)
    vals, vecs = np.linalg.eigh(0.5 * (p + p.T))
    basis = vecs[:, vals > 0.5]
    rows = []
    for c, d in others:
        ar, br = c.atom_rows(d), c.bond_rows(d)
        if ar is not None:
            for i, blk in zip(np.asarray(ar[0]), np.asarray(ar[1])):
                for r in np.asarray(blk).reshape(-1, 3):
                    row = np.zeros(3 * n)
                    row[3 * int(i):3 * int(i) + 3] = r
                    rows.append(row)
        if br is not None:
            for (a, b), v in zip(np.asarray(br[0]), np.asarray(br[1])):
                row = np.zeros(3 * n)
                row[3 * int(a):3 * int(a) + 3] = v
                row[3 * int(b):3 * int(b) + 3] = -np.asarray(v)
                rows.append(row)
        if ar is None and br is None:
            if c.fixes_com:
                if masses is None:
                    raise NotImplementedError("FixSymmetry with FixCom needs the masses")
                for k in range(3):
                    row = np.zeros((n, 3))
                    row[:, k] = masses
                    rows.append(row.reshape(-1))
            else:
                raise NotImplementedError(f"{type(c).__name__} together with FixSymmetry in MD is not implemented "
                                          "(its degrees of freedom cannot be counted in the symmetric subspace)")
    free = basis.shape[1]
    if rows:
        free -= int(np.linalg.matrix_rank(np.asarray(rows) @ basis, tol=1e-8))
    return 3 * n - free


def removed_dof(bound, masses=None) -> int:
    """Degrees of freedom removed by all constraints of one structure, counting overlapping constraints once.

    The sum of the per-constraint counts is exact unless constraints act on the same atoms (``FixAtoms`` on atoms
    that also sit in ``FixBondLengths`` pairs, ``FixedPlane`` plus ``FixedLine``, ...). Constraints that expose
    ``atom_rows`` / ``bond_rows`` are therefore counted as the rank of their linearised rows, per cluster of atoms
    linked by bonds; the others (``FixCom`` ...) add their own count.
    """
    if any(isinstance(c, FixSymmetry) for c, _ in bound) and \
            any(not isinstance(c, FixSymmetry) and c.removed_dof(d) for c, d in bound):
        return _removed_with_symmetry(bound, masses)
    total = 0
    atom_blocks, bond_blocks = [], []
    for c, d in bound:
        ar, br = c.atom_rows(d), c.bond_rows(d)
        if ar is None and br is None:
            total += c.removed_dof(d)
            continue
        if ar is not None:
            atom_blocks.append(ar)
        if br is not None:
            bond_blocks.append(br)
    per_atom = {}                      # atom -> stacked rows, only for atoms in bonds (the rest is counted at once)
    bonded = set()
    for pairs, _ in bond_blocks:
        bonded.update(int(i) for i in np.asarray(pairs).reshape(-1))
    free_idx, free_rows = [], []
    for idx, rows in atom_blocks:
        idx = np.asarray(idx)
        inb = np.fromiter((int(i) in bonded for i in idx), bool, len(idx)) if bonded else np.zeros(len(idx), bool)
        for i, r in zip(idx[inb], rows[inb]):
            per_atom.setdefault(int(i), []).append(np.asarray(r, dtype=np.float64))
        if (~inb).any():
            free_idx.append(idx[~inb])
            free_rows.append(np.asarray(rows)[~inb])
    if free_idx:                       # atoms outside bonds: rank of the stacked rows of each atom
        order = np.concatenate(free_idx)
        allrows = np.concatenate([r.reshape(len(r), -1, 3) for r in free_rows]) if len({r.shape[1] for r in free_rows}) == 1 else None
        uniq, inv = np.unique(order, return_inverse=True)
        if len(uniq) == len(order) and allrows is not None:
            total += int(np.linalg.matrix_rank(allrows).sum())
        else:
            acc = {}
            for idx, rows in zip(free_idx, free_rows):
                for i, r in zip(idx, rows):
                    acc.setdefault(int(i), []).append(np.asarray(r, dtype=np.float64))
            total += sum(int(np.linalg.matrix_rank(np.concatenate(v))) for v in acc.values())
    if bond_blocks:                    # clusters of bonded atoms: union-find, then the rank of each cluster
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        bonds = []
        for pairs, vec in bond_blocks:
            for (a, b), v in zip(np.asarray(pairs), np.asarray(vec)):
                a, b = int(a), int(b)
                parent[find(a)] = find(b)
                bonds.append((a, b, np.asarray(v, dtype=np.float64)))
        clusters = {}
        for a, b, v in bonds:
            clusters.setdefault(find(a), []).append((a, b, v))
        for members in clusters.values():
            atoms_c = sorted({x for a, b, _ in members for x in (a, b)})
            col = {a: j for j, a in enumerate(atoms_c)}
            rows = []
            for a, b, v in members:
                r = np.zeros(3 * len(atoms_c))
                r[3 * col[a]:3 * col[a] + 3] = v
                r[3 * col[b]:3 * col[b] + 3] = -v
                rows.append(r)
            for a in atoms_c:
                for blk in per_atom.get(a, ()):
                    for br in blk:
                        r = np.zeros(3 * len(atoms_c))
                        r[3 * col[a]:3 * col[a] + 3] = br
                        rows.append(r)
            total += int(np.linalg.matrix_rank(np.asarray(rows)))
    return total


def anchors(bound) -> bool:
    return any(c.anchors(d) for c, d in bound)


def fixes_com(bound) -> bool:
    return any(c.fixes_com for c, _ in bound)


def free_translations(bound) -> int:
    """Uniform translations the constraints of one structure leave free (3 without any that restrict them)."""
    return min([3] + [int(getattr(c, "free_translations", lambda d: 3)(d)) for c, d in bound])
