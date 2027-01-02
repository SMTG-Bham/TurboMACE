"""Cell filters for :class:`turbomace.relax.Relaxation`: which cell degrees of freedom are relaxed, and how.

A filter owns the cell variable of every system, its gradient (with the external pressure) and its update. The
optimiser sees its variable as extra rows after the atom rows (``n_rows`` per system) with forces of comparable
size (see :mod:`turbomace.relax.cell`).

* :class:`NoCell`: fixed cell, positions only (molecules, slabs and fixed-volume crystals).
* :class:`ExpCell`: the cell through the exponential of a log-strain ``L`` (deformation ``F = expm(L)``, cell
  ``C0 F^T``), minimising the enthalpy ``E + p V``. In ``L`` the volume is ``V0 exp(tr L)``, so the constraints
  ``hydrostatic_strain`` (``L`` a multiple of the identity) and ``constant_volume`` (``tr L = 0``) and a ``mask``
  of the strain components are exact linear projections of the gradient and the step.
* :class:`FrechetCell`: the same log-strain and exact Frechet derivatives as :class:`ExpCell`.
* :class:`UnitCell`: the deformation gradient ``F`` itself as the (linear) cell variable, conjugate to the first
  Piola-Kirchhoff stress (Tadmor, Smith, Bernstein and Kaxiras, Phys. Rev. B 59, 235 (1999)).
* :class:`StrainCell`: a homogeneous symmetric strain ``eps`` (``F = I + eps``) with the atoms' fractional
  coordinates fixed: only the cell is relaxed.

All variable-cell filters share the cell geometry: each system keeps its starting cell ``C0`` (row vectors) and
the atoms' positions ``s`` in that reference frame; the current cell is ``C0 F^T`` and the positions ``s F^T``.
With the engine's ``W = dE/dstrain`` (eV) and the volume ``V``, the derivative of the enthalpy ``H = E + p V``
with respect to the deformation gradient is ``dH/dF = (W + p V I) F^-T`` (the first Piola-Kirchhoff stress times
the reference volume, the stress conjugate to ``F`` in Tadmor, Smith, Bernstein and Kaxiras 1999), and
``dH/ds = -f F`` for the Cartesian forces ``f``. Derivation: a change ``dF`` is the strain ``d eps = dF F^-1`` of
the current cell, so ``dE = <W, dF F^-1> = <W F^-T, dF>``; Jacobi's formula ``d det F = det F <F^-T, dF>`` gives
``dV = V <F^-T, dF>``.

**Adding a filter.** Subclass :class:`CellFilter`, declare the constructor's arguments in ``params`` and implement
``geometry``, ``gradients`` and ``advance`` on batched ``(S, 3, 3)`` tensors (see :class:`ExpCell`); set
``relax_positions = False`` when the atoms follow the cell (their optimiser rows then carry zero forces and their
forces do not enter the convergence test), and ``supports_domains = True`` only if ``relax(..., domains=)`` runs it.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch

from .._graphed import SYS_STEPS, bucket, graphed, pad0, padding_on
from .._validation import as_float, plain
from . import _host
from .cell import MAX_LOG_STRAIN, VOLUME_RANGE, cell_gradient, deform_rows, det33, expm, inv33

__all__ = ["CellFilter", "ExpCell", "FrechetCell", "NoCell", "StrainCell", "UnitCell", "as_cell_filter"]

_REGISTRY: dict = {}
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
MAX_DEFORMATION = 1.0   # clamp on |F_ij - delta_ij| of the linear cell variables (the volume guard acts first)
VOLUME_NEWTON_STEPS = 4  # fixed Newton iterations restoring det F = 1 (constant_volume of UnitCell, StrainCell)


class CellFilter:
    """Base of the cell filters.

    Class attributes: ``variable_cell`` (whether the cell moves), ``n_rows`` (optimiser rows per system),
    ``relax_positions`` (whether the atoms move relative to the cell), ``supports_domains`` (whether
    ``relax(..., domains=)`` runs the filter), ``pressure`` (eV/Angstrom^3), ``cell_factor`` (scale of the cell
    rows; ``None``: the system's atom count) and ``params`` (the constructor's arguments, for ``repr`` and
    ``to_dict``)."""

    mps_state = True  # every filter runs on the float32 state of a Metal model on mps

    variable_cell = False
    relax_positions = True
    supports_domains = False
    n_rows = 0
    pressure = 0.0
    cell_factor = None
    max_strain = None
    params: tuple = ()

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def objective(self, energy, volume):
        """The function the relaxation minimises, per system: ``E``, or the enthalpy ``E + p V`` of a variable cell
        (``volume`` is ``None`` for a fixed cell). Optimisers with ``needs_energy`` receive it."""
        if not self.variable_cell or volume is None:
            return energy
        return energy + self.pressure * volume

    def check_structure(self, index: int, pbc, cell=None) -> None:
        """Raise ``ValueError`` if structure ``index`` (periodicity ``pbc``, cell rows ``cell``) cannot be relaxed
        with this filter."""

    def row_scale(self, cf: torch.Tensor) -> torch.Tensor:
        """The factor ``c`` per system (``cf``: the atom counts) by which the cell variable is scaled in the
        optimiser's rows (``X = c * variable``, cell forces ``-dH/d(variable) / c``)."""
        if self.cell_factor is None:
            return cf
        if self.cell_factor == "sqrt":
            return 2 * cf.sqrt()
        return torch.full_like(cf, float(self.cell_factor))

    def _step_scale(self, cf, n_atoms, maxstep):
        """Translate the cell step limit into the optimiser's maxstep units for its norm calculation."""
        if self.max_strain is None:
            return None
        scale = (maxstep / self.max_strain) / self.row_scale(cf)
        return torch.cat((cf.new_ones(n_atoms), scale.repeat_interleave(3)))[:, None]

    def _convergence(self, cell_forces, cf):
        """Keep the per-atom stopping criterion when changing the optimiser metric to 2 sqrt(N)."""
        maximum = torch.linalg.vector_norm(cell_forces, dim=-1).amax(-1)
        if self.cell_factor == "sqrt":
            maximum = maximum * (self.row_scale(cf) / cf)
        return maximum

    def stiffness_scale(self, ref_cell: torch.Tensor, cf: torch.Tensor):
        """Per system ``s`` (Angstrom^3) such that the Hessian of the enthalpy in the optimiser's cell variable
        ``X`` at the start is ``s C`` for a small-strain stiffness tensor ``C`` (eV/Angstrom^3), from the reference
        cells ``(S, 3, 3)`` and atom counts ``(S,)``; ``None`` if the filter has no cell variable. Used by
        optimisers with a physical prior on the cell (:class:`~turbomace.relax.CellAwareBFGS`).

        The default serves every filter whose variable is ``X = c * (a strain-like tensor)`` with
        ``c = row_scale(cf)`` (log-strain, ``F - I``, symmetric strain: to first order the strain is
        ``sym(X) / c``), so ``H = H0 + (V0 / 2) sym(X) : C : sym(X) / c^2`` and ``s = V0 / c^2``."""
        if not self.variable_cell:
            return None
        return det33(ref_cell).abs() / self.row_scale(cf) ** 2

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: plain(getattr(self, p)) for p in self.params}}

    @staticmethod
    def from_dict(d: dict) -> "CellFilter":
        d = dict(d)
        cls = _REGISTRY.get(d.pop("type", None))
        if cls is None:
            raise ValueError(f"unknown cell filter in {d!r}")
        return cls(**d)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={plain(getattr(self, p))!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


class NoCell(CellFilter):
    """Fixed cell: only the positions are relaxed (any periodicity)."""

    supports_domains = True


class _VariableCell(CellFilter):
    """Argument checks, geometry and periodicity shared by the variable-cell filters."""

    variable_cell = True
    n_rows = 3

    def geometry(self, s, x_cell, ref_cell, cf, system):
        """Cartesian positions and cells from the reference-frame positions ``s`` and ``x_cell``."""
        f_def = self.deformation(x_cell, cf)
        cell = ref_cell @ f_def.transpose(-1, -2)
        return deform_rows(s, f_def, system), cell

    def _options(self, pressure, mask, hydrostatic_strain, constant_volume, cell_factor=None, max_strain=None):
        self.pressure = as_float("pressure", pressure)
        if not math.isfinite(self.pressure):
            raise ValueError("pressure must be finite")
        for name, v in (("hydrostatic_strain", hydrostatic_strain), ("constant_volume", constant_volume)):
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be True or False, got {v!r}")
        if hydrostatic_strain and constant_volume:
            raise ValueError("hydrostatic_strain and constant_volume together leave nothing to relax: use NoCell()")
        self.hydrostatic_strain, self.constant_volume = hydrostatic_strain, constant_volume
        self.mask = None if mask is None else _mask_matrix(mask)
        self._constrained = self.mask is not None or hydrostatic_strain or constant_volume
        if isinstance(cell_factor, str) and cell_factor == "sqrt":
            if max_strain is None:
                max_strain = 0.05
        elif cell_factor is not None:
            if isinstance(cell_factor, bool):
                raise ValueError(f"cell_factor must be 'sqrt', a positive number or None, got {cell_factor!r}")
            try:
                cell_factor = float(cell_factor)
            except (TypeError, ValueError):
                raise ValueError(f"cell_factor must be 'sqrt', a positive number or None, got {cell_factor!r}") from None
            if not (math.isfinite(cell_factor) and cell_factor > 0):
                raise ValueError(f"cell_factor must be positive and finite, got {cell_factor!r}")
        self.cell_factor = cell_factor
        if max_strain is not None:
            if isinstance(max_strain, bool):
                raise ValueError("max_strain must be positive and finite")
            max_strain = as_float("max_strain", max_strain)
            if not (math.isfinite(max_strain) and max_strain > 0):
                raise ValueError("max_strain must be positive and finite")
        self.max_strain = max_strain

    def check_structure(self, index, pbc, cell=None):
        """A fully periodic structure takes any options. A structure periodic along some axes only (a slab or a
        wire) relaxes its periodic cell vectors: each open axis ``i`` must be Cartesian axis ``i`` (cell row
        ``i`` along it, the periodic rows normal to it, as ASE's slabs are built), the ``mask`` must leave every
        strain component involving an open axis at zero, the pressure must be zero (``p V`` would count the
        vacuum) and neither ``hydrostatic_strain`` nor ``constant_volume`` may be set (both move the open axes)."""
        pbc = np.asarray(pbc, dtype=bool).reshape(3)
        if pbc.all():
            return
        name = type(self).__name__
        if not pbc.any():
            raise ValueError(f"structure {index}: {name} (a variable cell) needs at least one periodic direction; "
                             "use cell=NoCell() for molecules")
        open_ = ~pbc
        axes = "xyz"
        if self.mask is None or (self.mask[open_, :] != 0).any() or (self.mask[:, open_] != 0).any():
            raise ValueError(f"structure {index}: periodic along {''.join(a for a, p in zip(axes, pbc) if p)} only; "
                             f"{name} needs a mask that fixes every strain component involving the open "
                             f"{'/'.join(a for a, o in zip(axes, open_) if o)} axis, e.g. "
                             "mask=[1, 1, 0, 0, 0, 1] for a slab normal to z")
        if self.pressure != 0 or self.hydrostatic_strain or self.constant_volume:
            raise ValueError(f"structure {index}: a structure periodic along some axes only relaxes with pressure=0 "
                             "and without hydrostatic_strain or constant_volume")
        if cell is not None:
            c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
            scale = max(np.abs(c).max(), 1.0)
            for i in np.flatnonzero(open_):
                off = np.delete(c[i], i)
                if abs(c[i, i]) <= 1e-8 * scale or np.abs(off).max() > 1e-8 * scale \
                        or np.abs(c[pbc, i]).max() > 1e-8 * scale:
                    raise ValueError(f"structure {index}: open axis {axes[i]} must be Cartesian axis {axes[i]}: cell "
                                     f"row {i} along it and the periodic rows normal to it")


class ExpCell(_VariableCell):
    """Variable cell through the exponential of a log-strain (see :mod:`turbomace.relax.cell`).

    Minimises the enthalpy ``E + p V``. The cell rows carry ``-dH/dL`` divided by the row scale, by default
    the number of atoms as in ASE's ``FrechetCellFilter``. Needs a periodic structure or a slab or wire
    with the open axes masked.

    Parameters
    ----------
    pressure : float
        External (scalar, hydrostatic) pressure in eV/Angstrom^3 (default 0; the reported energy is ``E``).
    mask : sequence of 6 or 3x3 bool, optional
        Strain components to relax, in Voigt order ``xx, yy, zz, yz, xz, xy`` or as a symmetric 3x3 matrix
        (default all). A masked component of the log-strain stays at zero.
    hydrostatic_strain : bool
        Only scale the cell uniformly (its shape is kept).
    constant_volume : bool
        Keep the volume (``tr L = 0``); the shape relaxes.
    cell_factor : float or "sqrt", optional
        Optimiser row scale. Defaults to the atom count N. A positive number fixes the scale.
        ``"sqrt"`` uses twice the square root of N and retains the default per-atom stopping criterion.
    max_strain : float, optional
        Dimensionless limit on a step of the log strain, using the optimiser's norm convention.
        Defaults to 0.05 for ``cell_factor="sqrt"``. Otherwise the same limit as for atoms applies
        to the scaled cell rows.
    """

    supports_domains = True
    params = ("pressure", "mask", "hydrostatic_strain", "constant_volume", "cell_factor", "max_strain")

    def __init__(self, pressure: float = 0.0, mask=None, hydrostatic_strain: bool = False,
                 constant_volume: bool = False, cell_factor=None, max_strain=None):
        self._options(pressure, mask, hydrostatic_strain, constant_volume, cell_factor, max_strain)

    def project(self, g: torch.Tensor) -> torch.Tensor:
        """The part of ``g`` ``(S, 3, 3)`` (a log-strain gradient or step) that the constraints allow."""
        if not self._constrained:
            return g
        if self.mask is not None:
            g = g * _mask_tensor(tuple(self.mask.flat), g.dtype, g.device)
        eye = torch.eye(3, dtype=g.dtype, device=g.device)
        tr = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3
        if self.hydrostatic_strain:
            g = tr * eye
        elif self.constant_volume:
            g = g - tr * eye
        return g

    # ---- the single-device driver's batched operations (x_cell: (S, 3, 3) = c * L; cf: (S,) atom counts)

    def deformation(self, x_cell, cf):
        """The deformation gradients ``F`` ``(S, 3, 3)``."""
        return expm(x_cell / self.row_scale(cf).view(-1, 1, 1))

    def _cell_forces(self, x_cell, cf, dE_dstrain, volume):
        """Cell forces and deformation, also used by the distributed driver's single-system matmul path."""
        c = self.row_scale(cf).view(-1, 1, 1)
        log_f = x_cell / c
        f_def = expm(log_f)
        cell_f = self.project(-cell_gradient(log_f, f_def, dE_dstrain, volume, self.pressure) / c)
        return cell_f, f_def

    def _graph_systems(self, x_cell):
        """Whether the per-system cell algebra replays as padded CUDA graphs (W4): on CUDA with ``TM_PY_GRAPH`` and
        without strain constraints (their projections build tensors from host data, which a capture cannot)."""
        return not self._constrained and padding_on(x_cell)

    def geometry(self, s, x_cell, ref_cell, cf, system):
        if not self._graph_systems(x_cell):
            return super().geometry(s, x_cell, ref_cell, cf, system)
        S = x_cell.shape[0]
        Sb = bucket(S, SYS_STEPS)
        eye = torch.eye(3, dtype=x_cell.dtype, device=x_cell.device)
        f_def, cell = _exp_geometry(pad0(x_cell, Sb), pad0(self.row_scale(cf), Sb, cf.new_ones(())),
                                    pad0(ref_cell, Sb, eye))
        f_def, cell = f_def[:S], cell[:S]
        return torch.einsum("nj,nij->ni", s, f_def[system]), cell

    def gradients(self, x_cell, cf, cell, forces, dE_dstrain, system):
        """``(cell forces (S, 3, 3), atom forces in the reference frame, volume)``."""
        if self._graph_systems(x_cell):
            S = x_cell.shape[0]
            Sb = bucket(S, SYS_STEPS)
            eye = torch.eye(3, dtype=x_cell.dtype, device=x_cell.device)
            cell_f, f_def, vol = _exp_forces(float(self.pressure), pad0(x_cell, Sb),
                                             pad0(self.row_scale(cf), Sb, cf.new_ones(())), pad0(dE_dstrain, Sb),
                                             pad0(cell, Sb, eye))
            cell_f, f_def, vol = cell_f[:S], f_def[:S], vol[:S]
            return cell_f, torch.einsum("ni,nij->nj", forces, f_def[system]), vol
        if _host.on_host(x_cell, cf, cell, dE_dstrain):
            cell_f, f_def, vol = _host.exp_cell_forces(self.pressure, x_cell, self.row_scale(cf), dE_dstrain, cell)
            cell_f = self.project(cell_f)
        else:
            vol = det33(cell).abs()
            cell_f, f_def = self._cell_forces(x_cell, cf, dE_dstrain, vol)
        return cell_f, deform_rows(forces, f_def, system, transpose=True), vol

    def _project_step(self, x_cell, dx, c):
        """Apply strain constraints and the component clamp, with broadcast cell-row scale ``c``."""
        x_new = x_cell + self.project(dx)
        lim = MAX_LOG_STRAIN * c
        return self.project(torch.maximum(torch.minimum(x_new, lim), -lim))

    def advance(self, x_cell, dx, cf, live):
        """``(new x_cell, runaway)``: the step, clamped to ``|L_ij| <= MAX_LOG_STRAIN``; ``runaway`` marks live
        systems whose volume would leave ``VOLUME_RANGE`` of its start or is not finite (they keep ``x_cell``)."""
        c = self.row_scale(cf).view(-1, 1, 1)
        if not self._constrained and _host.on_host(x_cell, dx, cf):
            return _host.exp_cell_advance(x_cell, dx, c, live, MAX_LOG_STRAIN, VOLUME_RANGE)
        x_new = self._project_step(x_cell, dx, c)
        # det(expm(L)) = exp(tr L): the volume relative to the start
        ratio = torch.exp(torch.diagonal(x_new / c, dim1=-2, dim2=-1).sum(-1))
        runaway = live & (~torch.isfinite(ratio) | (ratio < VOLUME_RANGE[0]) | (ratio > VOLUME_RANGE[1]))
        return torch.where(runaway.view(-1, 1, 1), x_cell, x_new), runaway


@graphed
def _exp_geometry(x_cell, c, ref_cell):
    """``(F, C0 F^T)`` per system: :meth:`ExpCell.geometry`'s cell algebra (the same operations, so the same bits)."""
    f_def = expm(x_cell / c.view(-1, 1, 1))
    return f_def, ref_cell @ f_def.transpose(-1, -2)


@graphed
def _exp_forces(pressure, x_cell, c, dE_dstrain, cell):
    """``(cell forces, F, volume)`` per system for an unconstrained :class:`ExpCell` (as ``gradients``)."""
    vol = det33(cell).abs()
    c = c.view(-1, 1, 1)
    log_f = x_cell / c
    f_def = expm(log_f)
    return -cell_gradient(log_f, f_def, dE_dstrain, vol, pressure) / c, f_def, vol


class FrechetCell(ExpCell):
    """Variable cell through the matrix logarithm of the deformation gradient, with exact Frechet-derivative forces.

    The cell variable is ``L = logm(F)`` (``F`` the deformation gradient from the starting cell; ``L`` is general,
    not only symmetric). Its forces ``-dH/dL_kl = -<dH/dF, D(L)[E_kl]>`` use the exact Frechet derivative ``D(L)``
    of the matrix exponential, computed from ``expm([[L, E], [0, L]])`` (Higham, *Functions of Matrices*, SIAM
    2008, Thm. 3.6 and Sec. 10.6; Najfeld and Havel, Adv. Appl. Math. 16, 321 (1995)). This is :class:`ExpCell`
    exactly: ``ExpCell`` keeps ``L`` itself as the variable (no ``logm`` is evaluated, ``F = expm(L)``), which is
    the same parametrisation, gradient and steps. All options, including ``cell_factor`` (ASE's
    ``exp_cell_factor``) and ``max_strain``, are the same as for :class:`ExpCell`.
    """


class _LinearCell(_VariableCell):
    """A cell variable linear in the deformation gradient: ``X = c (F - I)``, ``F`` general (``UnitCell``) or
    symmetric (``StrainCell``). ``dH/dF = (W + p V I) F^-T``; the constraints act on ``F - I``:

    * ``mask``: masked components of ``F - I`` stay zero (a linear projection);
    * ``hydrostatic_strain``: ``F - I`` stays a multiple of the identity (a linear projection);
    * ``constant_volume``: ``det F = 1``. The gradient and the step are projected on the tangent plane
      ``<cof F, dF> = 0`` (``d det F = det F <F^-T, dF>``) within the mask, and after each step a fixed number of
      Newton iterations along the projected normal restores ``det F = 1`` to rounding.
    """

    symmetric = False
    supports_domains = True  # relax(domains=) runs gradients and advance on its one system
    params = ExpCell.params

    def __init__(self, pressure: float = 0.0, mask=None, hydrostatic_strain: bool = False,
                 constant_volume: bool = False, cell_factor=None, max_strain=None):
        self._options(pressure, mask, hydrostatic_strain, constant_volume, cell_factor, max_strain)
        if constant_volume and self.mask is not None and not np.diagonal(self.mask).any():
            # The volume normal F^-T is diagonal at F = I, so it vanishes on a shear-only subspace: there det F = 1
            # is not a smooth constraint (a symmetric shear g has det(I + g) = 1 - g^2, so only g = 0 keeps it).
            raise ValueError(f"{type(self).__name__}: constant_volume needs a mask that relaxes at least one "
                             "diagonal component (xx, yy or zz); with a shear-only mask use ExpCell, where the "
                             "volume is exp(tr L) and shears keep it")

    def _linear(self, g):
        """Symmetry, mask and hydrostatic projections (linear, independent of ``F``)."""
        if self.symmetric:
            g = 0.5 * (g + g.transpose(-1, -2))
        if self.mask is not None:
            g = g * _mask_tensor(tuple(self.mask.flat), g.dtype, g.device)
        if self.hydrostatic_strain:
            tr = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3
            g = tr * torch.eye(3, dtype=g.dtype, device=g.device)
        return g

    def _normal(self, f_def):
        """The volume gradient direction ``F^-T`` within the allowed subspace."""
        return self._linear(inv33(f_def).transpose(-1, -2))

    def project(self, g: torch.Tensor, f_def: torch.Tensor) -> torch.Tensor:
        """The part of ``g`` ``(S, 3, 3)`` (a gradient or step in ``F``) that the constraints allow at ``F``."""
        g = self._linear(g)
        if self.constant_volume:
            n = self._normal(f_def)
            g = g - ((g * n).sum((-2, -1)) / (n * n).sum((-2, -1)))[:, None, None] * n
        return g

    def deformation(self, x_cell, cf):
        c = self.row_scale(cf).view(-1, 1, 1)
        return torch.eye(3, dtype=x_cell.dtype, device=x_cell.device) + x_cell / c

    def gradients(self, x_cell, cf, cell, forces, dE_dstrain, system):
        c = self.row_scale(cf).view(-1, 1, 1)
        f_def = self.deformation(x_cell, cf)
        vol = det33(cell).abs()
        w = dE_dstrain + self.pressure * vol.view(-1, 1, 1) * torch.eye(3, dtype=vol.dtype, device=vol.device)
        d_f = w @ inv33(f_def).transpose(-1, -2)  # dH/dF
        cell_f = self.project(-d_f / c, f_def)
        if self.relax_positions:
            f_atoms = deform_rows(forces, f_def, system, transpose=True)
        else:
            f_atoms = torch.zeros_like(forces)
        return cell_f, f_atoms, vol

    def advance(self, x_cell, dx, cf, live):
        """``(new x_cell, runaway)``: the projected step, clamped to ``|F_ij - delta_ij| <= MAX_DEFORMATION``;
        ``runaway`` marks live systems whose volume ``det F`` (relative to the start) leaves ``VOLUME_RANGE``."""
        c = self.row_scale(cf).view(-1, 1, 1)
        eye = torch.eye(3, dtype=x_cell.dtype, device=x_cell.device)
        f_old = eye + x_cell / c
        u = (x_cell + self.project(dx, f_old)) / c
        u = self._linear(torch.maximum(torch.minimum(u, torch.full_like(u, MAX_DEFORMATION)),
                                       torch.full_like(u, -MAX_DEFORMATION)))
        if self.constant_volume:  # Newton along the projected normal at the old F: det(I + u) = 1
            n = self._normal(f_old)
            for _ in range(VOLUME_NEWTON_STEPS):
                f_new = eye + u
                cof = det33(f_new)[:, None, None] * inv33(f_new).transpose(-1, -2)
                slope = (cof * n).sum((-2, -1))
                ok = slope.abs() > 1e-300
                t = (1.0 - det33(f_new)) / torch.where(ok, slope, torch.ones_like(slope))
                u = u + torch.where(ok, t, torch.zeros_like(t))[:, None, None] * n
        ratio = det33(eye + u)
        bad = ~torch.isfinite(ratio) | (ratio < VOLUME_RANGE[0]) | (ratio > VOLUME_RANGE[1])
        runaway = live & bad
        return torch.where(runaway.view(-1, 1, 1), x_cell, u * c), runaway


class UnitCell(_LinearCell):
    """Variable cell through the deformation gradient ``F`` itself (a linear cell variable).

    Following Tadmor, Smith, Bernstein and Kaxiras, Phys. Rev. B 59, 235 (1999) (the deformation gradient as the
    variable of a homogeneously deformed crystal, with the first Piola-Kirchhoff stress as its conjugate), the cell
    is ``C0 F^T`` and the atoms ``s F^T`` (``s`` in the starting frame); the force conjugate to ``F`` is minus the
    first Piola-Kirchhoff stress times the reference volume, ``-dH/dF = -(W + p V I) F^-T`` for the enthalpy
    ``H = E + p V`` (``W = dE/dstrain`` the engine's virial; ``V0 P = V sigma F^-T``, the Piola transform; the
    module docstring derives it from ``d eps = dF F^-1`` and Jacobi's formula). This is the exact gradient
    (not the small-strain approximation ``-(W + p V I)``). The optimiser's cell rows are ``X = c (F - I)`` with
    forces ``-dH/dF / c`` (``c`` the number of atoms, or ``cell_factor``). ``F`` has nine components; its rotation
    part has zero force, as the energy is rotation invariant. Needs structures periodic in all three directions, or slabs and wires with the open axes masked.

    Parameters
    ----------
    pressure : float
        External (scalar, hydrostatic) pressure in eV/Angstrom^3 (default 0; the reported energy is ``E``).
        ASE calls this ``scalar_pressure``.
    mask : sequence of 6 or 3x3 bool, optional
        Components of ``F - I`` to relax, Voigt order ``xx, yy, zz, yz, xz, xy`` or a symmetric 3x3 (default all).
    hydrostatic_strain : bool
        ``F - I`` stays a multiple of the identity: uniform scaling, shape kept.
    constant_volume : bool
        ``det F = 1`` (exactly, to rounding): the volume is kept, the shape relaxes. Needs a ``mask`` that relaxes
        at least one diagonal component (``ValueError`` otherwise; use :class:`ExpCell` for shear-only masks).
    cell_factor : float or "sqrt", optional
        Row scale as in :class:`ExpCell`, by default the number of atoms.
    max_strain : float, optional
        Step limit as in :class:`ExpCell`, applied to the linear variable ``F - I``.
    """


class StrainCell(_LinearCell):
    """Homogeneous strain of the cell with the atoms' fractional coordinates fixed: only the cell is relaxed.

    The variable is a symmetric strain ``eps``: ``F = I + eps``, cell ``C0 F^T`` (rotation-free), atoms ``s F^T``
    with ``s`` fixed (no atomic relaxation; the atoms' forces neither move them nor enter the convergence test,
    which is on the cell forces only). The force is the symmetric part of ``-dH/dF = -(W + p V I) F^-T``
    (``H = E + p V``), the exact gradient of ``H`` along symmetric strains. No paper describes this filter; it is
    the homogeneous-deformation (Cauchy-Born) energy minimised over the strain, with the stress conjugate to
    ``F`` as in Tadmor et al., Phys. Rev. B 59, 235 (1999). Needs structures periodic in all three directions, or slabs and wires with the open axes masked.

    Parameters
    ----------
    pressure : float
        External (scalar, hydrostatic) pressure in eV/Angstrom^3 (default 0).
    mask : sequence of 6 or 3x3 bool, optional
        Strain components to relax, Voigt order ``xx, yy, zz, yz, xz, xy`` or a symmetric 3x3 (default all).
    hydrostatic_strain : bool
        Uniform scaling only.
    constant_volume : bool
        ``det(I + eps) = 1`` to rounding. Needs a ``mask`` that relaxes at least one diagonal component
        (``ValueError`` otherwise; use :class:`ExpCell` for shear-only masks).
    cell_factor : float or "sqrt", optional
        Row scale as in :class:`ExpCell`, by default the number of atoms.
    max_strain : float, optional
        Step limit as in :class:`ExpCell`, applied to the linear variable ``F - I``.
    """

    symmetric = True
    relax_positions = False


@functools.lru_cache(maxsize=32)
def _mask_tensor(values, dtype, device):
    """A strain mask on the device, kept between steps (a CUDA graph cannot copy it from the host)."""
    return torch.tensor(values, dtype=dtype, device=device).view(3, 3)


def _mask_matrix(mask):
    m = np.asarray(mask)
    if m.shape == (6,):
        out = np.zeros((3, 3))
        for v, (i, j) in zip(m, _VOIGT):
            out[i, j] = out[j, i] = bool(v)
    elif m.shape == (3, 3):
        out = m.astype(bool).astype(np.float64)
        if not np.array_equal(out, out.T):
            raise ValueError("a 3x3 mask must be symmetric")
    else:
        raise ValueError(f"mask must have 6 (Voigt) or 3x3 entries, got shape {m.shape}")
    if not out.any():
        raise ValueError("the mask relaxes no strain component: use NoCell()")
    return out


def as_cell_filter(cell) -> CellFilter:
    if isinstance(cell, CellFilter):
        return cell
    raise ValueError(f"cell must be a cell filter (NoCell(), ExpCell(pressure=...), FrechetCell(), UnitCell() or "
                     f"StrainCell()) from turbomace.relax, got {cell!r} (relax_cell=True/False was replaced by "
                     "cell=ExpCell()/NoCell())")
