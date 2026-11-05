"""Cell filters for :func:`turbomace.relax.relax`: which cell degrees of freedom are relaxed, and how.

A filter owns the cell variable of every system, its gradient (with the external pressure) and its update. The
optimiser sees its variable as extra rows after the atom rows (``n_rows`` per system) with forces of comparable
size (see :mod:`turbomace.relax.cell`).

* :class:`NoCell`: fixed cell, positions only (molecules, slabs and fixed-volume crystals).
* :class:`ExpCell`: the cell through the exponential of a log-strain ``L`` (deformation ``F = expm(L)``, cell
  ``C0 F^T``), minimising the enthalpy ``E + p V``. In ``L`` the volume is ``V0 exp(tr L)``, so the constraints
  ``hydrostatic_strain`` (``L`` a multiple of the identity) and ``constant_volume`` (``tr L = 0``) and a ``mask``
  of the strain components are exact linear projections of the gradient and the step.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .cell import MAX_LOG_STRAIN, VOLUME_RANGE, cell_gradient, det33, expm

__all__ = ["CellFilter", "ExpCell", "NoCell", "as_cell_filter"]

_REGISTRY: dict = {}
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


class CellFilter:
    """Base of the cell filters (``variable_cell``: whether the cell moves; ``n_rows``: optimiser rows per
    system; ``pressure`` in eV/Angstrom^3; ``params``: the constructor's arguments, for ``repr`` and ``to_dict``)."""

    variable_cell = False
    n_rows = 0
    pressure = 0.0
    params: tuple = ()

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def check_structure(self, index: int, pbc) -> None:
        """Raise ``ValueError`` if structure ``index`` (periodicity ``pbc``) cannot be relaxed with this filter."""

    def stiffness_scale(self, ref_cell: torch.Tensor, cf: torch.Tensor):
        """Per system ``s`` (Angstrom^3) such that the Hessian of the enthalpy in the optimiser's cell variable
        ``X`` at the start is ``s C`` for a small-strain stiffness tensor ``C`` (eV/Angstrom^3), from the reference
        cells ``(S, 3, 3)`` and atom counts ``(S,)``; ``None`` if the filter has no cell variable. Used by
        optimisers with a physical prior on the cell (:class:`~turbomace.relax.CellAwareBFGS`)."""
        return None

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: _plain(getattr(self, p)) for p in self.params}}

    @staticmethod
    def from_dict(d: dict) -> "CellFilter":
        d = dict(d)
        cls = _REGISTRY.get(d.pop("type", None))
        if cls is None:
            raise ValueError(f"unknown cell filter in {d!r}")
        return cls(**d)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={_plain(getattr(self, p))!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


def _plain(v):
    return v.tolist() if isinstance(v, np.ndarray) else v


class NoCell(CellFilter):
    """Fixed cell: only the positions are relaxed (any periodicity)."""


class ExpCell(CellFilter):
    """Variable cell through the exponential of a log-strain (see :mod:`turbomace.relax.cell`).

    Minimises the enthalpy ``E + p V``; the cell rows of the optimiser carry ``-dH/dL`` divided by the number of
    atoms (as ASE's ``FrechetCellFilter`` scales them). Needs structures periodic in all three directions.

    Parameters
    ----------
    pressure : float
        External pressure in eV/Angstrom^3 (default 0; the reported energy is ``E``).
    mask : sequence of 6 or 3x3 bool, optional
        Strain components to relax, in Voigt order ``xx, yy, zz, yz, xz, xy`` or as a symmetric 3x3 matrix
        (default all). A masked component of the log-strain stays at zero.
    hydrostatic_strain : bool
        Only scale the cell uniformly (its shape is kept).
    constant_volume : bool
        Keep the volume (``tr L = 0``); the shape relaxes.
    """

    variable_cell = True
    n_rows = 3
    params = ("pressure", "mask", "hydrostatic_strain", "constant_volume")

    def __init__(self, pressure: float = 0.0, mask=None, hydrostatic_strain: bool = False,
                 constant_volume: bool = False):
        try:
            self.pressure = float(pressure)
        except (TypeError, ValueError):
            raise ValueError(f"pressure must be a number, got {pressure!r}") from None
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

    def check_structure(self, index, pbc):
        if not np.asarray(pbc, dtype=bool).all():
            raise ValueError(f"structure {index}: ExpCell (a variable cell) needs periodic boundaries in all "
                             "directions; use cell=NoCell() for molecules and slabs")

    def stiffness_scale(self, ref_cell, cf):
        """``V0 / n^2``: ``X = n L`` and, at ``L = 0``, the strain is ``sym(L)`` to first order, so
        ``H = H0 + (V0 / 2) sym(L) : C : sym(L) = H0 + (V0 / (2 n^2)) sym(X) : C : sym(X)``."""
        return det33(ref_cell).abs() / (cf * cf)

    def project(self, g: torch.Tensor) -> torch.Tensor:
        """The part of ``g`` ``(S, 3, 3)`` (a log-strain gradient or step) that the constraints allow."""
        if not self._constrained:
            return g
        if self.mask is not None:
            g = g * torch.as_tensor(self.mask, dtype=g.dtype, device=g.device)
        eye = torch.eye(3, dtype=g.dtype, device=g.device)
        tr = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3
        if self.hydrostatic_strain:
            g = tr * eye
        elif self.constant_volume:
            g = g - tr * eye
        return g

    # ---- the single-device driver's batched operations (x_cell: (S, 3, 3) = n_atoms * L; cf: (S,) atom counts)

    def geometry(self, s, x_cell, ref_cell, cf, system):
        """Cartesian positions and cells from the reference-frame positions ``s`` and ``x_cell``."""
        f_def = expm(x_cell / cf.view(-1, 1, 1))
        cell = ref_cell @ f_def.transpose(-1, -2)
        pos = torch.einsum("nj,nij->ni", s, f_def[system])
        return pos, cell

    def gradients(self, x_cell, cf, cell, forces, dE_dstrain, system):
        """``(cell forces (S, 3, 3), atom forces in the reference frame, volume)``."""
        log_f = x_cell / cf.view(-1, 1, 1)
        f_def = expm(log_f)
        vol = det33(cell).abs()
        cell_f = self.project(-cell_gradient(log_f, f_def, dE_dstrain, vol, self.pressure) / cf.view(-1, 1, 1))
        return cell_f, torch.einsum("ni,nij->nj", forces, f_def[system]), vol

    def advance(self, x_cell, dx, cf, live):
        """``(new x_cell, runaway)``: the step, clamped to ``|L_ij| <= MAX_LOG_STRAIN``; ``runaway`` marks live
        systems whose volume would leave ``VOLUME_RANGE`` of its start (they keep ``x_cell``)."""
        x_new = x_cell + self.project(dx)
        lim = MAX_LOG_STRAIN * cf.view(-1, 1, 1)
        x_new = self.project(torch.maximum(torch.minimum(x_new, lim), -lim))
        # det(expm(L)) = exp(tr L): the volume relative to the start
        ratio = torch.exp(torch.diagonal(x_new / cf.view(-1, 1, 1), dim1=-2, dim2=-1).sum(-1))
        runaway = live & ((ratio < VOLUME_RANGE[0]) | (ratio > VOLUME_RANGE[1]))
        return torch.where(runaway.view(-1, 1, 1), x_cell, x_new), runaway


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
    raise ValueError(f"cell must be a cell filter (NoCell() or ExpCell(pressure=...)) from turbomace.relax, got "
                     f"{cell!r} (relax_cell=True/False was replaced by cell=ExpCell()/NoCell() in #48)")
