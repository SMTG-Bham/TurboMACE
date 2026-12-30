"""Steps of thermostats and barostats on whole systems as one native step (``cpp/include/turbomace/md_couple.hpp``).

These components sum over a system's atoms, work out one factor or matrix per system from the sum and move the atoms
and the cell by it. As tensor operations that is 10 to 60 kernels each time on small arrays, which on CUDA take longer
than the model's forces for a few hundred atoms. The loop on the CPU and the kernel on CUDA agree with them to rounding
and use the same noise. The functions return ``False`` or ``None`` where the state needs the tensor operations: HIP,
Metal, and systems spread over several devices (``domains=``)."""

from __future__ import annotations

import math

import torch

from .. import _core

(_BUSSI, _CHAIN, _RESCALE, MTK_BEFORE, MTK_MOVE, MTK_AFTER, PISTON_MOVE, PISTON_KICK, _MELCHIONNA_KICK,
 _MELCHIONNA_MOVE, _HOOVER) = range(11)  # md_couple::Kind


def _offsets(system, n):
    """The first atom of every system and the number of atoms, or ``None`` if the systems' atoms are mixed."""
    if (system[1:] < system[:-1]).any():
        return None
    return torch.searchsorted(system, torch.arange(n + 1, dtype=system.dtype))


def _begin(st, kind, dims=1):
    """The arguments of a step of ``kind`` on the state ``st`` and the arrays they point into, or ``None``."""
    if not st.whole or st.vel.dtype != torch.float64 or st.pos_lo is not None:
        return None
    if st.vel.is_cuda:
        if torch.version.hip is not None or not hasattr(_core, "_cuda_md_couple") or st.segments.perm is not None:
            return None
        offsets = st.segments.offsets
    elif st.vel.device.type == "cpu":
        offsets = st.cached("couple_offsets", lambda: _offsets(st.system, st.S))
    else:
        return None
    if offsets is None:
        return None
    a = _core.MdCoupleArgs()
    a.kind, a.dims, a.n_systems, a.dt = kind, dims, st.S, st.dt
    return a, dict(offsets=offsets, mass=st.mass, kt=st.kt, dof=st.dof, vel=st.vel)


def _run(st, a, arrays):
    for name, t in arrays.items():
        if not t.is_contiguous() or t.dtype != (torch.int64 if name == "offsets" else torch.float64):
            raise ValueError(f"{name} of a thermostat or barostat step must be contiguous and of type float64")
        setattr(a, name, t.data_ptr())
    if st.vel.is_cuda:
        with torch.cuda.device(st.vel.device):
            _core._cuda_md_couple(a, torch.cuda.current_stream().cuda_stream)
    else:
        _core._md_couple(a)


def _chain(a, arrays, xi, p_xi, q, sub, steps):
    a.chain_length, a.chain_steps = xi.shape[1], steps
    a.set_sub_steps(sub)
    arrays.update(xi=xi, p_xi=p_xi, q=q)


def _run_cell(st, a, arrays):
    """:func:`_run` for a step that moves the cell and its volume."""
    cell, volume = st.cell.contiguous(), st.volume if st.static_cell else st.volume.clone()
    arrays.update(pos=st.pos, virial=st.W.contiguous(), cell=cell, volume=volume)
    if a.dims == 9 and "cell_ref" not in arrays:
        arrays["cell_ref"] = st.cell_ref.contiguous()
    _run(st, a, arrays)
    st.set_cell(cell, volume)


def bussi(st, c, r1, normals=None, chi=None):
    """Scale the velocities of every system by its :func:`~.integrators.bussi_alpha`, from standard normals:
    ``normals`` ``(N, 3)``, or the part ``chi`` of each atom in the chi-square variate, and ``r1`` per system.
    ``(energies before, factors)`` or ``None``."""
    step = _begin(st, _BUSSI)
    if step is None:
        return None
    a, arrays = step
    a.c = c
    k, alpha = st.vel.new_empty(st.S), st.vel.new_empty(st.S)
    arrays.update({"normals": normals} if chi is None else {"chi": chi}, noise=r1.contiguous(), kinetic=k,
                  factor=alpha)
    _run(st, a, arrays)
    return k, alpha


def chain(st, xi, p_xi, q, sub, steps):
    """A half step of the particles' Nose-Hoover chain (:func:`~._chain.half_step`) and the velocities' scaling."""
    step = _begin(st, _CHAIN)
    if step is None:
        return False
    _chain(*step, xi, p_xi, q, sub, steps)
    _run(st, *step)
    return True


def rescale_cell(st, pressure, compressibility, tau, r):
    """One step of stochastic cell rescaling with the normals ``r``: ``(S,)`` for the volume, ``(S, 3, 3)`` for the
    full cell. Moves the atoms, turns the forces with the box and sets the cell."""
    step = _begin(st, _RESCALE, 1 if r.dim() == 1 else 9)
    if step is None:
        return False
    a, arrays = step
    a.pressure, a.compressibility, a.tau = pressure, compressibility, tau
    arrays.update(noise=r.contiguous(), forces=st.forces)
    _run_cell(st, a, arrays)
    return True


def mtk(st, kind, pressure, p, bath_mass, chain_dof, xi, p_xi, q, sub, steps, mask=None):
    """A part (``MTK_BEFORE``, ``MTK_MOVE`` or ``MTK_AFTER``) of the step of a Martyna-Tobias-Klein barostat with the
    momentum ``p``: ``(S,)``, ``(S, 3, 3)``, or ``(S, 3)`` for the cell vectors that ``mask`` ``(3,)`` selects."""
    step = _begin(st, kind, math.prod(p.shape[1:]))
    if step is None:
        return False
    a, arrays = step
    a.pressure, a.chain_dof = pressure, chain_dof
    _chain(a, arrays, xi, p_xi, q, sub, steps)
    arrays.update(momentum=p, bath_mass=bath_mass, **({} if mask is None else {"mask": mask}))
    if kind == MTK_MOVE:
        _run_cell(st, a, arrays)
    else:  # (the cell and its orientation are read, or not used)
        arrays.update(pos=st.pos, virial=st.W.contiguous(), cell=st.cell.contiguous(), volume=st.volume,
                      cell_ref=st.cell_ref.contiguous())
        _run(st, a, arrays)
    return True


def piston(st, kind, pressure, velocity, bath_mass, friction=0.0, noise=None, heat=None):
    """A part (``PISTON_MOVE`` or ``PISTON_KICK``) of the step of a Langevin piston with ``velocity`` ``(S, 1)`` or
    ``(S, 3)``; ``friction`` times the time step, normals ``noise`` and ``heat`` ``(S,)`` are the first's."""
    step = _begin(st, kind, velocity.shape[1])
    if step is None:
        return False
    a, arrays = step
    a.pressure, a.c = pressure, friction
    arrays.update(momentum=velocity, bath_mass=bath_mass)
    if kind == PISTON_MOVE:
        arrays.update(noise=noise.contiguous(), **({} if heat is None else {"heat": heat}))
        _run_cell(st, a, arrays)
    else:
        arrays.update(pos=st.pos, virial=st.W.contiguous(), cell=st.cell.contiguous(), volume=st.volume)
        _run(st, a, arrays)
    return True


def melchionna(st, move, pressure, eta, bath_mass, frame, allowed):
    """The part of the step of a Melchionna barostat with the strain rate ``eta`` in ``frame`` (both ``(S, 3, 3)``) that
    moves the positions and the cell (``move``), or the half step that acts on the velocities. ``allowed`` ``(3, 3)``
    selects the components that change."""
    step = _begin(st, _MELCHIONNA_MOVE if move else _MELCHIONNA_KICK, 9)
    if step is None:
        return False
    a, arrays = step
    a.pressure = pressure
    arrays.update(momentum=eta, bath_mass=bath_mass, cell_ref=frame, mask=allowed)
    if move:
        _run_cell(st, a, arrays)
    else:
        arrays.update(pos=st.pos, virial=st.W.contiguous(), cell=st.cell.contiguous(), volume=st.volume)
        _run(st, a, arrays)
    return True


def hoover(st, zeta, xi, q):
    """A half step of one Nose-Hoover friction ``zeta`` with its integral ``xi`` and mass ``q``, all ``(S,)``."""
    step = _begin(st, _HOOVER)
    if step is None:
        return False
    a, arrays = step
    arrays.update(p_xi=zeta, xi=xi, q=q)
    _run(st, a, arrays)
    return True
