"""The CPU relaxation step's native loops (``cpp/src/cpu/relax_host.cpp``) on the tensors of the batched driver.

One PyTorch operation costs a few microseconds whatever its size, and a step of :class:`~turbomace.relax.LBFGS` with a
variable cell takes several hundred of them, several times the model's own time for a small structure. The loops here
round as the PyTorch operations they stand for, which every other device keeps.
"""

from __future__ import annotations

import torch

from .. import _core


def on_host(*tensors) -> bool:
    """Whether every tensor is a contiguous float64 CPU tensor outside autograd, which the native loops take as it
    is."""
    return all(t.device.type == "cpu" and t.dtype == torch.float64 and t.is_contiguous() and not t.requires_grad
               for t in tensors)


def _scale(lay):
    return None if lay.step_scale is None else lay.step_scale.numpy()


def _arrays(st, names):
    """The optimiser state ``names`` as arrays the loops write into (a refill can leave them as strided views)."""
    for k in names:
        if not st[k].is_contiguous():
            st[k] = st[k].contiguous()
        yield st[k].detach().numpy()


def lbfgs_step(opt, st, lay, x, f, live, curvature_eps):
    """:func:`turbomace.relax.optimizers._lbfgs_ring`, with the state ``st`` updated in place; returns the step."""
    dr = torch.empty_like(x)
    _core._relax_lbfgs(lay.row_sys.numpy(), _scale(lay), x.numpy(), f.numpy(), live.numpy(),
                       *_arrays(st, ("s", "y", "rho", "gamma", "valid", "head", "prev_x", "prev_g", "has_prev")),
                       dr.numpy(), h0=opt.h0, maxstep=opt.maxstep, curvature_eps=curvature_eps)
    return dr


def laplacian(graph, diag, u):
    """Apply the preconditioner's graph in edge order without materialising a vector per edge."""
    out = torch.empty_like(u)
    _core._relax_laplacian(graph["snd"].numpy(), graph["rcv"].numpy(), graph["off"].numpy(),
                           diag.numpy(), u.numpy(), out.numpy())
    return out


def two_loop(st, lay, g, h0):
    """:func:`turbomace.relax.optimizers._two_loop` with the initial inverse Hessian ``gamma I`` of each system's newest
    valid pair (``h0 I`` without one)."""
    r = torch.empty_like(g)
    _core._relax_two_loop(lay.row_sys.numpy(), g.numpy(),
                          *_arrays(st, ("s", "y", "rho", "gamma", "valid", "head")), r.numpy(), h0=h0)
    return r


def fire_step(opt, st, lay, f, live):
    """:meth:`turbomace.relax.FIRE.step`, which replaces the tensors of the state ``st``."""
    dr = torch.empty_like(f)
    for k in ("v", "dt", "a", "n", "fresh"):
        st[k] = st[k].clone()
    _core._relax_fire(lay.row_sys.numpy(), _scale(lay), f.numpy(), live.numpy(),
                      *_arrays(st, ("v", "dt", "a", "n", "fresh")), dr.numpy(), maxstep=opt.maxstep,
                      dtmax=opt.dtmax, n_min=opt.n_min, finc=opt.finc, fdec=opt.fdec, astart=opt.astart, fa=opt.fa)
    return dr


def expm(a):
    """:func:`turbomace.relax.cell.expm` of a batch of ``3 x 3`` or ``6 x 6`` matrices."""
    out = torch.empty_like(a)
    _core._relax_expm(a.numpy(), out.numpy())
    return out


def exp_cell_forces(pressure, x_cell, c, dE_dstrain, cell):
    """``(-dH/dL / c, F, volume)`` per system: :func:`turbomace.relax.cell.cell_gradient` and what it needs, for the
    cell variable ``x_cell = c L``."""
    g, f_def, vol = torch.empty_like(x_cell), torch.empty_like(x_cell), torch.empty_like(c)
    _core._relax_exp_cell_forces(pressure, *(t.numpy() for t in (x_cell, c, dE_dstrain, cell, g, f_def, vol)))
    return g, f_def, vol


def deform_rows(s, f_def, system, transpose):
    """:func:`turbomace.relax.cell.deform_rows`."""
    out = torch.empty_like(s)
    _core._relax_deform_rows(system.numpy(), s.numpy(), f_def.numpy(), transpose, out.numpy())
    return out


def exp_cell_advance(x_cell, dx, c, live, max_log_strain, volume_range):
    """:meth:`turbomace.relax.ExpCell.advance` without strain constraints."""
    out, runaway = torch.empty_like(x_cell), torch.empty_like(live)
    _core._relax_exp_cell_advance(x_cell.numpy(), dx.numpy(), c.numpy(), live.numpy(), max_log_strain, *volume_range,
                                  out.numpy(), runaway.numpy())
    return out, runaway


def bookkeep(b, energy, forces, cell_force, fmax, max_steps):
    """The convergence bookkeeping of :func:`turbomace.relax.driver._advance_once` for the batch ``b`` (``cell_force``:
    the largest cell force per system, ``None`` at a fixed cell): replaces its flags, energies and forces, and returns
    the live systems, which take a step."""
    names = ("done", "converged", "failed", "energy", "forces")
    for name in names:  # replaced, not written into (_advance)
        setattr(b, name, getattr(b, name).clone())
    live = torch.empty_like(b.done)
    _core._relax_bookkeep(b.system.numpy(), energy.numpy(), forces.numpy(),
                          None if cell_force is None else cell_force.numpy(), b.cellf.relax_positions, float(fmax),
                          int(max_steps), b.steps.numpy(), *(getattr(b, name).numpy() for name in names),
                          live.numpy())
    return live


def all_finite(a) -> bool:
    return _core._relax_all_finite(a.numpy())
