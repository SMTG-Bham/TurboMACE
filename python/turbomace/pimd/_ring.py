"""The propagation of the ring polymers between two force calls as one native step.

The half steps before and after a force call are some 150 tensor operations on small arrays: four products with the
normal-mode transform and twenty kernels for each draw of noise, twice per step. On CUDA they cost more than half of a
force call for 32 beads of 192 atoms, and far more than the call for a molecule. ``cpp/include/turbomace/pimd_ring.hpp``
has them as one kernel, or one loop on the CPU, that takes an atom's beads to normal modes, applies the kicks, free ring
steps and thermostat there and transforms back once. Positions, momenta and the thermostat's heat agree with the tensor
operations to rounding, and the noise is the same. ``TM_PIMD_FUSED=0``: the tensor operations (A/B).
"""

from __future__ import annotations

import torch

from .._env import env_off

KICK1, DRIFT1, THERMOSTAT, KICK2, DRIFT2, FORCES = 1, 2, 4, 8, 16, 32  # pimd_ring::Part
MAX_BEADS = 256  # pimd_ring::kMaxBeads, on CUDA


def native_ring(run):
    """A :class:`NativeRing` for the propagation of ``run``, or ``None`` where it needs the tensor operations: global
    and coloured-noise thermostats, a constrained collective variable, and HIP or Metal models. All of these hold for a
    whole run, so a walker's path, and with it its bits, never depends on the walkers beside it."""
    from .. import _core

    st = run.state
    device = st.q.device.type
    if (env_off("TM_PIMD_FUSED") or device not in ("cpu", "cuda") or torch.version.hip is not None
            or not hasattr(_core, "cuda_pimd_ring" if device == "cuda" else "pimd_ring")
            or (device == "cuda" and st.P > MAX_BEADS) or not st.A
            or any(x is not None for x in (run.gle, run.gterms, run.cv))):
        return None
    return NativeRing(run)


class NativeRing:
    """The arrays of one set of walkers (a run that drops a walker makes a new object)."""

    def __init__(self, run):
        from .. import _core

        st = run.state
        self.state, self.thermostat, self.bcocb = st, run.thermostat is not None, run.bcocb
        a = self.args = _core.PimdRingArgs()
        a.beads, a.atoms, a.half_dt, a.seed = st.P, st.A, run.h, run.seedtag
        rows = lambda t: t.reshape(st.P, st.A).contiguous()  # noqa: E731
        self.kept = dict(transform=run.C.contiguous(), q=st.q, p=st.p, force=run.Fk,
                         half_inv_mass=run.half_inv_mass.contiguous(), keys=run.keys.contiguous())
        self.kept.update(zip("abc", map(rows, run.coeff_half if run.bcocb else run.coeff)))
        if run.bias is not None:
            self.kept["bias"] = run.Fb
        if run.modes is not None:
            self.kept.update(mq=run.modes.q, mp=run.modes.p, mf=run.modes.f)
        if run.free is not None:
            self.kept.update(free=run.free, hold=run.qfix)
        if run.fmask is not None:
            self.kept["frozen"] = run.fmask
        self.terms = None  # of the centre of mass's momentum, per atom
        if run.com_w is not None:
            along, ratio = (run.com_w, torch.ones_like(run.com_w)) if run.com_p is None else run.com_p
            self.kept.update(along=along.contiguous(), ratio=ratio.contiguous(), walker=st.walker.contiguous())
            self.terms = st.q.new_zeros(st.A, 6)
        self.steps = [[rows(t) for t in c] for c in ((run.ocoeff,) if run.joined is None else (
            (run.joined.c, run.joined.sigma), (run.joined.full_c, run.joined.full_sigma)))] if self.thermostat else []
        self.joined = run.joined is not None
        for name, t in self.kept.items():
            if not t.is_contiguous():
                raise ValueError(f"{name} of a ring-polymer step must be contiguous")
            setattr(a, name, t.data_ptr())
        cuda = "cuda_" if st.q.is_cuda else ""
        self._run, self._com = (getattr(_core, cuda + name) for name in ("pimd_ring", "pimd_ring_com"))

    def _step(self, parts, counter, heat):
        a = self.args
        if parts & THERMOSTAT:
            # the first O step of a run whose O steps are joined has no half step before it (JoinedPILE.coefficients)
            damp, kick = self.steps[0 if counter == 2 else -1]
            a.damp, a.kick, a.heat = damp.data_ptr(), kick.data_ptr(), heat.data_ptr()
        a.parts, a.counter = parts, counter
        if self.terms is not None:
            self._call(self._com, a, self.terms.data_ptr())
            com = self.state.walker_sum(self.terms).contiguous()  # (kept by the allocator until the step has read it)
            a.com = com.data_ptr()
        self._call(self._run, a)

    def _call(self, fn, *args):
        if self.state.q.is_cuda:
            with torch.cuda.device(self.state.q.device):
                fn(*args, torch.cuda.current_stream().cuda_stream)
        else:
            fn(*args)

    def force_modes(self):
        """The modes of the current forces with the rounding of the steps, for a run that takes up its state again."""
        self.args.parts, self.args.counter = FORCES, 0
        self._call(self._run, self.args)

    def pre(self, step, heat):
        """``O(dt/2) B(dt/2) A(dt)`` of ``step`` (BCOCB: ``B(dt/2) C O(dt) C``)."""
        o = THERMOSTAT if self.thermostat else 0
        self._step(KICK1 | DRIFT1 | o | DRIFT2 if self.bcocb else o | KICK2 | DRIFT2, 2 * step, heat)

    def post(self, step, heat):
        """``B(dt/2) O(dt/2)`` of ``step`` (BCOCB and joined O steps: ``B(dt/2)``)."""
        if self.thermostat and not self.bcocb and not self.joined:
            self._step(KICK1 | THERMOSTAT, 2 * step + 1, heat)
        elif self.args.mp or any(name in self.kept for name in ("free", "frozen", "along")):
            self._step(KICK1, 0, heat)
        else:  # beads take their kick without a transform
            st, k = self.state, self.kept
            st.p.add_((k["force"] if "bias" not in k else k["force"] + k["bias"]) * self.args.half_dt)
