"""Replica exchange for :class:`turbomace.md.MD`.

``MD(model, ensemble=NVT(Langevin())).run(replicas, temperature=ladder, exchange=ReplicaExchange(interval=100))`` runs
copies of a structure at a ladder of temperatures in one batch (one engine call per step for all of them) and every
``interval`` steps tries to swap the temperatures of neighbours on the ladder.

Written from Y. Sugita and Y. Okamoto, Chem. Phys. Lett. 314, 141 (1999) (replica-exchange molecular dynamics) and
T. Okabe, M. Kawata, Y. Okamoto and M. Mikami, Chem. Phys. Lett. 335, 435 (2001) (the isobaric-isothermal ensemble):

* An attempt takes two replicas ``i`` and ``j`` at neighbouring temperatures of the ladder (inverse temperatures
  ``b_i = 1/kT_i``, ``b_j``) with potential energies ``U_i``, ``U_j`` (and, under NpT at pressure ``P``, volumes
  ``V_i``, ``V_j``) and exchanges their temperatures with probability ``min(1, exp(D))``,

      D = (b_i - b_j) (U_i - U_j + P (V_i - V_j)),

  which keeps the product of the replicas' canonical (isothermal-isobaric) distributions invariant.
* On acceptance the velocities of each replica are scaled by ``sqrt(T_new / T_old)``, so the momenta are distributed
  at the new temperature and the kinetic energies drop out of ``D``; the thermostat's per-system state (a Nose-Hoover
  chain, for example) moves with the temperature.
* Attempts alternate between the pairs ``(0, 1), (2, 3), ...`` and ``(1, 2), (3, 4), ...`` of the ladder (ranks by
  temperature), so every attempt's pairs are disjoint and run at once.
* **Exchange balance.** If the two replicas are at equilibrium at their own temperatures, swapping them maps ``D`` to
  ``-D`` and multiplies their joint weight by ``exp(D)``, so ``p(-D) = exp(D) p(D)`` over the attempts of a pair and

      E[exp(D) 1(D < 0)] = P(D > 0):

  the acceptance probabilities of the uphill attempts sum to the number of downhill ones, with no reference value.
  A wrong rule breaks it (a wrong ``beta``, a missing ``P dV`` term, velocities not rescaled). The exchanger keeps
  both sums per ladder pair, and block sums of their difference for its error; ``MDResult.exchange`` reports them
  with a z-score and a :class:`~turbomace.TurboMACEWarning` flags a pair beyond ``|z| > 6``.

In the driver the exchange is a component of the step (:class:`_Exchanger`) acting at ``POST_STEP`` after the
thermostat and before a barostat, where the positions and volume are those at which the step's energy was evaluated.
The decision is device work only (no host sync): its uniform random number is a counter-based hash of
``(seed, step, group, ladder pair)``, so a group gives the same decisions in any batch and on any device. The current
temperature of every structure is component state, so speculative chunks that undo steps (``TM_MD_SYNC``) and
requeued batches restore it with the rest of the state; :class:`_ExchangeTargets` writes it into ``state.kt`` at the
start of every step.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

from .._hashrng import KEY_MUL, OFFSET, STEP_MUL, STREAM_MUL, fold_step, rounds, unit
from .._validation import count
from .._warn import TurboMACEWarning
from .component import Component, Stage

__all__ = ["ReplicaExchange"]

_STEP_MUL = STEP_MUL
_STREAM_BASE = 1 << 23  # the exchange draws (far from the thermostats', barostats' and Monte-Carlo streams)
BALANCE_BLOCKS = 32  # block sums of the exchange balance per ladder pair (lengths double when they are all full)
BALANCE_WARN_Z = 6.0  # |z| above which the summary warns, once a pair has BALANCE_MIN_ATTEMPTS and 16 whole blocks
BALANCE_MIN_ATTEMPTS = 100


def exchange_stream(seed: int) -> int:
    return _STREAM_BASE + int(seed)


def hash_uniform(keys, step: int, stream: int):
    """Uniforms in ``(0, 1)`` from a counter-based hash of ``(keys, step, stream)`` (int64 ``keys``)."""
    x = (keys.to(torch.int64) * _STEP_MUL + fold_step(int(step))) * KEY_MUL + int(stream) * STREAM_MUL + OFFSET
    return unit(rounds(x), torch.float64)


def metropolis(delta, u):
    """The exchange decisions ``u < min(1, exp(D))`` (``False`` for a non-finite ``D``), also of
    :mod:`turbomace.pimd`'s exchange."""
    return torch.isfinite(delta) & (u < torch.exp(torch.clamp(delta, max=0.0)))


def balance_rows(n: int, device=None):
    """``n`` empty exchange-balance rows ``[n, 4 + BALANCE_BLOCKS]`` (float64): the attempts with ``D > 0``
    (downhill), the sum of ``exp(D)`` over ``D < 0`` (uphill), the attempts with a finite ``D``, the block length, and
    the block sums of ``1(D > 0) - exp(D) 1(D < 0)`` over consecutive runs of block-length counted attempts (when all
    are full, neighbouring blocks merge and the length doubles). One tensor, so a driver that handles its state
    tensors every step handles one."""
    rows = torch.zeros((n, 4 + BALANCE_BLOCKS), dtype=torch.float64, device=device)
    rows[:, 3] = 1.0
    return rows


def balance_add(rows, home, delta):
    """``rows`` (:func:`balance_rows`) with the attempts' ``D`` added to the rows ``home`` of their pairs: device
    work, no host sync. A non-finite ``D`` (rejected by the decision) is not counted."""
    S, width = rows.shape
    ok = torch.isfinite(delta)
    d = torch.where(ok, delta, torch.zeros_like(delta))
    down = (d > 0).to(rows.dtype)
    up = torch.where(d < 0, torch.exp(torch.clamp(d, max=0.0)), torch.zeros_like(d)).to(rows.dtype)
    sel = rows[home]
    slot = torch.div(sel[:, 2], sel[:, 3], rounding_mode="floor").long()  # < BALANCE_BLOCKS: merged when full
    base = home * width
    index = torch.cat([base, base + 1, base + 2, base + 4 + slot])
    b = rows.reshape(-1).index_add(0, index, torch.cat([down, up, ok.to(rows.dtype), down - up])).view(S, width)
    length, blocks = b[:, 3:4], b[:, 4:]
    full = b[:, 2:3] >= BALANCE_BLOCKS * length
    half = blocks.view(S, BALANCE_BLOCKS // 2, 2).sum(-1)
    merged = torch.cat([half, torch.zeros_like(half)], 1)
    return torch.cat([b[:, :3], torch.where(full, 2.0 * length, length), torch.where(full, merged, blocks)], 1)


def balance_z(blocks, block_len, counted, total):
    """z-score of the exchange balance ``total`` (the sum of ``1(D > 0) - exp(D) 1(D < 0)`` over ``counted``
    attempts) from the spread of its whole blocks of ``block_len`` attempts; ``nan`` with fewer than two whole
    blocks. ``(z, number of whole blocks)``."""
    whole = int(counted // block_len)
    if whole < 2:
        return math.nan, whole
    var = float(np.var(np.asarray(blocks[:whole], dtype=np.float64), ddof=1)) * counted / block_len
    if var > 0:
        return total / math.sqrt(var), whole
    return (0.0 if total == 0 else math.copysign(math.inf, total)), whole


def balance_summary(row, where: str = "", warn: bool = True):
    """``(downhill, uphill acceptance, z)`` of one exchange-balance row (host array); warns as
    :class:`~turbomace.TurboMACEWarning` (naming ``where``) when ``|z| > BALANCE_WARN_Z`` after
    ``BALANCE_MIN_ATTEMPTS`` attempts and half the blocks whole."""
    b = np.asarray(row, dtype=np.float64)
    down, up, counted, length = int(round(b[0])), float(b[1]), b[2], b[3]
    z, whole = balance_z(b[4:], length, counted, down - up)
    if warn and counted >= BALANCE_MIN_ATTEMPTS and whole >= BALANCE_BLOCKS // 2 and abs(z) > BALANCE_WARN_Z:
        import warnings

        warnings.warn(f"replica exchange {where}: {down} downhill attempts but the uphill attempts' acceptances sum "
                      f"to {up:.6g} (z = {z:.3g} over {int(counted)} attempts); the replicas are not at equilibrium "
                      "at their temperatures, or the exchange rule is not the ensemble's", TurboMACEWarning,
                      stacklevel=3)
    return down, up, z


class ReplicaExchange:
    """Temperature replica exchange between structures of one :meth:`turbomace.md.MD.run` call.

    Pass it as ``run(..., exchange=ReplicaExchange(...))``. Each group's ladder is its members' ``temperature``
    values; members start at their own temperature and move along the ladder as swaps are accepted. The log's
    ``target_temperature`` of each structure records the temperature it holds (the replica-to-temperature map), and
    ``MDResult.exchange`` the attempts and acceptances per ladder pair, with the exchange balance (module docstring):
    the number of downhill attempts against the summed acceptance of the uphill ones, and its z-score.

    Parameters
    ----------
    interval : int
        Steps between exchange attempts (default 100). Attempt ``a`` (at step ``a * interval``) tries the pairs of
        neighbouring temperatures ``(0, 1), (2, 3), ...`` when ``a`` is odd and ``(1, 2), (3, 4), ...`` when even.
    groups : sequence of sequences of int, optional
        Replica groups as indices into the structures of the call; exchanges happen within a group. Every member of
        a group must have the same atoms (atomic numbers in the same order). Structures in no group run as usual.
        Default: all structures form one group.
    """

    def __init__(self, interval: int = 100, groups: Optional[Sequence[Sequence[int]]] = None):
        self.interval = count("interval", interval, types=(int, np.integer))
        if groups is not None:
            out, seen = [], set()
            for g in groups:
                try:
                    members = [int(k) for k in g]
                except TypeError:
                    raise ValueError("groups must be a sequence of sequences of structure indices") from None
                if any(not isinstance(k, (int, np.integer)) or isinstance(k, bool) for k in g):
                    raise ValueError("groups must hold integer structure indices")
                if len(members) < 2:
                    raise ValueError(f"a replica group needs at least two structures, got {members}")
                if min(members) < 0:
                    raise ValueError("structure indices in groups must be non-negative")
                if seen.intersection(members) or len(set(members)) != len(members):
                    raise ValueError("a structure may belong to one replica group only, once")
                seen.update(members)
                out.append(tuple(members))
            groups = tuple(out)
        self.groups = groups

    def __repr__(self):
        return f"ReplicaExchange(interval={self.interval}, groups={None if self.groups is None else list(map(list, self.groups))})"

    def _groups_of(self, n: int):
        groups = self.groups if self.groups is not None else (tuple(range(n)),)
        for g in groups:
            if max(g) >= n:
                raise ValueError(f"replica group {list(g)} refers to structure {max(g)}, but the call has {n}")
        return groups

    def _subset(self, idx: Sequence[int], n: int):
        """The exchange restricted to the structures ``idx`` of ``n`` (renumbered by their place in ``idx``), or
        ``None`` when no group is among them; every group must lie entirely inside or outside ``idx``
        (``turbomace.MultiGPU`` splits the structures by group)."""
        pos = {int(i): k for k, i in enumerate(idx)}
        groups = []
        for g in self._groups_of(n):
            inside = [k in pos for k in g]
            if any(inside) and not all(inside):
                raise ValueError("a replica group was split across devices")
            if all(inside):
                groups.append([pos[k] for k in g])
        return ReplicaExchange(self.interval, groups) if groups else None

    def _units(self, n: int):
        """Indices of the ``n`` structures as units that must stay together (groups, then single structures)."""
        groups = self._groups_of(n)
        grouped = {k for g in groups for k in g}
        return [list(g) for g in groups] + [[k] for k in range(n) if k not in grouped]

    def plan(self, structures, sched, ids, ensemble):
        """Validate the call and return ``{index: (group number, group key, position)}`` for the grouped structures.

        ``sched`` are the per-structure ``(start, end, hold, length)`` targets (K) of
        :func:`turbomace.md.schedule.resolve`, ``ids`` the structure ids."""
        n = len(structures)
        groups = self._groups_of(n)
        if any(s[0] != s[1] for s in sched):
            raise ValueError("replica exchange needs constant target temperatures (no Ramp)")
        thermostat = getattr(ensemble, "thermostat", None)
        if thermostat is None:
            raise ValueError(f"replica exchange needs a thermostat; {ensemble!r} has none (use NVT or NPT)")
        if any(tag == "atom" for tag in thermostat.state_tags.values()):
            raise NotImplementedError(f"replica exchange with {thermostat!r} (per-atom thermostat state) is not "
                                      "implemented")
        barostat = getattr(ensemble, "barostat", None)
        if barostat is not None and (getattr(barostat, "evaluates", False)
                                     or any(tag != "step" for tag in barostat.state_tags.values())):
            raise NotImplementedError(
                f"replica exchange with {barostat!r} is not implemented: the barostat's own state (cell momentum, "
                "piston, adaptive step) would need its own rule at a swap; use CRescale or BerendsenBarostat")
        if barostat is not None and getattr(barostat, "inner", False):
            raise NotImplementedError(f"replica exchange with {barostat!r} is not implemented")
        members = {}
        for gnum, g in enumerate(groups):
            ref = np.asarray(structures[g[0]].numbers)
            for pos, k in enumerate(g):
                if not np.array_equal(np.asarray(structures[k].numbers), ref):
                    raise ValueError(f"replica group {list(g)}: structure {k} does not have the atoms of structure "
                                     f"{g[0]} (replicas need the same atomic numbers in the same order)")
                t = sched[k][0]
                if not (math.isfinite(t) and t > 0):
                    raise ValueError(f"replica group {list(g)}: structure {k} has temperature {t}; replica exchange "
                                     "needs positive temperatures")
                members[k] = (gnum, int(ids[g[0]]), pos)
        return members

    def component(self, members, ids, ensemble):
        """The step component for the members of :meth:`plan` (``ids``: the structure ids of the call)."""
        from ase import units

        barostat = getattr(ensemble, "barostat", None)
        pressure = None if barostat is None else float(barostat.pressure) * units.GPa  # GPa -> eV/A^3
        by_sid = {int(ids[k]): v for k, v in members.items()}
        return _Exchanger(self.interval, by_sid, pressure, ensemble.thermostat)


class _Exchanger(Component):
    """The exchange as a step component (internal; built by :meth:`turbomace.md.MD.run`).

    ``members``: ``{structure id: (group number, group key, position in the group)}``; ``pressure`` in eV/A^3 for the
    ``P dV`` term under NpT, else ``None``. State per system: ``kt`` (the temperature it holds, eV), and for ladder
    pair ``m`` of its group, kept on the group's ``m``-th member in the batch: ``attempts`` and ``accepted``, and
    ``balance``, the pair's exchange-balance row (:func:`balance_rows`)."""

    kind = "exchange"
    stages = (Stage.POST_STEP,)
    params = ("interval",)
    state_tags = {"kt": "sys", "attempts": "sys", "accepted": "sys", "balance": "sys"}

    def __init__(self, interval, members, pressure=None, thermostat=None):
        self.interval = int(interval)
        self.members = dict(members)
        self.pressure = pressure
        self.thermostat = thermostat

    def init_state(self, st):
        z = torch.zeros_like(st.kt)
        return {"kt": st.kt.clone(), "attempts": z.clone(), "accepted": z.clone(),
                "balance": balance_rows(len(z), z.device)}

    @staticmethod
    def _accept(delta, u):
        """The Metropolis decision of each pair (:func:`metropolis`)."""
        return metropolis(delta, u)

    @staticmethod
    def _rescale(st, kt_new, kt):
        """Momenta at the new temperature: velocities scaled by ``sqrt(T_new / T_old)``."""
        st.vel.mul_(torch.sqrt(kt_new / kt)[st.system][:, None])

    def table(self, st):
        """The batch's groups (built on the host from the batch's structure ids, once per batch)."""
        dev = st.kt.device
        by_group = {}
        for row, it in enumerate(st.items):
            m = self.members.get(it.sid)
            if m is not None:
                by_group.setdefault(m[0], []).append((m[2], row, m[1]))
        groups = [sorted(v) for _, v in sorted(by_group.items()) if len(v) >= 2]
        if not groups:
            return None
        width = max(len(g) for g in groups)
        rows = np.full((len(groups), width), st.S, dtype=np.int64)  # padding: an extra row of infinite kt
        for q, g in enumerate(groups):
            rows[q, :len(g)] = [r for _, r, _ in g]
        pairs = []
        for parity in (0, 1):
            gq, mq, key = [], [], []
            for q, g in enumerate(groups):
                for m in range(parity, len(g) - 1, 2):
                    gq.append(q)
                    mq.append(m)
                    key.append((g[0][2] << 32) + m)
            t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.int64), device=dev)  # noqa: E731
            pairs.append((t(gq), t(mq), t(key)) if gq else None)
        return {"rows": torch.as_tensor(rows, device=dev), "pairs": pairs}

    def apply(self, st, stage):
        n = int(st.nstep)
        if n % self.interval:
            return
        tab = st.cached(("replica_exchange", id(self)), lambda: self.table(st))
        if tab is None:
            return
        attempt = n // self.interval
        pairs = tab["pairs"][(attempt - 1) % 2]
        if pairs is None:
            return
        gq, mq, keys = pairs
        cs = st.cstate
        kt = cs["kt"]
        f64 = torch.float64
        rows = tab["rows"]
        kt_ext = torch.cat([kt, torch.full((1,), math.inf, dtype=f64, device=kt.device)])
        order = torch.argsort(kt_ext[rows], dim=1, stable=True)
        ranked = rows.gather(1, order)  # each group's rows by the temperature they hold
        i, j = ranked[gq, mq], ranked[gq, mq + 1]
        bias = getattr(self, "plumed", None)  # parallel-tempering metadynamics: each bias stays at its temperature
        energy = st.energy if bias is None else st.energy - st.bias_energy
        du = energy[i] - energy[j]
        if self.pressure is not None:
            du = du + self.pressure * (st.volume[i] - st.volume[j])
        delta = (1.0 / kt[i] - 1.0 / kt[j]) * du
        if bias is not None:  # + b_i (V_i(x_i) - V_i(x_j)) + b_j (V_j(x_j) - V_j(x_i)), V_k the bias of k's temperature
            pairs_h = list(zip(i.tolist(), j.tolist()))
            v_ij, v_ji = bias.cross(st, pairs_h, n)
            bi = st.bias_energy
            delta = delta + (bi[i] - v_ij) / kt[i] + (bi[j] - v_ji) / kt[j]
        u = hash_uniform(keys, n, exchange_stream(st.seed))
        acc = self._accept(delta, u)
        if bias is not None:
            bias.swap([pr for pr, a in zip(pairs_h, acc.tolist()) if a])
        perm = torch.arange(st.S, device=kt.device)
        perm = perm.index_put((i,), torch.where(acc, j, i)).index_put((j,), torch.where(acc, i, j))
        kt_new = kt[perm]
        self._rescale(st, kt_new, kt)
        if self.thermostat is not None:  # the thermostat's per-system state moves with the temperature
            ts = st.comp_state[0]  # the thermostat is the ensemble's first component (with_exchange)
            for name, tag in self.thermostat.state_tags.items():
                if tag == "sys":
                    ts[name].copy_(ts[name][perm])
        home = rows[gq, mq]
        cs["attempts"] = cs["attempts"].index_add(0, home, torch.ones_like(delta))
        cs["accepted"] = cs["accepted"].index_add(0, home, acc.to(f64))
        cs["balance"] = balance_add(cs["balance"], home, delta)
        cs["kt"] = kt_new
        st.kt.copy_(kt_new)


class _ExchangeTargets:
    """Installed as the batch's ``kt_schedule``: every step starts with ``state.kt`` set to the temperatures the
    exchanger's state holds (after an undone speculative chunk or a requeue they are the restored ones), and
    ``kt_cached`` values (Langevin's noise amplitude, a chain's masses) are made again from them."""

    def __init__(self, index):
        self.index = index

    def apply(self, st):
        st.kt.copy_(st.comp_state[self.index]["kt"])


def with_exchange(ensemble, exchanger):
    """``ensemble`` with ``exchanger`` acting after the thermostat and before the barostat; the exchanger's index."""
    from .ensembles import Ensemble

    class _WithExchange(Ensemble):
        thermostat = ensemble.thermostat
        barostat = ensemble.barostat

        @property
        def components(self):
            return [c for c in (self.thermostat, exchanger, self.barostat) if c is not None]

        def check_structure(self, index, pbc):
            ensemble.check_structure(index, pbc)

        def to_dict(self):
            return ensemble.to_dict()

        def __repr__(self):
            return f"{ensemble!r} + {exchanger!r}"

    out = _WithExchange()
    return out, out.components.index(exchanger)


def summary(items, members, comp_index, groups, temps):
    """``MDResult.exchange`` of every grouped structure: ``{index: dict}``. Warns for a ladder pair whose exchange
    balance is off by more than ``BALANCE_WARN_Z`` standard errors."""
    by_group = {}
    for it in items:
        m = members.get(it.index)
        if m is not None:
            by_group.setdefault(m[0], []).append((m[2], it))
    out = {}
    for gnum, lst in by_group.items():
        lst.sort(key=lambda p: p[0])
        g = groups[gnum]
        R = len(g)
        att, acc = np.zeros(R - 1, dtype=np.int64), np.zeros(R - 1, dtype=np.int64)
        down, up, z = np.zeros(R - 1, dtype=np.int64), np.zeros(R - 1), np.full(R - 1, np.nan)
        for pos, it in lst:
            if it.comp_state is not None and pos < R - 1:
                st = it.comp_state[comp_index]
                att[pos] = int(round(float(np.asarray(st["attempts"]))))
                acc[pos] = int(round(float(np.asarray(st["accepted"]))))
                down[pos], up[pos], z[pos] = balance_summary(st["balance"], f"group {gnum}, ladder pair {pos}")
        ladder = np.sort(np.asarray([temps[k] for k in g], dtype=np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(att > 0, acc / np.maximum(att, 1), np.nan)
        info = {"group": gnum, "members": list(g), "temperatures": ladder, "attempts": att, "accepted": acc,
                "acceptance": rate, "downhill": down, "uphill_acceptance": up, "balance_z": z}
        for _, it in lst:
            out[it.index] = info
    return out
