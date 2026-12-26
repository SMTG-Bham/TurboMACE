"""MACE-POLAR split at the local hidden states, with a differentiable float64 host stage (#190)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..program import Program


def _ancestors(ops, targets):
    """Value names needed to compute the targets, including the targets themselves."""
    needed = set(targets)
    for op in reversed(ops):
        if op.output in needed:
            needed.update(op.inputs)
    return needed


def _split(program: Program):
    """Keep the local energy and its ancestors on the card. Move the other readouts to the host.

    The first Fukui normalisation is too late a cut. Real POLAR exports also use the last hidden
    state in the local electron energy. Sharing the hidden states avoids sending both their
    projections and the original rows, and keeps small, irregular multipole blocks off the card.
    """
    if not program.meta.get("polar") or program.ops[-1].op != "energy":
        raise ValueError("expected a MACE-POLAR program ending in a scalar energy")
    ops, energy = program.ops[:-1], program.ops[-1]
    if "n_heads" in energy.attrs:
        raise NotImplementedError("export a single head for the Gaudi polar split")
    polar = set()
    for op in ops:
        if op.op in ("fukui", "lr_feat", "lr_energy") or polar.intersection(op.inputs):
            polar.add(op.output)
    local = [v for v in energy.inputs if v not in polar]
    extra = [v for v in energy.inputs if v in polar]
    if not local or not extra:
        raise ValueError("expected both local and electrostatic energy terms")
    n_scaled = energy.attrs.get("n_scaled", len(energy.inputs))
    scaled = energy.inputs[:n_scaled]
    on_card = _ancestors(ops, local)
    on_host = _ancestors(ops, extra)
    backbone = [op for op in ops if op.output in on_card]
    tail = [op for op in ops if op.output in on_host and op.output not in on_card]
    allowed = {"fukui", "lr_feat", "lr_energy", "add", "linear", "embed", "dot_uvu", "scale_uvu",
               "node_mlp", "act", "gate"}
    unsupported = {o.op for o in tail} - allowed
    if unsupported:
        raise NotImplementedError(f"unsupported Gaudi polar readout ops: {sorted(unsupported)}")
    required = {x for o in tail for x in o.inputs}
    layout = {}
    for op in backbone:
        name = op.output
        if name not in required:
            continue
        ir = op.attrs.get("irreps_out") or next((o.attrs["irreps_in"] for o in tail
                                                 if o.op == "linear" and o.inputs[0] == name), None)
        if not ir:
            raise NotImplementedError(f"cannot determine the polar interface layout for {name}")
        layout[name] = [(int(c), int(l)) for c, l, _ in ir]
    if not layout:
        raise ValueError("polar stage reads no local node values")

    def part(terms, sequence, meta, host):
        attrs = dict(energy.attrs, n_scaled=sum(name in polar if host else name not in polar for name in scaled))
        if host:
            attrs["shift"] = 0.
        final = replace(energy, inputs=terms, attrs=attrs)
        needed = {v for op in [*sequence, final] for v in op.params.values()}
        tensors = {k: program.tensors[k] for k in needed}
        if host:  # element baselines and the energy shift belong to the local energy exactly once
            key = final.params["e0"]
            tensors[key] = np.zeros_like(tensors[key])
        return Program(meta, [*sequence, final], tensors)

    base = part(local, backbone, {k: v for k, v in program.meta.items() if k != "polar"}, False)
    stage = part(extra, tail, dict(program.meta), True)
    return base, stage, layout


class _HostStage:
    """Electrostatic energy and vector-Jacobian products at fixed backbone values, in input atom order."""

    def __init__(self, program, layout):
        from ..reference.executor import ReferenceExecutor

        self.program = program
        self.layout = layout
        self.consts = ReferenceExecutor(program).consts

    def evaluate(self, values, positions, species, system, cells, pbc, inputs, derivatives):
        import torch

        # MD and calculators can enter through inference_mode. Only the stage needs autograd.
        with torch.inference_mode(False), torch.set_grad_enabled(derivatives):
            return self._evaluate(values, positions, species, system, cells, pbc, inputs, derivatives)

    def _evaluate(self, values, positions, species, system, cells, pbc, inputs, derivatives):
        import torch

        from ..model import _DIPOLE_COLS, _system_sums
        from ..reference.executor import ReferenceExecutor, _long_range_systems

        n, count = len(positions), len(cells)
        system = np.asarray(system, np.int64)
        batch = torch.as_tensor(system)
        sp = torch.as_tensor(species, dtype=torch.long)
        pos = torch.tensor(positions, dtype=torch.float64, requires_grad=derivatives)
        cell = torch.as_tensor(cells, dtype=torch.float64)
        eps = torch.zeros(count, 3, 3, dtype=torch.float64, requires_grad=derivatives)
        sym = .5 * (eps + eps.transpose(1, 2))
        strained = cell + cell @ sym
        p = pos + torch.einsum("ni,nij->nj", pos, sym[batch])
        systems = _long_range_systems(self.program, positions, cell, strained, batch, sym, count, pbc, **inputs)
        ex = ReferenceExecutor(self.program, systems=systems, consts=self.consts, node_energy=True)
        nodes = {"pos": p, "r": pos.new_empty(0)}  # energy reads r's dtype
        leaves = []
        for name, blocks in self.layout.items():
            rows = values[name]
            if [x.shape for x in rows] != [(n, 2 * l + 1, c) for c, l in blocks]:
                raise ValueError(f"wrong polar interface block shape for {name}")
            nodes[name] = [torch.tensor(x, dtype=torch.float64, requires_grad=derivatives) for x in rows]
            leaves.extend(nodes[name])
        for op in self.program.ops:
            nodes[op.output] = getattr(ex, "op_" + op.op)(op, nodes, species=sp, batch=batch, n_systems=count, N=n)

        def read(name):
            return np.concatenate([a.detach().numpy().reshape(n, -1) for a in nodes[name]], axis=1)

        meta = self.program.meta["polar"]
        rho = read(meta["rho"])
        q = rho[:, 0].copy()
        d = rho[:, _DIPOLE_COLS].copy() if rho.shape[1] >= 4 else np.zeros((n, 3))
        out = dict(energy=nodes["E"].detach().numpy(), node_energy=ex.aux["node_energy"].detach().numpy(),
                   charges=q, dipoles=d, dipole=_system_sums(d + q[:, None] * positions, system, count))
        if meta.get("charges"):
            density = read(meta["charges"]).reshape(n, 2, -1)
            out.update(spin_charge_density=density, spins=density[:, 0, 0] - density[:, 1, 0])
        seeds = {}
        if derivatives:
            grads = torch.autograd.grad(nodes["E"].sum(), [pos, eps, *leaves], allow_unused=True)
            gp, ge, *rest = [g.numpy() if g is not None else np.zeros(tuple(x.shape))
                             for x, g in zip([pos, eps, *leaves], grads)]
            out.update(forces=-gp, dE_dstrain=ge)
            i = 0
            for name, blocks in self.layout.items():
                seeds[name] = rest[i:i + len(blocks)]
                i += len(blocks)
        return out, seeds
