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
    if not program.meta.get("polar") or not program.ops or program.ops[-1].op != "energy":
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
        if host:  # element baselines and the energy shift belong to the local energy exactly once
            needed = {v for op in [*sequence, final] for v in op.params.values()}
            tensors = {k: program.tensors[k] for k in needed}
            key = final.params["e0"]
            tensors[key] = np.zeros_like(tensors[key])
        else:  # metadata can also name weights, e.g. for a joint embedding
            tensors = dict(program.tensors)
        return replace(program, meta=meta, ops=[*sequence, final], tensors=tensors)

    base = part(local, backbone, {k: v for k, v in program.meta.items() if k != "polar"}, False)
    stage = part(extra, tail, dict(program.meta), True)
    return base, stage, layout


class _HostStage:
    """Electrostatic energy and vector-Jacobian products at fixed backbone values, in input atom order."""

    def __init__(self, program, layout):
        from ..reference.executor import ReferenceExecutor

        import torch

        self.program = program
        self.layout = layout
        with torch.inference_mode(False):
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


class _PolarCall:
    """Bridge the element-sorted, channel-padded card layout to the unpadded host readout."""

    def __init__(self, stage, count, cells, pbc, charges, spins, fields):
        from ..polar import set_inputs

        self.stage = stage
        set_inputs(self, count, cells, pbc, charges, spins, fields)
        self.geometry = self.result = None
        self.stats = {}

    def set_system_inputs(self, count, cells, pbc, charge, spin, field):
        self.cells = cells.reshape(count, 3, 3)
        self.pbc = pbc.reshape(count, 3).astype(bool)
        self.inputs = dict(total_charge=charge, total_spin=spin, external_field=field.reshape(count, 3))
        if not np.isfinite(cells).all():
            raise ValueError("non-finite polar cell")

    def __call__(self, model, vals, derivatives):
        import time

        perm, pos, species, system = self.geometry
        n = len(perm)
        if model._node_sel is not None or n != model.g["N"]:
            raise RuntimeError("Gaudi polar calls require an unpadded atom list")
        if n == 0 or np.any(system < 0) or np.any(system >= len(self.cells)) or np.any(
                np.bincount(system, minlength=len(self.cells)) == 0):
            raise ValueError("Gaudi polar calls need a nonempty structure per system")

        # Queue the downloads together. Each value has one buffer with the blocks back to back.
        raw = {}
        for name, blocks in self.stage.layout.items():
            stored = model.bmeta[name]
            if len(blocks) != len(stored) or any(c > C or l != L for (c, l), (C, L) in zip(blocks, stored)):
                raise RuntimeError(f"unexpected layout for Gaudi polar input {name}")
            buf = model._pinned("polar:" + name, model._size(name), np.float32)
            raw[name] = model.rt.d2h_async(vals[name], buf)
        model.rt.sync()
        start = time.perf_counter()
        inv = np.empty_like(perm)
        inv[perm] = np.arange(n)
        values = {}
        for name, blocks in self.stage.layout.items():
            src = model._halo_blocks(name, raw[name])
            values[name] = [v[inv, :, :c] for v, (c, _) in zip(src, blocks)]
        self.result, seeds = self.stage.evaluate(values, pos, species, system, self.cells, self.pbc,
                                                 self.inputs, derivatives)
        elapsed = time.perf_counter() - start
        addresses = {}
        for name, grads in seeds.items():
            # The downloads have completed. Use their layout for the upload, with zero adjoints
            # for the artificial channels that pad_channels introduced.
            target = raw[name]
            target.fill(0.)
            for dest, g in zip(model._halo_blocks(name, target), grads):
                dest[:, :, :g.shape[2]] = g[perm]
            addresses[name] = model._put_async("polar_seed:" + name, target)
        total = sum(a.nbytes for a in raw.values())
        self.stats = dict(host_seconds=elapsed, download_bytes=total, upload_bytes=total if derivatives else 0)
        return addresses

    def finish(self, local):
        """The card already differentiated through the hidden states. Add the direct terms once."""
        extras = self.result
        if extras is None:
            raise RuntimeError("the Gaudi polar readout did not run")
        tensor = hasattr(local["energy"], "detach")
        if tensor:
            import torch
        for key, value in extras.items():
            if key in ("forces", "dE_dstrain", "node_energy") and key not in local:
                continue
            v = torch.from_numpy(value) if tensor else value
            local[key] = local[key] + v if key in local else v
        return local


class GaudiPolarModel:
    """Experimental MACE-POLAR evaluator on one Gaudi2, for parity and profiling (#190).

    The card runs the local network in float32. The field readouts and electrostatics run
    synchronously in float64 on the host via the PyTorch reference executor. No recorded
    plans, dispersion or domain decomposition. Requires PyTorch on the host.

    Parameters
    ----------
    program : Program or path-like
        Single-head POLAR program or its exported ``.tmace`` file.
    card : int, optional
        Gaudi2 module ID, as for :class:`~turbomace.gaudi.GaudiModel`.
    n_int : int, optional
        Number of spline intervals for the local network.
    """

    device, precision, radial = "hpu", "fp32", "spline"
    dispersion = spline_tol = None
    is_polar = takes_system_inputs = True
    is_metal = is_cuda = supports_domains = False

    def __init__(self, program, *, card=None, n_int: int = 4096):
        from .model import GaudiModel

        self.program = program if isinstance(program, Program) else Program.load(program)
        base, tail, layout = _split(self.program)
        self._stage = _HostStage(tail, layout)
        self._local = GaudiModel(base, card=card, plans=False, n_int=n_int)
        self.card = self._local.card
        self.r_max = self._local.r_max
        self.last_polar_stats = {}

    @property
    def engine(self):
        """Expose the usual element-selection and graph-preparation methods to host drivers."""
        return self._local

    def species_of(self, numbers):
        """Model element index of each atomic number."""
        return self._local.species_of(numbers)

    def release_workspace(self):
        """Release reusable card buffers, returning the number of bytes released."""
        return self._local.release_workspace()

    def memory_report(self):
        """Device buffers and their sizes, excluding host autograd storage."""
        return self._local.memory_report()

    def _evaluate(self, count, cells, pbc, charges, spins, fields, evaluate):
        if self._local._polar_call is not None:
            raise RuntimeError("a Gaudi polar evaluation is already in progress")
        self.last_polar_stats = {}
        call = _PolarCall(self._stage, count, cells, pbc, charges, spins, fields)
        self._local._polar_call = call
        try:
            out = call.finish(evaluate())
            self.last_polar_stats = call.stats
            return out
        finally:
            self._local._polar_call = None

    def compute_graph(self, g, forces: bool = True, virial: bool = True, node_energy: bool = False,
                      features=None, *, cells=None, pbc=None, atomic_numbers=None, total_charges=None,
                      total_spins=None, external_fields=None) -> dict:
        """Evaluate a prebuilt graph and per-system polar inputs, returning NumPy arrays.

        As in :meth:`turbomace.TurboMACE.compute_graph`, supply cells and periodic flags
        even for open systems. The graph uses model species indices and Cartesian shifts.
        """
        return self._evaluate(int(g.n_systems), cells, pbc, total_charges, total_spins, external_fields,
                              lambda: self._local.compute_graph(g, forces, virial, node_energy, features,
                                                               cells=cells, pbc=pbc))

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems: int,
                      version: int = -1, forces: bool = True, virial: bool = True, features=None,
                      node_energy: bool = False, *, check_geometry: bool = False, cells=None, pbc=None,
                      atomic_numbers=None, total_charges=None, total_spins=None, external_fields=None,
                      host_cells=None):
        """Evaluate CPU tensors with the polar inputs of :meth:`turbomace.TurboMACE.compute_torch`."""
        def evaluate():
            return self._local.compute_torch(positions, species, system, sender, receiver, shifts, n_systems,
                                             version, forces, virial, features, node_energy,
                                             check_geometry=check_geometry, cells=cells, pbc=pbc)

        return self._evaluate(int(n_systems), cells, pbc, total_charges, total_spins, external_fields, evaluate)

    def _compute_built(self, atoms_list, g, cells, pbcs, forces, stress, node_energy, single, features=None,
                       atom_virial=False):
        from ..embedding import features_from_atoms
        from ..model import TurboMACE
        from ..polar import system_inputs

        if atom_virial:
            raise NotImplementedError("per-atom virials are not available on the Gaudi backend")
        if self._local.node_inputs and features is None:
            features = features_from_atoms(self.program, atoms_list)
        res = self.compute_graph(g, forces, stress, node_energy, features or None, cells=cells, pbc=pbcs,
                                 **system_inputs(atoms_list, polar=True))
        return TurboMACE._finish(self, res, cells, pbcs, forces, stress, node_energy, single)

    def compute(self, atoms_list, forces: bool = True, stress: bool = True, node_energy: bool = False,
                max_atoms=None, response: bool = False) -> dict:
        """Evaluate an ASE structure or a batch, reading charge, spin and field from ``atoms.info``.

        Returns the polar outputs of :meth:`turbomace.TurboMACE.compute`. Like GaudiModel,
        the whole batch is evaluated together regardless of ``max_atoms``.
        """
        from ..model import _atoms_sequence
        from ..neighbors import build_graph

        atoms_list, single = _atoms_sequence(atoms_list)
        if response:
            from ..response import compute_with_response

            return compute_with_response(self, atoms_list, single, forces=forces, stress=stress,
                                         node_energy=node_energy, max_atoms=max_atoms)
        g, cells, pbcs = build_graph(atoms_list, self.r_max, self.species_of)
        return self._compute_built(atoms_list, g, cells, pbcs, forces, stress, node_energy, single)
