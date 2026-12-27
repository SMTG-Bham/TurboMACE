"""Measure the open-boundary dipole offset error without changing any exported model (#386).

Compare released finite offsets, smaller offsets, and the analytic zero-offset limit
of the same regularised real-space kernel. This is a CPU fp64 reference experiment.
It does not define a replacement for the electrostatics used to train a checkpoint.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from turbomace.reference.executor import ReferenceExecutor


def _potential(pos, q, tau, constant):
    """Potential and receiver gradient from all *other* sites.

    For x = r_i - r_j, the source contributes q_j K(x) - p_j . grad K(x).
    Differentiating with respect to the receiver gives q_j grad K - Hessian(K) p_j.
    The radial derivatives below include the regulariser in K, also for dipoles.
    """
    x = pos[:, None, :] - pos[None, :, :]
    off = ~torch.eye(len(x), device=x.device, dtype=torch.bool)
    # Exclude the diagonal *before* taking derivatives of the norm. Self terms
    # are handled by the existing executor separately.
    r2 = x.square().sum(-1).masked_fill(~off, 1.)
    if (r2 == 0).any():
        raise ValueError("the point dipole limit requires distinct atomic positions")
    r = r2.sqrt()
    u = x / r[..., None]
    a = .5 / tau
    den = r + 1.e-6
    k = torch.erf(a * r) / den
    df = (2 * a / math.sqrt(math.pi)) * torch.exp(-(a * r).square())
    dk = (df - k) / den
    ddk = (-2 * a**2 * r * df - 2 * dk) / den
    z = q[:, 0]
    scalar = k * z
    vector = (dk * z)[..., None] * u
    if q.shape[1] == 4:
        p = q[:, [3, 1, 2]]  # stored as y, z, x
        radial = (p * u).sum(-1)
        scalar = scalar - dk * radial
        vector = vector - ((ddk - dk/r) * radial)[..., None] * u - (dk/r)[..., None] * p
    elif q.shape[1] != 1:
        raise ValueError("only charge and dipole sources are supported")
    factor = off.to(pos) * (constant / (4 * math.pi))
    return (factor * scalar).sum(1), (factor[..., None] * vector).sum(1)


class _Limit(ReferenceExecutor):
    """Separate the effect of the two stencils while retaining the rest of the trained program."""

    def __init__(self, *args, feature_scale=0., energy_scale=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.feature_scale = feature_scale
        self.energy_scale = energy_scale

    def _rs_features(self, a, ps, q):
        if self.feature_scale:
            # The exported vector coefficient contains the inverse receiver step.
            scaled = dict(a, rs_feat_offset=a["rs_feat_offset"] * self.feature_scale,
                          rs_l1=[v / self.feature_scale for v in a["rs_l1"]])
            return super()._rs_features(scaled, ps, q)
        scalar, vector = zip(*[_potential(ps, q, tau, a["field_constant"]) for tau in a["rs_tau"]])
        f = torch.stack(scalar, 1) * ps.new_tensor(a["rs_l0"])
        if a["field_l"]:
            scale = ps.new_tensor(a["rs_l1"]) * a["rs_feat_offset"]
            v = torch.stack(vector, 1)[:, :, [1, 2, 0]] * scale[None, :, None]
            f = torch.cat([f, v.flatten(1)], dim=1)
        return f

    def _rs_energy(self, a, ps, q):
        if self.energy_scale:
            return super()._rs_energy(dict(a, rs_energy_offset=a["rs_energy_offset"] * self.energy_scale), ps, q)
        scalar, vector = _potential(ps, q, a["density_width"], a["field_constant"])
        value = q[:, 0] * scalar
        if a["multipoles_l"]:
            value = value + (q[:, [3, 1, 2]] * vector).sum(1)
        return .5 * value


def _inputs(program, structures):
    from turbomace.neighbors import build_graph
    from turbomace.polar import inputs_from_atoms

    if not structures or any(not len(at) or at.pbc.any() for at in structures):
        raise ValueError("use nonempty, isolated structures")
    for op in program.ops:
        if op.op in ("lr_feat", "lr_energy"):
            if op.attrs["mode"] not in ("auto", "realspace"):
                raise ValueError("the checkpoint must use real-space open boundaries")
            if op.attrs["multipoles_l"] > 1 or op.attrs.get("field_l", 0) > 1:
                raise ValueError("the rotation study covers only charges and dipoles")
    if not {"lr_feat", "lr_energy"} <= {op.op for op in program.ops}:
        raise ValueError("expected a polar checkpoint with field features and energy")
    numbers = {int(z): i for i, z in enumerate(program.meta["atomic_numbers"])}
    missing = {int(z) for at in structures for z in at.numbers} - numbers.keys()
    if missing:
        raise ValueError(f"the checkpoint lacks atomic numbers {sorted(missing)}")
    graph, _, _ = build_graph(structures, program.meta["r_max"],
                              lambda zs: np.array([numbers[z] for z in zs], dtype=np.int32))
    values = inputs_from_atoms(structures)
    systems = dict(pbc=np.zeros((len(structures), 3), dtype=bool), field=values["external_field"],
                   charge=values["total_charge"], spin=values["total_spin"])
    return systems, (torch.as_tensor(graph.positions, dtype=torch.float64), torch.as_tensor(graph.species).long(),
                     torch.as_tensor(np.stack([graph.sender, graph.receiver])).long(),
                     torch.as_tensor(graph.shifts, dtype=torch.float64), torch.as_tensor(graph.system).long(),
                     len(structures))


def _predict(ex, data):
    pos = data[0].detach().requires_grad_()
    energy = ex.energy(pos, *data[1:])
    gradient, = torch.autograd.grad(energy.sum(), pos)
    return energy.detach().numpy(), -gradient.numpy()


def _rotation(axis, angle):
    x, y, z = np.array(axis) / np.linalg.norm(axis)
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    t = math.radians(angle)
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


def molecules():
    from ase.build import molecule

    water = molecule("H2O")
    water.rattle(.02, seed=4)
    ethanol = molecule("CH3CH2OH")
    ethanol.rattle(.05, seed=2)
    ethanol.info.update(charge=1, spin=2)
    return {"SO2": molecule("SO2"), "H2O": water, "C2H5OH+": ethanol}


def _batches(items, budget):
    """Keep complete molecules together, even when one exceeds the batch budget."""
    batch, size = [], 0
    for atoms in items:
        if batch and size + len(atoms) > budget:
            yield batch
            batch, size = [], 0
        batch.append(atoms)
        size += len(atoms)
    if batch:
        yield batch


def run(program, structures, fractions=(.5, .25, .125), batch_atoms=12):
    """Rotate the structures and compare to the released reference and the analytic limit."""
    from turbomace import load

    if len(set(fractions)) != len(fractions) or not all(0 < x < 1 for x in fractions):
        raise ValueError("offset fractions must be distinct and between zero and one")
    if batch_atoms < 1 or not structures:
        raise ValueError("expected a positive atom budget and at least one structure")
    rotations = np.array([np.eye(3), _rotation((0, 0, 1), 157.), _rotation((1, 1, 1), 157.),
                          _rotation((1, -2, .5), 63.), _rotation((.3, 1, -.7), 241.)])
    items = []
    for at in structures.values():
        for rotation in rotations:
            copy = at.copy()
            copy.positions = at.positions @ rotation.T
            if "external_field" in copy.info:
                copy.info["external_field"] = rotation @ np.asarray(at.info["external_field"])
            items.append(copy)
    # Large checkpoints can use many GiB per backward pass. Share the constants
    # but release each computation graph before starting the next batch.
    batches = [_inputs(program, group) for group in _batches(items, batch_atoms)]
    consts = ReferenceExecutor(program).consts

    def predict(executor, **kwargs):
        outputs = [_predict(executor(program, systems=systems, consts=consts, **kwargs), data)
                   for systems, data in batches]
        return tuple(np.concatenate(parts) for parts in zip(*outputs))

    released = predict(ReferenceExecutor)
    native = load(program, device="cpu", precision="fp64", radial="exact").compute(items)
    residual = {name: float(np.max(np.abs(native[name] - value)))
                for name, value in zip(("energy", "forces"), released)}
    if not residual["energy"] <= 1.e-8 or not residual["forces"] <= 1.e-8:
        raise ValueError(f"released fp64 control disagrees with the native engine {residual}")

    def experiment(feature, energy):
        return predict(_Limit, feature_scale=feature, energy_scale=energy)

    limit = experiment(0., 0.)
    rows = []

    def record(name, feature, energy, result):
        start = 0
        for i, (label, at) in enumerate(structures.items()):
            n = len(rotations)
            atoms = slice(start, start + n * len(at))
            group = slice(i * n, (i + 1) * n)
            e = result[0][group]
            f = result[1][atoms].reshape(n, len(at), 3)
            delta = f - f[0] @ rotations.transpose(0, 2, 1)
            torque = np.cross(at.positions - at.positions.mean(0), f[0]).sum(0)
            row = dict(structure=label, method=name, feature_fraction=feature, energy_fraction=energy,
                       rotation_energy_eV=float(np.abs(e - e[0]).max()),
                       rotation_force_eV_A=float(np.abs(delta).max()),
                       torque_eV=float(np.linalg.norm(torque)), net_force_eV_A=float(np.linalg.norm(f[0].sum(0))))
            for key, other in (("released", released), ("limit", limit)):
                row[key + "_energy_gap_eV"] = float(np.abs(e - other[0][group]).max())
                row[key + "_force_gap_eV_A"] = float(np.abs(result[1][atoms] - other[1][atoms]).max())
            rows.append(row)
            start = atoms.stop

    record("released", 1., 1., released)
    for scale in fractions:
        record("both scaled", scale, scale, experiment(scale, scale))
    record("analytic energy", 1., 0., experiment(1., 0.))
    record("analytic features", 0., 1., experiment(0., 1.))
    record("analytic both", 0., 0., limit)
    feature_steps = [op.attrs["rs_feat_offset"] for op in program.ops if op.op == "lr_feat"]
    energy_steps = [op.attrs["rs_energy_offset"] for op in program.ops if op.op == "lr_energy"]
    return dict(device="cpu", precision="fp64", batch_atoms=batch_atoms, rotations=rotations.tolist(), native_max_error=residual,
                feature_offsets_A=feature_steps, energy_offsets_A=energy_steps, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--structures", nargs="+", choices=["SO2", "H2O", "C2H5OH+"])
    parser.add_argument("--fractions", type=float, nargs="+", default=[.5, .25, .125])
    parser.add_argument("--batch-atoms", type=int, default=12,
                        help="soft limit on reference atoms per backward pass (default: 12)")
    args = parser.parse_args(argv)
    from turbomace import Program

    if args.output.exists() and args.model.samefile(args.output):
        parser.error("use a different file for the report and the exported model")
    digest = hashlib.sha256()
    with args.model.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    cases = molecules()
    subset = {name: cases[name] for name in args.structures} if args.structures else cases
    report = run(Program.load(str(args.model)), subset, args.fractions, args.batch_atoms)
    report["model_sha256"] = digest.hexdigest()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in report["rows"]:
        print(row["structure"], row["method"], row["feature_fraction"], row["energy_fraction"],
              row["rotation_energy_eV"], row["rotation_force_eV_A"])


if __name__ == "__main__":
    main()
