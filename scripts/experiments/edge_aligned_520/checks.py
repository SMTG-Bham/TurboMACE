"""Numerical eligibility checks for E24, E25 and E27 on two-interaction exports."""
import itertools
import json
import math
import sys

import numpy as np
import torch
from ase.build import bulk
from sympy.physics.wigner import clebsch_gordan, wigner_6j

from run import Program, ReferenceExecutor, build_graph, harmonics, unit


def recouple():
    # Three spin-1 inputs, spin-1 output. Compare both coupling trees including
    # all intermediate irreps. Independent CG products establish the convention.
    channels = range(3)
    labels = list(itertools.product(range(-1, 2), repeat=3))
    left, right = [], []
    for j in channels:
        def pair(a, b, c):
            return clebsch_gordan(1, 1, j, a, b, a + b)

        left.append([float(pair(a, b, c) * clebsch_gordan(j, 1, 1, a + b, c, a + b + c))
                     for a, b, c in labels])
        right.append([float(pair(b, c, a) * clebsch_gordan(1, j, 1, a, b + c, a + b + c))
                      for a, b, c in labels])

    W = np.array([[math.sqrt((2 * j + 1) * (2 * k + 1)) * float(wigner_6j(1, 1, j, 1, 1, k))
                   for k in channels] for j in channels])
    err = np.max(np.abs(np.asarray(left) - W @ right))
    np.testing.assert_allclose(W @ W.T, np.eye(3), atol=1e-14)
    assert err < 1e-14
    return dict(error=err, nonzero=int(np.count_nonzero(W)), matrix=W.tolist())


def grid(ref, order):
    # Gauss-Legendre in cos(theta), uniform azimuth. Project products of real
    # spherical harmonics back on each output irrep. Fit only one scale per path.
    y, w = np.polynomial.legendre.leggauss(order)
    az = 2 * np.pi * np.arange(2 * order - 1) / (2 * order - 1)
    radius = np.sqrt(1 - y[:, None]**2)
    xyz = np.stack((radius * np.cos(az), y[:, None] + np.zeros_like(az), radius * np.sin(az)), -1)
    Y = harmonics(torch.from_numpy(xyz.reshape(-1, 3))).numpy()
    weight = np.repeat(w / (2 * len(az)), len(az))

    def block(degree):
        return Y[:, degree**2:(degree + 1)**2]

    errors, entries = [], 0
    for op in ref.p.ops:
        if op.op != "conv":
            continue
        for k, ins in enumerate(op.attrs["instructions"]):
            out = block(op.attrs["irreps_out"][ins["out_block"]][1])
            inp = block(op.attrs["irreps_in"][ins["in_block"]][1])
            sh = block(ins["sh_l"])
            raw = np.einsum("u,uo,ui,uh->oih", weight, out, inp, sh)
            known = np.zeros_like(raw)
            idx = ref.T[op.params[f"cg_idx{k}"]].long().numpy()
            known[tuple(idx.T)] = ref.t(op.params[f"cg_val{k}"]).numpy()
            entries += len(idx)
            scale = np.vdot(raw, known) / max(np.vdot(raw, raw), 1e-30)
            errors.append(float(np.abs(scale * raw - known).max() / np.abs(known).max()))
    return dict(nodes=len(Y), paths=len(errors), sparse_entries=entries, max_relative=max(errors))


def dataflow(ref):
    # Count direct adjacent contractions and measure nonlinearity on actual
    # symmetric-contraction inputs using the exported weights.
    ops = ref.p.ops
    contractions = {o.output for o in ops if o.op in ("conv", "symcon")}
    links = [(k, o.output) for o in ops if o.output in contractions for k in o.inputs if k in contractions]
    return links


def unfold(graph, atoms):
    # Graph convention is receiver - sender + shift. Replicate senders by
    # minus the lattice shift and retain exactly two message-passing hops.
    images = np.rint(np.asarray(graph.shifts).reshape(-1, 3) @ np.linalg.inv(atoms.cell)).astype(int)
    nodes = {(i, 0, 0, 0): i for i in range(len(atoms))}
    edges = []
    start = 0
    for _ in range(2):
        keys = list(nodes)[start:]
        start = len(nodes)
        for key in keys:
            for e in np.flatnonzero(graph.receiver == key[0]):
                sender = (int(graph.sender[e]), *tuple(np.array(key[1:]) - images[e]))
                edges.append((nodes.setdefault(sender, len(nodes)), nodes[key]))
    mapping = np.asarray(list(nodes))
    x = atoms.positions[mapping[:, 0]] + mapping[:, 1:] @ atoms.cell.array
    return torch.from_numpy(x), torch.tensor(edges).T, torch.from_numpy(mapping[:, 0])


def heat(ref):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.rattle(.025, seed=520)
    n = len(atoms)
    si = ref.p.meta["atomic_numbers"].index(14)
    graph = build_graph([atoms], 6., lambda z: np.full_like(z, si, dtype=np.int32))[0]
    x, edges, owner = unfold(graph, atoms)
    x.requires_grad_()
    compact = torch.from_numpy(atoms.positions.copy()).requires_grad_()
    directed = torch.from_numpy(np.stack((graph.sender, graph.receiver))).long()
    shifts = torch.as_tensor(graph.shifts).reshape(-1, 3)
    nonlinear = {}

    def energy(p, index=edges, shift=0):
        snd, rcv = index
        vec = p[rcv] - p[snd] + shift
        vals = {"vec": vec, "r": vec.norm(dim=-1), "Y": harmonics(unit(vec)), "pos": p}
        species = torch.full((len(p),), si, dtype=torch.long)
        kw = dict(species=species, snd=snd, rcv=rcv, N=len(p), batch=torch.zeros_like(species), n_systems=1)
        for op in ref.p.ops:
            fn = getattr(ref, "op_" + op.op)
            vals[op.output] = fn(op, vals, **kw)
            if len(p) == n and op.op == "symcon":
                key = op.inputs[0]
                with torch.no_grad():
                    doubled = fn(op, {key: [2 * v for v in vals[key]]}, **kw)
                    baseline = torch.cat(vals[op.output], 1)
                    nonlinear[op.output] = float((torch.cat(doubled, 1) - 2 * baseline).norm() / baseline.norm())
        return ref.aux["node_energy"][:n]

    local = energy(compact, directed, shifts)
    grad_local, = torch.autograd.grad(local.sum(), compact)
    node = energy(x)
    torch.testing.assert_close(node, local, atol=1e-10, rtol=1e-11)
    grad, = torch.autograd.grad(node.sum(), x, retain_graph=True)
    folded = torch.zeros_like(compact).index_add(0, owner, grad)
    torch.testing.assert_close(folded, grad_local, atol=1e-9, rtol=1e-10)
    vel = torch.randn(n, 3, dtype=x.dtype)
    vel -= vel.mean(0)
    # The coordinate seeds are constants, not additional displacement variables.
    v, pos = vel[owner], x.detach()
    seeded = torch.stack([torch.autograd.grad(node, x, grad_outputs=c, retain_graph=True)[0]
                          for c in pos[:n].T])
    transfer = ((seeded - pos.T[:, :, None] * grad) * v).sum((1, 2))

    def derivative(velocity):
        h = 1e-5
        return (energy(pos + h * velocity) - energy(pos - h * velocity)) / (2 * h)

    with torch.no_grad():
        oracle = derivative(v) @ pos[:n] - torch.stack([derivative(v * c[:, None]).sum() for c in pos.T])
        torch.testing.assert_close(transfer, oracle, atol=2e-6, rtol=1e-6)
        # Gauge includes exported offsets. Velocities are in ASE internal units.
        kinetic = .5 * torch.from_numpy(atoms.get_masses()) * vel.square().sum(1)
        current = (node + kinetic) @ vel + transfer
    return dict(n_unfolded=len(pos), edges=edges.shape[1], transfer=transfer.tolist(), current=current.tolist(),
                force_error=float((grad_local - folded).abs().max()), fd_error=float((transfer - oracle).abs().max()),
                nonlinear=nonlinear)


if __name__ == "__main__":
    torch.manual_seed(520)
    print(json.dumps({"E24": recouple()}))
    for path in sys.argv[1:]:
        ref = ReferenceExecutor(Program.load(path), node_energy=True)
        assert not ref.p.meta.get("sh_frame") and sum(o.op == "conv" for o in ref.p.ops) == 2
        grids = [grid(ref, order) for order in (3, 4)]
        assert grids[0]["max_relative"] > 1e-3 and grids[1]["max_relative"] < 1e-6
        print(json.dumps(dict(model=path, adjacent=dataflow(ref), E25=grids)), flush=True)
        print(json.dumps(dict(model=path, E27=heat(ref))), flush=True)
