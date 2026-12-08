"""mace-field oracle for synthetic MACEField models (#641), run as a separate process like ``macefield_oracle.py``.

Builds a small two-head ``MACEField`` through mace-field's public constructor (fixed seed, the weights of its own
initialisation, then perturbed so that every parameter is non-trivial), evaluates it with its own forward pass on a
small periodic Si-O cell at zero and at a general field for each head (energy, forces, stress, and the dipole
``-dE/dE`` by autograd through the field input), exports it with TurboMACE's exporter (all heads in one program) and
writes the program and the results to ``out``.

usage: python macefield_synthetic_oracle.py OUT_DIR
"""

import sys
from pathlib import Path

import numpy as np
import torch

FIELD = (0.125, -0.25, 0.375)


def model():
    import mace.modules as mm
    from e3nn import o3
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock

    torch.manual_seed(5)
    m = mm.MACEField(r_max=4.0, num_bessel=6, num_polynomial_cutoff=5, max_ell=2,
                     interaction_cls=RealAgnosticResidualInteractionBlock,
                     interaction_cls_first=RealAgnosticResidualInteractionBlock, num_interactions=2, num_elements=2,
                     hidden_irreps=o3.Irreps("8x0e+8x1o"), MLP_irreps=o3.Irreps("8x0e"),
                     atomic_energies=np.array([[-1.0, -2.0], [-1.5, -2.5]]), avg_num_neighbors=8.0,
                     atomic_numbers=[8, 14], correlation=2, gate=torch.nn.functional.silu, heads=["a", "b"],
                     atomic_inter_scale=[1.0, 1.3], atomic_inter_shift=[0.0, 0.1])
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():  # the field blocks may start near zero: give every parameter a visible random part
        for p in m.parameters():
            if p.dtype.is_floating_point:
                p.add_(0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return m.double().eval()


def structure():
    from ase import Atoms

    rng = np.random.default_rng(3)
    cell = np.array([[5.0, 0.2, 0.0], [0.0, 4.8, 0.3], [0.1, 0.0, 5.2]])
    frac = rng.random((9, 3))
    return Atoms("Si3O6", scaled_positions=frac, cell=cell, pbc=True)


def evaluate(m, at, head, field):
    from mace import data
    from mace.tools import torch_geometric, utils

    z = utils.AtomicNumberTable([8, 14])
    cfg = data.config_from_atoms(at)
    cfg.head = head
    ad = data.AtomicData.from_config(cfg, z_table=z, cutoff=4.0, heads=list(m.heads))
    batch = next(iter(torch_geometric.dataloader.DataLoader([ad], batch_size=1))).to_dict()
    f = torch.tensor([field], dtype=torch.float64, requires_grad=True)
    batch["electric_field"] = f
    out = m(batch, training=True, compute_force=True, compute_stress=True)
    (g,) = torch.autograd.grad(out["energy"].sum(), f)
    return dict(energy=out["energy"].detach().numpy()[0], forces=out["forces"].detach().numpy(),
                stress=out["stress"].detach().numpy()[0], dipole=-g.detach().numpy()[0])


def main(out):
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    m, at = model(), structure()
    res = {}
    for head in m.heads:
        for tag, field in (("zero", (0.0, 0.0, 0.0)), ("field", FIELD)):
            for k, v in evaluate(m, at, head, field).items():
                res[f"{head}_{tag}_{k}"] = np.asarray(v)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    export_model(m).save(str(out / "program.tmace"))  # every head (#516, #549)
    export_model(m, head="b").save(str(out / "program_b.tmace"))  # one named head
    np.savez(out / "oracle.npz", numbers=at.numbers, positions=at.positions, cell=at.cell.array,
             field=np.asarray(FIELD), heads=np.array(list(m.heads)), **res)


if __name__ == "__main__":
    main(sys.argv[1])
