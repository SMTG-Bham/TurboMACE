"""Shared test helpers: synthetic mace-torch models and the mace-torch oracle."""

from __future__ import annotations

import os

# e3nn 0.4.4 (pinned by mace) loads its constants with a pickle that torch>=2.6 refuses
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk

torch.set_default_dtype(torch.float64)


def load_spline_for_accuracy(program, *, device="cpu", precision="fp64"):
    """Strict synthetic-model qualification, with an explicit table memory budget.

    At 1e-10, FP64 nonlinear_mixed needs about 1224 MiB after storing double
    coefficients and checking off-midpoint derivative errors. Production retains
    its 512 MiB default; these accuracy tests allow 1536 MiB rather than silently
    exercising the CPU exact fallback or weakening the requested tolerance.
    """
    from turbomace import load

    model = load(program, device=device, precision=precision, radial="spline", spline_tol=1e-10)
    model.engine.set_options(True, 1e-10, 1536 << 20)
    return model


def assert_spline_tables_used(model):
    """Reject partial or total exact fallback in tests claiming spline coverage."""
    assert not any("falling back to the exact radial MLP" in message for message in model.notices), model.notices


EMBEDDING_SPECS = {
    "total_charge": {"type": "categorical", "per": "graph", "num_classes": 11, "offset": 5,
                     "emb_dim": 6},
    "total_spin": {"type": "continuous", "per": "graph", "in_dim": 1, "emb_dim": 4},
}
FEATURES = {"total_charge": [1.0, -2.0, 0.0], "total_spin": [1.0, 3.0, 2.0]}


def make_model(
    *,
    block="RealAgnosticResidualInteractionBlock",
    first_block=None,
    hidden="16x0e+16x1o",
    max_ell=3,
    correlation=3,
    num_interactions=2,
    zs=(1, 6, 8),
    pair_repulsion=False,
    distance_transform="None",
    apply_cutoff=True,
    readout="NonLinearReadoutBlock",
    heads=None,
    agnostic=False,
    r_max=4.5,
    seed=0,
    scale_shift=True,
    radial_type="bessel",
    embedding=False,
    mlp="8x0e",
):
    from e3nn import o3
    from mace import modules
    from mace.modules import blocks

    torch.manual_seed(seed)
    cls = getattr(modules, block) if hasattr(modules, block) else getattr(blocks, block)
    first = cls if first_block is None else getattr(blocks, first_block)
    n_heads = len(heads) if heads else 1
    e0 = np.random.default_rng(seed).normal(size=(n_heads, len(zs)) if heads else len(zs))
    kw = dict(
        r_max=r_max,
        num_bessel=6,
        num_polynomial_cutoff=5,
        max_ell=max_ell,
        interaction_cls=cls,
        interaction_cls_first=first,
        num_interactions=num_interactions,
        num_elements=len(zs),
        hidden_irreps=o3.Irreps(hidden),
        MLP_irreps=o3.Irreps(mlp),
        atomic_energies=e0,
        avg_num_neighbors=7.3,
        atomic_numbers=list(zs),
        correlation=correlation,
        gate=torch.nn.functional.silu,
        pair_repulsion=pair_repulsion,
        distance_transform=distance_transform,
        apply_cutoff=apply_cutoff,
        use_reduced_cg=False,
        use_agnostic_product=agnostic,
        radial_MLP=[16, 16],
        heads=heads,
        readout_cls=getattr(blocks, readout),
        radial_type=radial_type,
        embedding_specs=EMBEDDING_SPECS if embedding else None,
        use_embedding_readout=embedding,
    )
    if scale_shift:
        sc = [1.3 + 0.1 * i for i in range(n_heads)] if heads else 1.3
        sh = [-0.2 + 0.05 * i for i in range(n_heads)] if heads else -0.2
        model = modules.ScaleShiftMACE(atomic_inter_scale=sc, atomic_inter_shift=sh, **kw)
    else:
        model = modules.MACE(**kw)
    # randomise every parameter so no path is trivially zero
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return model.double().eval()


def sample_structures(zs=(1, 6, 8), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    a = bulk("C", "diamond", a=3.57, cubic=True) * (1, 1, 2)
    a.set_atomic_numbers(rng.choice(zs, size=len(a)))
    a.rattle(0.1, seed=seed)
    a.set_cell(a.cell * (1 + 0.02 * rng.normal(size=(3, 3))), scale_atoms=True)
    out.append(a)
    # small triclinic cell (shorter than the cutoff -> periodic self-images)
    b = Atoms(numbers=[zs[0], zs[-1]], positions=[[0, 0, 0], [1.1, 0.3, 0.2]],
              cell=[[2.6, 0.1, 0.0], [0.3, 2.4, 0.1], [0.0, 0.2, 2.7]], pbc=True)
    out.append(b)
    # molecule, incl. an isolated atom far away
    c = Atoms(numbers=[zs[1], zs[0], zs[0], zs[-1]],
              positions=[[0, 0, 0], [1.0, 0.1, 0], [-0.3, 1.0, 0.1], [20.0, 0, 0]],
              cell=np.eye(3) * 40.0, pbc=False)
    out.append(c)
    return out


def mace_batch(model, atoms_list, head=None, features=None):
    """Construct the reference graph through the public MACE data API."""
    from mace import data as mdata
    from mace.tools import torch_geometric, utils

    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    heads = list(getattr(model, "heads", None) or ["Default"])
    head = head or heads[0]
    cfgs = []
    for at in atoms_list:
        cfg = mdata.config_from_atoms(at)
        cfg.head = head
        if features:
            for k, v in features.items():
                cfg.properties[k] = v[len(cfgs)]
        cfgs.append(mdata.AtomicData.from_config(cfg, z_table=z_table,
                                                 cutoff=float(model.r_max), heads=heads))
    return torch_geometric.batch.Batch.from_data_list(cfgs)


def mace_oracle(model, atoms_list, head=None, features=None):
    """Energies/forces/stresses and the graph from mace-torch itself."""
    batch = mace_batch(model, atoms_list, head=head, features=features)
    out = model(batch.to_dict(), compute_force=True, compute_stress=True, training=False)
    species = batch["node_attrs"].argmax(-1).numpy()
    return {
        "energy": out["energy"].detach().numpy(),
        "forces": out["forces"].detach().numpy(),
        "stress": out["stress"].detach().numpy(),
        "species": species,
        "edge_index": batch["edge_index"].numpy(),
        "unit_shifts": batch["unit_shifts"].numpy(),
        "cell": batch["cell"].numpy().reshape(-1, 3, 3),
        "batch": batch["batch"].numpy(),
        "positions": batch["positions"].detach().numpy(),
        "n_systems": len(atoms_list),
        "features": {k: np.asarray(v[: len(atoms_list)]) for k, v in (features or {}).items()},
    }
