"""Internal deterministic synthetic MACE fixtures for tests and benchmarks.

Optional reference-model dependencies are imported only when constructing a model.
The caller chooses the torch default dtype before construction; this module does
not change global dtype or load any reference implementation at import time.
"""

EMBEDDING_SPECS = {
    "total_charge": {"type": "categorical", "per": "graph", "num_classes": 11, "offset": 5,
                     "emb_dim": 6},
    "total_spin": {"type": "continuous", "per": "graph", "in_dim": 1, "emb_dim": 4},
}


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
    import numpy as np
    import torch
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


def bulk_structures(n_atoms: int, count: int, atomic_numbers, seed: int = 1, rattle: float = 0.05):
    """``count`` rattled diamond-cubic cells of about ``n_atoms`` atoms with up to three elements."""
    import numpy as np
    from ase.build import bulk

    repeat = max(1, round((n_atoms / 8) ** (1 / 3)))
    elements = [z for z in (1, 6, 8) if z in atomic_numbers] or list(atomic_numbers[:3])
    out = []
    for i in range(count):
        at = bulk("C", "diamond", a=5.43, cubic=True).repeat((repeat,) * 3)
        at.rattle(rattle, seed=seed + i)
        rng = np.random.default_rng(seed + i)
        at.set_atomic_numbers(rng.choice(elements, size=len(at)))
        out.append(at)
    return out

