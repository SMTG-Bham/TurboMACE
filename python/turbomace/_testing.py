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
    num_bessel=6,
    avg_num_neighbors=7.3,
    radial_MLP=(16, 16),
    gate="silu",
    use_last_readout_only=False,
):
    """A seeded synthetic mace-torch ``ScaleShiftMACE`` (``MACE`` with ``scale_shift=False``), every parameter
    randomised. ``mlp`` is the readout ``MLP_irreps``; ``radial_MLP`` the hidden widths of the radial network;
    ``gate`` names the non-linear readout's activation (``torch.nn.functional``, default ``"silu"``)."""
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
        num_bessel=num_bessel,
        num_polynomial_cutoff=5,
        max_ell=max_ell,
        interaction_cls=cls,
        interaction_cls_first=first,
        num_interactions=num_interactions,
        num_elements=len(zs),
        hidden_irreps=o3.Irreps(hidden),
        MLP_irreps=o3.Irreps(mlp),
        atomic_energies=e0,
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=list(zs),
        correlation=correlation,
        gate=getattr(torch.nn.functional, gate),
        pair_repulsion=pair_repulsion,
        distance_transform=distance_transform,
        apply_cutoff=apply_cutoff,
        use_reduced_cg=False,
        use_agnostic_product=agnostic,
        radial_MLP=list(radial_MLP),
        heads=heads,
        readout_cls=getattr(blocks, readout),
        radial_type=radial_type,
        embedding_specs=EMBEDDING_SPECS if embedding else None,
        use_embedding_readout=embedding,
        **({"use_last_readout_only": True} if use_last_readout_only else {}),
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


def make_polar_model(
    *,
    block="RealAgnosticResidualInteractionBlock",
    hidden="16x0e+16x1o",
    max_ell=2,
    correlation=2,
    num_interactions=2,
    zs=(1, 6, 8),
    r_max=4.0,
    readout="NonLinearReadoutBlock",
    multipoles_l=1,
    field_l=1,
    widths=(1.2, 2.5),
    density_width=1.4,
    recursion_steps=2,
    electrostatic_si=True,
    field_si=False,
    local_electron_energy=True,
    kspace_cutoff_factor=1.0,
    field_norm_factor=0.5,
    field_feature_norms=None,
    pbc_handling="auto",
    pair_repulsion=False,
    seed=0,
):
    """A seeded synthetic mace-torch ``PolarMACE`` (needs graph_longrange and a mace-torch whose PolarMACE runs
    with it, 0.3.17 or later).

    Parameters are randomised as in :func:`make_model`, so no path of the electrostatic stage is trivially zero.
    ``pair_repulsion=True`` enables the ZBL module used to test both PolarMACE training conventions (#384).
    """
    import numpy as np
    import torch
    from e3nn import o3
    from mace import modules
    from mace.modules import blocks
    from mace.modules.extensions import PolarMACE

    torch.manual_seed(seed)
    cls = getattr(modules, block) if hasattr(modules, block) else getattr(blocks, block)
    kw = dict(
        r_max=r_max, num_bessel=6, num_polynomial_cutoff=5, max_ell=max_ell, interaction_cls=cls,
        interaction_cls_first=cls, num_interactions=num_interactions, num_elements=len(zs),
        hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps("8x0e"),
        atomic_energies=np.random.default_rng(seed).normal(size=len(zs)), avg_num_neighbors=7.3,
        atomic_numbers=list(zs), correlation=correlation, gate=torch.nn.functional.silu,
        radial_MLP=[16, 16], readout_cls=getattr(blocks, readout), atomic_inter_scale=1.3,
        atomic_inter_shift=-0.2, pair_repulsion=pair_repulsion,
    )
    model = PolarMACE(
        kspace_cutoff_factor=kspace_cutoff_factor, atomic_multipoles_max_l=multipoles_l,
        atomic_multipoles_smearing_width=density_width, field_feature_max_l=field_l,
        field_feature_widths=list(widths), num_recursion_steps=recursion_steps, field_si=field_si,
        include_electrostatic_self_interaction=electrostatic_si, add_local_electron_energy=local_electron_energy,
        field_norm_factor=field_norm_factor, field_feature_norms=field_feature_norms,
        fixedpoint_update_config={"type": "AgnosticEmbeddedOneBodyVariableUpdate"},
        field_readout_config={"type": "OneBodyMLPFieldReadout"}, pbc_handling=pbc_handling, **kw)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return model.double().eval()


def make_les_model(
    *,
    block="RealAgnosticResidualInteractionBlock",
    hidden="16x0e+16x1o",
    max_ell=2,
    correlation=2,
    num_interactions=2,
    zs=(1, 6, 8),
    r_max=4.0,
    readout="NonLinearReadoutBlock",
    les_arguments=None,
    seed=0,
    heads=None,
    charge_scale=3.0,
):
    """A seeded synthetic mace-torch ``MACELES`` (needs the ``les`` package and a mace-torch with ``MACELES``,
    0.3.17 or later); every parameter is randomised as in :func:`make_model`.

    ``les_arguments`` is mace-torch's dictionary (``{"use_atomwise": False}`` by default; ``sigma``, ``dl``,
    ``output_scale`` ...). The latent-charge readouts are scaled by ``charge_scale`` so that the long-range energy is
    well above rounding.
    """
    import numpy as np
    import torch
    from e3nn import o3
    from mace import modules
    from mace.modules import blocks
    from mace.modules.extensions import MACELES

    torch.manual_seed(seed)
    cls = getattr(modules, block) if hasattr(modules, block) else getattr(blocks, block)
    n_heads = len(heads) if heads else 1
    kw = dict(
        r_max=r_max, num_bessel=6, num_polynomial_cutoff=5, max_ell=max_ell, interaction_cls=cls,
        interaction_cls_first=cls, num_interactions=num_interactions, num_elements=len(zs),
        hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps("8x0e"),
        atomic_energies=np.random.default_rng(seed).normal(size=(n_heads, len(zs)) if heads else len(zs)),
        avg_num_neighbors=7.3, atomic_numbers=list(zs), correlation=correlation, gate=torch.nn.functional.silu,
        radial_MLP=[16, 16], readout_cls=getattr(blocks, readout), heads=heads,
        atomic_inter_scale=[1.3 + 0.1 * i for i in range(n_heads)] if heads else 1.3,
        atomic_inter_shift=[-0.2 + 0.05 * i for i in range(n_heads)] if heads else -0.2,
    )
    model = MACELES(les_arguments=dict(les_arguments or {"use_atomwise": False}), **kw)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
        for ro in model.les_readouts:
            for p in ro.parameters():
                p.mul_(charge_scale)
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

