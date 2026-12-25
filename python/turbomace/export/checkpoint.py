"""Export a trusted model file, including metatrain experimental.mace checkpoints and metatomic archives."""

import contextlib
import os
import sys
import warnings


@contextlib.contextmanager
def _jit_load_on_cpu(torch):
    """Make ``torch.jit.load`` default to ``map_location="cpu"`` while a checkpoint is unpickled.

    e3nn's code-generated modules (``CodeGenMixin``) rebuild themselves in ``__setstate__`` with
    ``torch.jit.load(buffer)``, which ignores ``torch.load``'s ``map_location``. Their tensors would come back on
    the device the model was saved on. A checkpoint saved on a GPU would then load split between the CPU and the
    GPU, or not load at all where no GPU is visible. An explicit ``map_location`` is passed on unchanged.
    Patches the module attribute, so it is not thread-safe; it is used only for the duration of one load.
    """
    load = torch.jit.load

    def load_on_cpu(f, map_location=None, *args, **kwargs):
        return load(f, "cpu" if map_location is None else map_location, *args, **kwargs)

    torch.jit.load = load_on_cpu
    try:
        yield
    finally:
        torch.jit.load = load


def _load_on_cpu(torch, path):
    with _jit_load_on_cpu(torch):
        return torch.load(path, map_location="cpu", weights_only=False)


def export_model_file(path, head=None, polar_pair_repulsion=None, heads=None):
    """Export a local mace-torch model, metatrain MACE training checkpoint or metatomic MACE archive.

    Export requires PyTorch 2.3 through 2.15 for TorchScript support.
    Only load files you trust. This function unpickles the model on the CPU, including the TorchScript modules
    that e3nn generates, so a model saved on a GPU loads and exports on a machine without one. A
    metatrain checkpoint (``.ckpt``) or a scripted metatomic archive written by
    metatrain's ``experimental.mace`` export (``.pt``) requires the optional
    ``metatrain[mace]`` package at conversion time. The other arguments follow
    :func:`~turbomace.export.export_model`.
    """
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    if not callable(getattr(getattr(torch, "jit", None), "load", None)):
        raise ImportError(
            f"PyTorch {torch.__version__} lacks torch.jit.load, which MACE checkpoints require. "
            "Export in a separate environment with 'torch>=2.3,<2.16' and 'turbomace[export]'. "
            "You can use the exported .tmace file in your current environment."
        )

    from .mace_export import UnsupportedModelError, export_model

    try:
        model = _load_on_cpu(torch, path)
    except RuntimeError as exc:
        # Torch reports an unregistered native class differently for a pickled
        # checkpoint and a scripted archive. A plain eager model needs neither library.
        if not str(exc).lstrip().startswith(("Tried to deserialize class __torch__.torch.classes.metatomic.",
                                              "Unknown type name '__torch__.torch.classes.metatomic.")):
            raise
        try:
            import metatomic.torch  # noqa: F401 (registers the native classes)
        except (ImportError, OSError) as dep_error:
            raise ImportError("Install a working metatrain[mace] to read a metatrain MACE checkpoint") from dep_error
        model = _load_on_cpu(torch, path)
    if isinstance(model, dict) and "architecture_name" in model:
        architecture = model["architecture_name"]
        if architecture != "experimental.mace":
            raise UnsupportedModelError(f"unsupported metatrain architecture {architecture!r}")
        _check_energy_selection(head, heads, polar_pair_repulsion)
        try:
            from metatrain.utils.io import model_from_checkpoint
        except ModuleNotFoundError as exc:
            raise ImportError("Install metatrain[mace] to read a metatrain MACE checkpoint") from exc
        return _export_metatrain(model_from_checkpoint(model, context="export").eval())
    metatomic = sys.modules.get("metatomic.torch")
    if isinstance(model, torch.jit.ScriptModule) and metatomic is not None and metatomic.is_atomistic_model(model):
        _check_energy_selection(head, heads, polar_pair_repulsion)
        try:
            import metatrain.experimental.mace  # noqa: F401 (MACE support of the installed metatrain)
        except ModuleNotFoundError as exc:
            raise ImportError("Install metatrain[mace] to read a metatomic MACE archive") from exc
        return _export_metatomic(model)
    return export_model(model, head=head, polar_pair_repulsion=polar_pair_repulsion, heads=heads)


def _check_energy_selection(head, heads, polar_pair_repulsion):
    from .mace_export import UnsupportedModelError

    selected = [heads] if isinstance(heads, str) else list(heads) if heads is not None else None
    if head not in (None, "energy") or selected not in (None, ["energy"], ["all"]):
        raise UnsupportedModelError(f"metatrain supports only the energy head, got head={head!r}, "
                                    f"heads={heads!r}")
    if polar_pair_repulsion is not None:
        raise ValueError("polar_pair_repulsion applies to PolarMACE only")


def _export_metatrain(model):
    from metatrain.composition import CompositionModel
    from metatrain.scaler import Scaler

    from .mace_export import UnsupportedModelError

    info = model.dataset_info
    names = set(model.heads) | set(info.targets)
    if names != {"energy"} or model.hypers["mace_head_target"] != "energy":
        raise UnsupportedModelError(f"metatrain requires one MACE energy head, got {sorted(names)!r} "
                                    f"with mace_head_target={model.hypers['mace_head_target']!r}")
    target = info.targets["energy"]
    if not target.is_scalar or target.sample_kind != "system" or len(target.layout.block().properties) != 1:
        raise UnsupportedModelError("metatrain energy must be a single scalar per system")
    if target.quantity != "energy" or target.unit != "eV" or info.length_unit.lower() != "angstrom":
        raise UnsupportedModelError(f"metatrain requires energy in eV and length in angstrom, got "
                                    f"{target.quantity!r} in {target.unit!r} and {info.length_unit!r}")
    # A metatomic model or any of its children can declare required System data.
    extras = {key for child in model.modules() if hasattr(child, "requested_inputs")
              for key in child.requested_inputs()}
    if extras:
        raise UnsupportedModelError(f"unsupported metatrain inputs {sorted(extras)!r}")
    raw = model.mace_model
    _check_backbone(raw, model.mace_head_index, type(raw).__name__, model.hypers["pair_repulsion"],
                    model.hypers["use_embedding_readout"])
    for additive in model.additive_models:
        if type(additive) is not CompositionModel:
            raise UnsupportedModelError(f"unsupported metatrain additive model {type(additive).__name__!r}")
    if type(model.scaler) is not Scaler:
        raise UnsupportedModelError(f"unsupported metatrain scaler {type(model.scaler).__name__!r}")
    return _calibrated_program(raw, model.mace_head_index, model.scaler.get_scales, list(model.additive_models))


def _check_backbone(raw, head_index, kind, pair_repulsion=False, embedding_readout=False):
    """Refuse, by name, a MACE backbone that the exported program cannot represent."""
    from mace.modules.radial import ZBLBasis

    from .mace_export import UnsupportedModelError

    if kind not in ("MACE", "ScaleShiftMACE"):
        raise UnsupportedModelError(f"unsupported metatrain backbone {kind!r}")
    if not 0 <= head_index < len(raw.heads):
        raise UnsupportedModelError(f"invalid metatrain backbone head index {head_index} for {raw.heads!r}")
    # A pretrained backbone can carry these modules independently of the options
    # used to construct a new backbone in metatrain.
    if pair_repulsion or hasattr(raw, "pair_repulsion"):
        pair = getattr(raw, "pair_repulsion_fn", None)
        if not hasattr(raw, "pair_repulsion") or type(pair) is not ZBLBasis:
            raise UnsupportedModelError("metatrain pair_repulsion requires the standard MACE ZBLBasis, "
                                        f"got {type(pair).__name__}")
    if embedding_readout or hasattr(raw, "embedding_readout"):
        raise UnsupportedModelError("unsupported metatrain MACE contribution 'embedding_readout'")
    if hasattr(raw, "joint_embedding"):
        inputs = list(getattr(raw, "embedding_specs", None) or {})
        raise UnsupportedModelError(f"unsupported metatrain MACE joint_embedding inputs {inputs!r}")


def _calibrated_program(raw, head_index, get_scales, additive_models):
    """Export the selected readout of an eager MACE backbone with metatrain's external calibration.

    ``get_scales`` and each additive model are called as ``f(systems, outputs)`` and return
    metatensor energies per system, like metatrain's eager or scripted scaler and composition model.
    """
    import numpy as np
    import torch
    from ase import Atoms
    from metatomic.torch import ModelOutput, systems_to_torch

    from .mace_export import UnsupportedModelError, export_model

    # Query the public composition and scaling models for each element in MACE order.
    # This also handles fitted composition weights and arbitrary ordering of their TensorMap labels.
    species = raw.atomic_numbers.tolist()
    systems = systems_to_torch([Atoms(numbers=[z]) for z in species], dtype=torch.float64)
    outputs = {"energy": ModelOutput(unit="eV", sample_kind="system")}

    def system_values(result):
        block = result["energy"].block()
        # The returned sample labels specify which system each row belongs to.
        indices = block.samples.values.cpu().numpy().ravel()
        if (block.samples.names != ["system"] or block.values.shape != (len(species), 1)
                or not np.array_equal(np.sort(indices), np.arange(len(species)))):
            raise UnsupportedModelError("metatrain composition and scaling must return one energy per system")
        values = block.values.detach().cpu().double().numpy().ravel()[np.argsort(indices)]
        if not np.isfinite(values).all():
            raise UnsupportedModelError("non-finite metatrain composition or energy scale")
        return values

    scales = system_values(get_scales(systems, outputs))
    if not np.all(scales == scales[0]):
        raise UnsupportedModelError("species-dependent metatrain energy scales are unsupported")
    baselines = np.zeros(len(species))
    for additive in additive_models:
        baselines += system_values(additive(systems, outputs))

    # metatrain maps one pretrained readout to energy. A backbone with several
    # heads must export this readout alone, even when it is not the default.
    program = export_model(raw, head=raw.heads[head_index])
    program.meta.update(head="energy", heads=["energy"])
    energy = program.ops[-1]
    if (energy.attrs["scale"] != 1 or energy.attrs["shift"] != 0
            or np.any(program.tensors[energy.params["e0"]])):
        raise UnsupportedModelError("metatrain backbone contains internal energy offsets or scaling "
                                    "in addition to its external calibration")
    energy.attrs["scale"] = float(scales[0])
    program.tensors[energy.params["e0"]] = baselines
    return program


def _export_metatomic(model):
    """Export a scripted metatomic archive of a metatrain ``experimental.mace`` model.

    The archive keeps the MACE module's weights, buffers and constructor settings
    (irreps, flags and radial parameters) as TorchScript attributes, but not metatrain's
    hyperparameters. The eager mace-torch backbone is rebuilt from those attributes, loaded
    with the archived state and checked numerically against the scripted backbone. The
    scripted scaler and composition model then supply the external calibration.
    """
    from .mace_export import UnsupportedModelError

    module = model.module
    if module.original_name != "MetaMACE":
        raise UnsupportedModelError(f"unsupported metatomic model {module.original_name!r}: only metatrain "
                                    "experimental.mace archives can be exported")
    capabilities = model.capabilities()
    # metatrain always adds auxiliary feature outputs (mtt::aux::...); they do not change the energy.
    targets = {name: output for name, output in capabilities.outputs.items() if not name.startswith("mtt::aux::")}
    heads = {name: child.original_name for name, child in module.heads.named_children()}
    if set(targets) | set(heads) != {"energy"} or heads.get("energy") != "MACEHeadWrapper":
        raise UnsupportedModelError(f"metatrain requires one MACE energy head, got "
                                    f"{sorted(set(targets) | set(heads))!r} with energy head "
                                    f"{heads.get('energy')!r}")
    block = module.layouts["energy"].block()
    if (len(module.layouts["energy"].keys) != 1 or block.samples.names != ["system"] or len(block.components)
            or len(block.properties) != 1):
        raise UnsupportedModelError("metatrain energy must be a single scalar per system")
    unit, length = targets["energy"].unit, capabilities.length_unit
    if unit != "eV" or length.lower() != "angstrom":
        raise UnsupportedModelError(f"metatrain requires energy in eV and length in angstrom, got "
                                    f"{unit!r} and {length!r}")
    # The archive and any scripted child can declare required System data.
    extras = set()
    for child in model.modules():
        requested = getattr(child, "requested_inputs", None)
        if callable(requested):
            with warnings.catch_warnings():
                # Only whether inputs are requested matters, not metatomic's (old or new) names for them.
                warnings.filterwarnings("ignore", "calling Model.requested_inputs", UserWarning)
                extras.update(requested())
    if extras:
        raise UnsupportedModelError(f"unsupported metatrain inputs {sorted(extras)!r}")
    additives = [child for _, child in module.additive_models.named_children()]
    for additive in additives:
        if additive.original_name != "CompositionModel":
            raise UnsupportedModelError(f"unsupported metatrain additive model {additive.original_name!r}")
    if module.scaler.original_name != "Scaler":
        raise UnsupportedModelError(f"unsupported metatrain scaler {module.scaler.original_name!r}")
    scripted = module.mace_model
    head_index = int(module.mace_head_index)
    pair = getattr(scripted, "pair_repulsion_fn", None)
    if pair is not None and pair.original_name != "ZBLBasis":
        raise UnsupportedModelError(f"metatrain pair_repulsion requires the standard MACE ZBLBasis, "
                                    f"got {pair.original_name}")
    for name in ("embedding_readout", "joint_embedding"):
        if hasattr(scripted, name):
            raise UnsupportedModelError(f"unsupported metatrain MACE contribution {name!r}")
    if scripted.original_name not in ("MACE", "ScaleShiftMACE"):
        raise UnsupportedModelError(f"unsupported metatrain backbone {scripted.original_name!r}")
    heads = list(getattr(scripted, "heads", ["Default"]))
    if not 0 <= head_index < len(heads):
        raise UnsupportedModelError(f"invalid metatrain backbone head index {head_index} for {heads!r}")
    raw = _eager_mace(scripted, head_index)
    _check_backbone(raw, head_index, type(raw).__name__)
    return _calibrated_program(raw, head_index, module.scaler, additives)


def _eager_mace(scripted, head_index):
    """Rebuild the eager mace-torch backbone of a scripted ``MACE``/``ScaleShiftMACE``."""
    import inspect

    import numpy as np
    import torch
    from e3nn import nn as e3nn_nn
    from e3nn import o3
    from mace import modules
    from mace.modules import blocks

    from .mace_export import UnsupportedModelError

    def children(module):
        return [child for _, child in module.named_children()]

    def irreps(value):
        return None if value is None else o3.Irreps(value)

    def block_class(module, what):
        cls = getattr(blocks, module.original_name, None)
        if not isinstance(cls, type):
            raise UnsupportedModelError(f"unsupported metatrain MACE {what} {module.original_name!r}")
        return cls

    interactions = children(scripted.interactions)
    products = children(scripted.products)
    readouts = children(scripted.readouts)
    radial = scripted.radial_embedding
    first = interactions[0]
    bases = {"BesselBasis": "bessel", "GaussianBasis": "gaussian", "ChebychevBasis": "chebyshev"}
    if radial.bessel_fn.original_name not in bases:
        raise UnsupportedModelError(f"unsupported metatrain MACE radial basis {radial.bessel_fn.original_name!r}")
    transforms = {"AgnesiTransform": "Agnesi", "SoftTransform": "Soft"}
    transform = getattr(radial, "distance_transform", None)
    if transform is not None and transform.original_name not in transforms:
        raise UnsupportedModelError(f"unsupported metatrain MACE distance transform {transform.original_name!r}")
    contractions = []
    for product in products:
        if not hasattr(product, "symmetric_contractions") or product.symmetric_contractions.original_name != \
                "SymmetricContraction":
            raise UnsupportedModelError("unsupported metatrain MACE product basis: convert cuEquivariance "
                                        "or OpenEquivariance models back to e3nn first")
        contractions.append(int(children(product.symmetric_contractions.contractions)[0].correlation))
    readout = readouts[-1]
    # mace-torch before multihead support kept no head names.
    heads = list(getattr(scripted, "heads", ["Default"]))
    n_heads = len(heads)
    if not hasattr(readout, "non_linearity") or int(getattr(readout, "num_heads", 1)) != n_heads:
        raise UnsupportedModelError(f"unsupported metatrain MACE readout {readout.original_name!r}")
    hidden_mlp = o3.Irreps(readout.hidden_irreps)
    mlp = o3.Irreps([(mul // n_heads, ir) for mul, ir in hidden_mlp])
    # The readout activation is compiled into the archive: identify it by its values.
    dtype = scripted.atomic_energies_fn.atomic_energies.dtype
    probe = torch.linspace(-4, 4, 97, dtype=dtype)[:, None].repeat(1, hidden_mlp.dim)
    expected = readout.non_linearity(probe)
    for candidate in modules.gate_dict.values():
        if candidate is not None and torch.allclose(e3nn_nn.Activation(hidden_mlp, [candidate])(probe), expected,
                                                    rtol=1e-6, atol=1e-6):
            gate = candidate
            break
    else:
        raise UnsupportedModelError(f"unsupported metatrain MACE readout activation; supported: "
                                    f"{sorted(k for k, v in modules.gate_dict.items() if v is not None)}")
    hidden = irreps(first.hidden_irreps)
    last_hidden = irreps(products[-1].linear.irreps_out)
    kwargs = dict(
        r_max=float(scripted.r_max), num_bessel=int(radial.out_dim), num_polynomial_cutoff=int(radial.cutoff_fn.p),
        max_ell=int(scripted.spherical_harmonics._lmax), interaction_cls=block_class(interactions[-1], "interaction"),
        interaction_cls_first=block_class(first, "interaction"), num_interactions=len(interactions),
        num_elements=len(scripted.atomic_numbers), hidden_irreps=hidden, MLP_irreps=mlp,
        atomic_energies=np.zeros(tuple(scripted.atomic_energies_fn.atomic_energies.shape)),
        avg_num_neighbors=float(first.avg_num_neighbors), atomic_numbers=scripted.atomic_numbers.tolist(),
        correlation=contractions, gate=gate, pair_repulsion=hasattr(scripted, "pair_repulsion_fn"),
        apply_cutoff=bool(getattr(scripted, "apply_cutoff", True)),
        use_reduced_cg=bool(getattr(scripted, "use_reduced_cg", False)),
        use_so3=bool(getattr(scripted, "use_so3", False)),
        use_agnostic_product=bool(getattr(scripted, "use_agnostic_product", False)),
        use_last_readout_only=bool(getattr(scripted, "use_last_readout_only", False)),
        distance_transform="None" if transform is None else transforms[transform.original_name],
        edge_irreps=irreps(getattr(scripted, "edge_irreps", None)),
        use_edge_irreps_first=bool(getattr(scripted, "use_edge_irreps_first", False)),
        radial_MLP=list(first.radial_MLP), radial_type=bases[radial.bessel_fn.original_name],
        heads=heads, readout_cls=block_class(readout, "readout"),
        keep_last_layer_irreps=len(interactions) > 1 and last_hidden != o3.Irreps(str(hidden[0])),
    )
    cls = modules.MACE
    scale_shift = getattr(scripted, "scale_shift", None)
    if scripted.original_name == "ScaleShiftMACE":
        cls = modules.ScaleShiftMACE
        kwargs.update(atomic_inter_scale=scale_shift.scale.tolist(), atomic_inter_shift=scale_shift.shift.tolist())
    # Options that the installed mace-torch does not know must have its behaviour by default.
    accepted = inspect.signature(modules.MACE.__init__).parameters
    defaults = {"use_reduced_cg": False, "use_so3": False, "use_agnostic_product": False,
                "use_last_readout_only": False, "distance_transform": "None", "edge_irreps": None,
                "use_edge_irreps_first": False, "radial_type": "bessel", "heads": ["Default"],
                "readout_cls": blocks.NonLinearReadoutBlock, "keep_last_layer_irreps": False}
    for name in list(kwargs):
        if name in accepted or name.startswith("atomic_inter_"):
            continue
        if name not in defaults or kwargs[name] != defaults[name]:
            raise UnsupportedModelError(f"the installed mace-torch cannot build a MACE with {name}={kwargs[name]!r}")
        del kwargs[name]
    with torch.random.fork_rng(devices=[]):
        raw = cls(**kwargs).to(dtype)
    if scale_shift is not None and scale_shift.original_name == "FakeScaleShift":
        # metatrain moved a pretrained backbone's scale and shift to its external calibration.
        from metatrain.experimental.mace.modules.scale_shift import FakeScaleShift

        raw.scale_shift = FakeScaleShift()
    elif scale_shift is not None and scale_shift.original_name != "ScaleShiftBlock":
        raise UnsupportedModelError(f"unsupported metatrain MACE scale_shift {scale_shift.original_name!r}")
    try:
        raw.load_state_dict(scripted.state_dict(), strict=True)
    except RuntimeError as exc:
        raise UnsupportedModelError(f"the metatomic archive's MACE state does not match a mace-torch "
                                    f"{cls.__name__} rebuilt from its settings: {exc}") from exc
    raw.eval()
    _compare_backbones(raw, scripted, head_index)
    return raw


def _compare_backbones(raw, scripted, head_index):
    """Check the rebuilt backbone against the scripted one on a dense periodic probe cell."""
    import numpy as np
    import torch
    from ase.neighborlist import primitive_neighbor_list

    from .mace_export import UnsupportedModelError

    species = scripted.atomic_numbers.tolist()
    dtype = scripted.atomic_energies_fn.atomic_energies.dtype
    r_max = float(scripted.r_max)
    rng = np.random.default_rng(548)
    n = len(species) + 3
    # A triclinic cell slightly larger than the cutoff: periodic images, every element and,
    # with this density, short pairs that activate ZBL repulsion.
    cell = np.diag([1.3, 1.2, 1.1]) * r_max + rng.uniform(-0.2, 0.2, (3, 3)) * r_max
    positions = rng.uniform(0, 1, (n, 3)) @ cell
    index = np.arange(n) % len(species)
    i, j, shifts = primitive_neighbor_list("ijS", [True] * 3, cell, positions, r_max)
    as_tensor = lambda array: torch.tensor(array, dtype=dtype)  # noqa: E731

    def graph():
        return {"positions": as_tensor(positions), "cell": as_tensor(cell),
                "node_attrs": torch.nn.functional.one_hot(torch.tensor(index), len(species)).to(dtype),
                "edge_index": torch.tensor(np.stack([i, j]), dtype=torch.long),
                "shifts": as_tensor(shifts @ cell), "unit_shifts": as_tensor(shifts),
                "batch": torch.zeros(n, dtype=torch.long), "ptr": torch.tensor([0, n]),
                "head": torch.tensor([head_index])}

    expected = scripted(graph(), training=False, compute_force=False)
    actual = raw(graph(), training=False, compute_force=False)
    tolerance = 1e-10 if dtype == torch.float64 else 1e-4
    for key in ("node_feats", "node_energy"):
        reference = expected[key].detach()
        difference = float((actual[key].detach() - reference).abs().max())
        if not difference <= tolerance * max(1.0, float(reference.abs().max())):
            raise UnsupportedModelError(f"the MACE rebuilt from the metatomic archive differs in {key} by "
                                        f"{difference:.3g}; the installed mace-torch may not reproduce it")