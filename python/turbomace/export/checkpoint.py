"""Export a trusted model file, including metatrain experimental.mace checkpoints."""

import contextlib
import os
import sys


@contextlib.contextmanager
def _jit_load_on_cpu(torch):
    """Make ``torch.jit.load`` default to ``map_location="cpu"`` while a checkpoint is unpickled (#621).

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
    """Export a local mace-torch model or metatrain MACE training checkpoint.

    Only load files you trust. This function unpickles the model on the CPU, including the TorchScript modules
    that e3nn generates, so a model saved on a GPU loads and exports on a machine without one (#621). A
    metatrain checkpoint requires the optional ``metatrain[mace]`` package at
    conversion time. The other arguments follow :func:`~turbomace.export.export_model`.
    """
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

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
        selected = [heads] if isinstance(heads, str) else list(heads) if heads is not None else None
        if head not in (None, "energy") or selected not in (None, ["energy"], ["all"]):
            raise UnsupportedModelError(f"metatrain supports only the energy head, got head={head!r}, "
                                        f"heads={heads!r}")
        if polar_pair_repulsion is not None:
            raise ValueError("polar_pair_repulsion applies to PolarMACE only")
        try:
            from metatrain.utils.io import model_from_checkpoint
        except ModuleNotFoundError as exc:
            raise ImportError("Install metatrain[mace] to read a metatrain MACE checkpoint") from exc
        return _export_metatrain(model_from_checkpoint(model, context="export").eval())
    metatomic = sys.modules.get("metatomic.torch")
    if isinstance(model, torch.jit.ScriptModule) and metatomic is not None and metatomic.is_atomistic_model(model):
        raise UnsupportedModelError("exporting a scripted metatomic .pt archive requires the original "
                                    "metatrain .ckpt training checkpoint")
    return export_model(model, head=head, polar_pair_repulsion=polar_pair_repulsion, heads=heads)


def _export_metatrain(model):
    import numpy as np
    import torch
    from ase import Atoms
    from mace.modules.radial import ZBLBasis
    from metatomic.torch import ModelOutput, systems_to_torch
    from metatrain.composition import CompositionModel
    from metatrain.scaler import Scaler

    from .mace_export import UnsupportedModelError, export_model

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
    if type(raw).__name__ not in ("MACE", "ScaleShiftMACE"):
        raise UnsupportedModelError(f"unsupported metatrain backbone {type(raw).__name__!r}")
    if not 0 <= model.mace_head_index < len(raw.heads):
        raise UnsupportedModelError(f"invalid metatrain backbone head index {model.mace_head_index} "
                                    f"for {raw.heads!r}")
    # A pretrained backbone can carry these modules independently of the options
    # used to construct a new backbone in metatrain.
    if model.hypers["pair_repulsion"] or hasattr(raw, "pair_repulsion"):
        pair = getattr(raw, "pair_repulsion_fn", None)
        if not hasattr(raw, "pair_repulsion") or type(pair) is not ZBLBasis:
            raise UnsupportedModelError("metatrain pair_repulsion requires the standard MACE ZBLBasis, "
                                        f"got {type(pair).__name__}")
    if model.hypers["use_embedding_readout"] or hasattr(raw, "embedding_readout"):
        raise UnsupportedModelError("unsupported metatrain MACE contribution 'embedding_readout'")
    if hasattr(raw, "joint_embedding"):
        inputs = list(getattr(raw, "embedding_specs", None) or {})
        raise UnsupportedModelError(f"unsupported metatrain MACE joint_embedding inputs {inputs!r}")
    for additive in model.additive_models:
        if type(additive) is not CompositionModel:
            raise UnsupportedModelError(f"unsupported metatrain additive model {type(additive).__name__!r}")
    if type(model.scaler) is not Scaler:
        raise UnsupportedModelError(f"unsupported metatrain scaler {type(model.scaler).__name__!r}")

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

    scales = system_values(model.scaler.get_scales(systems, outputs))
    if not np.all(scales == scales[0]):
        raise UnsupportedModelError("species-dependent metatrain energy scales are unsupported")
    baselines = np.zeros(len(species))
    for additive in model.additive_models:
        baselines += system_values(additive(systems, outputs))

    # metatrain maps one pretrained readout to energy. A backbone with several
    # heads must export this readout alone, even when it is not the default.
    program = export_model(raw, head=raw.heads[model.mace_head_index])
    program.meta.update(head="energy", heads=["energy"])
    energy = program.ops[-1]
    if (energy.attrs["scale"] != 1 or energy.attrs["shift"] != 0
            or np.any(program.tensors[energy.params["e0"]])):
        raise UnsupportedModelError("metatrain backbone contains internal energy offsets or scaling "
                                    "in addition to its external calibration")
    energy.attrs["scale"] = float(scales[0])
    program.tensors[energy.params["e0"]] = baselines
    return program
