"""Model files through ``turbomace.export.checkpoint``: metatrain checkpoints and their exported metatomic oracles, and
mace-torch checkpoints saved on a GPU.

A mace-torch checkpoint saved on a GPU exports to the same bytes as the model saved on the CPU. e3nn's code-generated
modules rebuild themselves with ``torch.jit.load``, which ignores ``torch.load``'s ``map_location``: the checkpoint
loaded split between the CPU and the GPU (device mismatch in the export) or, with no GPU visible, did not load at all.
"""

import os
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import write

from support.devices import requires_cuda
from turbomace.export import UnsupportedModelError, export_model, export_model_file
from turbomace.export.checkpoint import _jit_load_on_cpu
from turbomace.export.cli import main


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    pytest.importorskip("metatrain.experimental.mace")
    from omegaconf import OmegaConf

    path = tmp_path_factory.mktemp("metatrain")
    structures = []
    for displacement, reference in [(0.0, -9.0), (0.1, -8.0), (0.2, -6.0)]:
        atoms = Atoms("HHO", positions=[[1, 1, 1], [1, 2 + displacement, 1], [2, 1, 1]],
                      cell=[6, 6, 6], pbc=True)
        atoms.info["energy"] = reference
        structures.append(atoms)
    write(path / "tiny.xyz", structures)
    dataset = {"systems": {"read_from": str(path / "tiny.xyz"), "length_unit": "angstrom"},
               "targets": {"energy": {"unit": "eV", "forces": False, "stress": False}}}
    options = {
        "base_precision": 64, "device": "cpu", "seed": 7,
        "architecture": {
            "name": "experimental.mace",
            "model": {"r_max": 3.0, "hidden_irreps": "4x0e + 4x1o", "MLP_irreps": "4x0e",
                      "num_interactions": 2, "max_ell": 1, "correlation": 2, "radial_MLP": [4]},
            "training": {"num_epochs": 1, "batch_size": 1, "num_workers": 0,
                         "atomic_baseline": {"energy": {1: -2.0, 8: -4.0}}},
        },
        "training_set": dataset, "validation_set": dataset,
    }
    OmegaConf.save(OmegaConf.create(options), path / "options.yaml")
    # Isolate the trainer's random seeds, default dtype and outputs. The
    # composition/scaler pre-fits select their own DataLoader worker count.
    train = dedent("""
        import multiprocessing
        from pathlib import Path
        import torch
        from metatrain.cli.train import train_model
        from omegaconf import OmegaConf
        from turbomace._testing import make_model
        import metatrain.experimental.mace.trainer as mace_trainer
        multiprocessing.cpu_count = lambda: 1
        # metatrain 2026.4.1 builds mace-torch's optimizer options without two fields that
        # mace-torch 0.3.15 and later read; fill in mace-torch's defaults (no freezing, unit
        # learning-rate factors). Training only: the exported models are unaffected.
        params_options = mace_trainer.get_params_options
        def params_options_with_defaults(args, model):
            for name, default in (("lr_params_factors", "{}"), ("freeze", None)):
                if not hasattr(args, name):
                    setattr(args, name, default)
            return params_options(args, model)
        mace_trainer.get_params_options = params_options_with_defaults
        train_model(OmegaConf.load("options.yaml"), output="model.pt")
        options = OmegaConf.load("options.yaml")
        options.architecture.model.pair_repulsion = True
        Path("zbl-run").mkdir()
        train_model(options, output="zbl.pt", checkpoint_dir="zbl-run")

        # metatrain's foundation export recipe wraps the existing model with zero epochs.
        # The second readout has different weights, offsets and scale from the first.
        torch.set_default_dtype(torch.float64)
        backbone = make_model(hidden="4x0e + 4x1o", mlp="4x0e", max_ell=1, r_max=3.0,
                              num_interactions=2, correlation=2, zs=(1, 6, 8), heads=["base", "custom"],
                              pair_repulsion=True)
        torch.save(backbone, "backbone.model")
        options = OmegaConf.load("options.yaml")
        options.architecture.model = {"mace_model": "backbone.model", "mace_head_name": "custom",
                                      "mace_head_target": "energy"}
        options.architecture.training.num_epochs = 0
        del options.architecture.training.atomic_baseline
        Path("pretrained-run").mkdir()
        train_model(options, output="pretrained.pt", checkpoint_dir="pretrained-run")
        Path("backbone.model").rename("unused-original.model")
    """)
    subprocess.run([sys.executable, "-c", train], cwd=path, check=True)
    return path


def test_eager_file_with_broken_metatomic(tmp_path, monkeypatch):
    import builtins
    import torch
    from turbomace._testing import make_model

    eager = make_model(hidden="4x0e + 4x1o", max_ell=1, num_interactions=1, correlation=2)
    path = tmp_path / "model.pt"
    torch.save(eager, path)
    real_import = builtins.__import__

    def broken_optional_import(name, *args, **kwargs):
        if name == "metatomic.torch":
            raise OSError("incompatible metatomic native library")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_optional_import)
    assert export_model_file(path).meta["atomic_numbers"] == eager.atomic_numbers.tolist()
    # Truncate the zip directory. The underlying Torch archive error must reach the caller.
    path.write_bytes(path.read_bytes()[:100])
    with pytest.raises(RuntimeError, match="PytorchStreamReader"):
        export_model_file(path)


def test_checkpoints_of_other_architectures_and_heads_are_refused(tmp_path, monkeypatch):
    """A metatrain checkpoint is checked before metatrain is imported; without metatrain the error says what to
    install."""
    import torch

    path = tmp_path / "model.ckpt"
    torch.save({"architecture_name": "soap_bpnn"}, path)
    with pytest.raises(UnsupportedModelError, match="unsupported metatrain architecture 'soap_bpnn'"):
        export_model_file(path)
    torch.save({"architecture_name": "experimental.mace"}, path)
    with pytest.raises(UnsupportedModelError, match="metatrain supports only the energy head, got head='a'"):
        export_model_file(path, head="a")
    with pytest.raises(UnsupportedModelError, match=r"heads=\['energy', 'b'\]"):
        export_model_file(path, heads=["energy", "b"])
    with pytest.raises(ValueError, match="polar_pair_repulsion applies to PolarMACE only"):
        export_model_file(path, heads="energy", polar_pair_repulsion=True)
    monkeypatch.setitem(sys.modules, "metatrain", None)  # as if metatrain were not installed
    with pytest.raises(ImportError, match=r"Install metatrain\[mace\] to read a metatrain MACE checkpoint"):
        export_model_file(path, head="energy", heads="all")


def test_metatomic_files_without_metatrain(tmp_path, monkeypatch):
    """A file that needs metatomic's native classes, and a metatomic archive, without a working metatrain."""
    from types import SimpleNamespace

    import torch
    from turbomace.export import checkpoint

    def unregistered(torch_module, path):
        raise RuntimeError("Tried to deserialize class __torch__.torch.classes.metatomic.System, but it is unknown")

    monkeypatch.setattr(checkpoint, "_load_on_cpu", unregistered)
    monkeypatch.setitem(sys.modules, "metatomic", None)
    monkeypatch.setitem(sys.modules, "metatomic.torch", None)
    with pytest.raises(ImportError, match=r"Install a working metatrain\[mace\] to read a metatrain MACE checkpoint"):
        export_model_file(tmp_path / "model.pt")
    archive = torch.jit.script(torch.nn.Identity())
    monkeypatch.setattr(checkpoint, "_load_on_cpu", lambda torch_module, path: archive)
    monkeypatch.setitem(sys.modules, "metatomic.torch", SimpleNamespace(is_atomistic_model=lambda m: m is archive))
    monkeypatch.setitem(sys.modules, "metatrain", None)
    with pytest.raises(UnsupportedModelError, match="metatrain supports only the energy head"):
        export_model_file(tmp_path / "model.pt", heads=["a", "b"])
    with pytest.raises(ImportError, match=r"Install metatrain\[mace\] to read a metatomic MACE archive"):
        export_model_file(tmp_path / "model.pt")


def _dense_cell(formula):
    """Twice ``formula`` in a triclinic cell close to the 3 Å cutoff: many periodic images and short bonds."""
    rng = np.random.default_rng(548)
    cell = np.array([[3.4, 0, 0], [0.6, 3.1, 0], [-0.4, 0.5, 3.3]])
    positions = []
    while len(positions) < 2 * len(formula):
        trial = rng.uniform(0, 1, 3) @ cell
        atoms = Atoms(positions=[*positions, trial], cell=cell, pbc=True)
        if len(positions) == 0 or atoms.get_distances(len(positions), range(len(positions)), mic=True).min() > 0.5:
            positions.append(trial)
    return Atoms(2 * formula, positions=positions, cell=cell, pbc=True)


@pytest.mark.parametrize("source", ["ckpt", "pt"])
@pytest.mark.parametrize("stem, formula", [("model", "HOO"), ("zbl", "HOO"), ("pretrained", "HCO")])
def test_checkpoint_matches_metatomic(checkpoint, stem, formula, source):
    from mace.tools.torch_tools import default_dtype
    from metatomic_ase import MetatomicCalculator
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    # The training checkpoint and the standalone scripted archive both convert.
    output = checkpoint / f"{stem}-{source}.tmace"
    main([str(checkpoint / f"{stem}.{source}"), "-o", str(output)])
    reference = MetatomicCalculator(checkpoint / f"{stem}.pt")
    candidate = TurboMACECalculator(load(output, radial="exact", head="energy"))
    # Held-out stoichiometry, including a pretrained element absent from the fitting
    # set, checks element baselines. A short H–O bond activates ZBL in both the scratch
    # and inherited backbones. A second neighbour interacts across a periodic boundary.
    # The dense triclinic cell adds many periodic images and further short bonds.
    cells = [Atoms(formula, positions=[[0.2, 1, 1], [2.9, 1.2, 1.4], [0.76, 1.08, 1.05]],
                   cell=[4, 5, 6], pbc=True), _dense_cell(formula)]
    for atoms in cells:
        atoms.calc = reference
        # The public ZBL module multiplies integer atomic numbers by a Python float,
        # which uses the default torch dtype even for an fp64 metatomic model.
        with default_dtype("float64"):
            expected = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
        atoms.calc = candidate
        actual = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
        print(f"{stem}.{source} {len(atoms)} atoms: |dE| {abs(actual[0] - expected[0]):.3g} eV, "
              f"max |dF| {np.abs(actual[1] - expected[1]).max():.3g} eV/A, "
              f"max |dS| {np.abs(actual[2] - expected[2]).max():.3g} eV/A^3")
        assert actual[0] == pytest.approx(expected[0], rel=0, abs=1e-10 * len(atoms))
        np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=1e-9)
        np.testing.assert_allclose(actual[2], expected[2], rtol=0, atol=1e-10)


@pytest.mark.parametrize("stem", ["model", "zbl", "pretrained"])
def test_archive_program_matches_checkpoint(checkpoint, stem):
    # The archive's rebuilt backbone and scripted calibration give the checkpoint's program.
    archive, original = export_model_file(checkpoint / f"{stem}.pt"), export_model_file(checkpoint / f"{stem}.ckpt")
    assert archive.meta == original.meta
    assert [(op.op, op.inputs, op.output, op.attrs, op.params) for op in archive.ops] == \
        [(op.op, op.inputs, op.output, op.attrs, op.params) for op in original.ops]
    assert archive.tensors.keys() == original.tensors.keys()
    for name, values in original.tensors.items():
        np.testing.assert_array_equal(archive.tensors[name], values, err_msg=name)


def test_archive_reconstruction_is_checked(checkpoint, monkeypatch):
    import functools

    from mace import modules

    build = modules.MACE.__init__

    @functools.wraps(build)
    def misread(self, *args, **kwargs):
        # A setting that changes no archived tensor shape, so only the numerical check sees it.
        kwargs["avg_num_neighbors"] *= 1.01
        build(self, *args, **kwargs)

    monkeypatch.setattr(modules.MACE, "__init__", misread)
    with pytest.raises(UnsupportedModelError, match="rebuilt from the metatomic archive differs in node_feats"):
        export_model_file(checkpoint / "model.pt")


def test_unsupported_archive_components(checkpoint):
    from types import SimpleNamespace

    import torch
    from metatomic.torch import load_atomistic_model
    from turbomace.export.checkpoint import _export_metatomic

    archive = load_atomistic_model(checkpoint / "model.pt")
    scripted = archive.module
    energy_head = dict(scripted.heads.named_children())["energy"]
    composition = dict(scripted.additive_models.named_children())["0"]

    def proxy(heads=None, additive_models=None, modules=()):
        # The archive's scripted children, regrouped as an archive with other components would hold them.
        module = SimpleNamespace(original_name="MetaMACE", layouts=scripted.layouts, scaler=scripted.scaler,
                                 mace_model=scripted.mace_model, mace_head_index=scripted.mace_head_index,
                                 heads=heads or torch.nn.ModuleDict({"energy": energy_head}),
                                 additive_models=additive_models or torch.nn.ModuleList([composition]))
        return SimpleNamespace(module=module, capabilities=archive.capabilities, modules=lambda: list(modules))

    _export_metatomic(proxy())  # the regrouped archive itself converts
    # named_children() lists a module once, so the extra head must be another scripted module.
    with pytest.raises(UnsupportedModelError, match="polarization"):
        _export_metatomic(proxy(heads=torch.nn.ModuleDict({"energy": energy_head, "polarization": composition})))
    with pytest.raises(UnsupportedModelError, match="additive model 'Scaler'"):
        _export_metatomic(proxy(additive_models=torch.nn.ModuleList([composition, scripted.scaler])))
    with pytest.raises(UnsupportedModelError, match="charge"):
        _export_metatomic(proxy(modules=[SimpleNamespace(requested_inputs=lambda: {"charge": None})]))


def test_unsupported_archive_and_head(checkpoint, tmp_path):
    from metatrain.utils.io import load_model

    for name in ("model.pt", "model.ckpt"):
        with pytest.raises(UnsupportedModelError, match="magnetic"):
            export_model_file(checkpoint / name, head="magnetic")
    # A metatomic archive of another metatrain model, here the fitted composition baseline alone.
    model = load_model(checkpoint / "model.ckpt").eval()
    model.additive_models[0].export().save(str(tmp_path / "composition.pt"))
    with pytest.raises(UnsupportedModelError, match="unsupported metatomic model 'CompositionModel'"):
        export_model_file(tmp_path / "composition.pt")
    # An archive is checked from its own capabilities, here a model trained in nanometres.
    model = load_model(checkpoint / "model.ckpt").eval()
    model.dataset_info.length_unit = "nm"
    model.export().save(str(tmp_path / "nm.pt"))
    with pytest.raises(UnsupportedModelError, match="'nm'"):
        export_model_file(tmp_path / "nm.pt")


def test_unsupported_model_components(checkpoint):
    import torch
    from metatrain.utils.io import load_model
    from turbomace.export.checkpoint import _export_metatrain

    model = load_model(checkpoint / "model.ckpt").eval()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model.dataset_info, "length_unit", "nm")
        with pytest.raises(UnsupportedModelError, match="nm"):
            _export_metatrain(model)
    # The checkpoint's scratch-construction options do not describe modules
    # inherited from a pretrained backbone.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model.mace_model, "pair_repulsion", torch.nn.Identity(), raising=False)
        patch.setattr(model.mace_model, "pair_repulsion_fn", torch.nn.Identity(), raising=False)
        with pytest.raises(UnsupportedModelError, match="pair_repulsion.*Identity"):
            _export_metatrain(model)
    model.heads["polarization"] = torch.nn.Identity()
    with pytest.raises(UnsupportedModelError, match="polarization"):
        _export_metatrain(model)
    del model.heads["polarization"]
    model.additive_models.append(torch.nn.Identity())
    with pytest.raises(UnsupportedModelError, match="Identity"):
        _export_metatrain(model)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model.additive_models[-1], "requested_inputs", lambda: {"charge": None}, raising=False)
        with pytest.raises(UnsupportedModelError, match="charge"):
            _export_metatrain(model)


def test_export_without_torchscript_explains_how_to_convert(monkeypatch, tmp_path):
    """PyTorch 2.16 removed torch.jit.load. Fail before reading even a trusted file."""
    monkeypatch.delattr(torch.jit, "load")
    with pytest.raises(ImportError, match=r"torch\.jit\.load.*torch>=2\.3,<2\.16.*\.tmace") as exc:
        export_model_file(tmp_path / "unread.model")
    assert str(torch.__version__) in str(exc.value)


def test_jit_load_defaults_to_cpu_and_keeps_explicit_location(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.jit, "load", lambda f, map_location=None, *a, **k: calls.append(map_location))
    with _jit_load_on_cpu(torch):
        torch.jit.load("buffer")
        torch.jit.load("buffer", map_location="cuda:1")
    assert calls == ["cpu", "cuda:1"]


def test_jit_load_restored_after_error():
    original = torch.jit.load
    with pytest.raises(RuntimeError, match="unpickling failed"), _jit_load_on_cpu(torch):
        assert torch.jit.load is not original
        raise RuntimeError("unpickling failed")
    assert torch.jit.load is original


@pytest.mark.cuda
@requires_cuda
def test_gpu_checkpoint_exports_like_cpu(tmp_path):
    from support.helpers import make_model  # (imported here: it makes float64 torch's default dtype)

    model = make_model(heads=["a", "b"])
    assert any(getattr(m, "__codegen__", None) for m in model.modules())  # the e3nn TorchScript modules
    torch.save(model, tmp_path / "cpu.model")
    torch.save(model.to("cuda"), tmp_path / "gpu.model")
    export_model_file(tmp_path / "cpu.model", head="a").save(tmp_path / "cpu.tmace")
    reference = (tmp_path / "cpu.tmace").read_bytes()

    # GPU visible: the file loads on the CPU, code-generated modules included.
    export_model_file(tmp_path / "gpu.model", head="a").save(tmp_path / "gpu.tmace")
    assert (tmp_path / "gpu.tmace").read_bytes() == reference

    # A model passed in while on the GPU is moved to the CPU.
    on_gpu = torch.load(tmp_path / "cpu.model", weights_only=False).to("cuda")
    export_model(on_gpu, head="a").save(tmp_path / "in_memory.tmace")
    assert (tmp_path / "in_memory.tmace").read_bytes() == reference
    assert {t.device.type for t in on_gpu.state_dict().values()} == {"cpu"}

    # No GPU visible: the command line exports the GPU checkpoint in a fresh process.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
    subprocess.run([sys.executable, "-m", "turbomace.export.cli", str(tmp_path / "gpu.model"),
                    "-o", str(tmp_path / "no_gpu.tmace"), "--head", "a"], env=env, check=True, capture_output=True)
    assert (tmp_path / "no_gpu.tmace").read_bytes() == reference
