"""A three-step metatrain fit and its exported metatomic oracle (#548)."""

import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from turbomace.export import UnsupportedModelError, export_model_file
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
        from metatrain.cli.train import train_model
        from omegaconf import OmegaConf
        multiprocessing.cpu_count = lambda: 1
        train_model(OmegaConf.load("options.yaml"), output="model.pt")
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


def test_checkpoint_matches_metatomic(checkpoint):
    from metatomic_ase import MetatomicCalculator
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    main([str(checkpoint / "model.ckpt"), "-o", str(checkpoint / "model.tmace")])
    reference = MetatomicCalculator(checkpoint / "model.pt")
    candidate = TurboMACECalculator(load(checkpoint / "model.tmace", radial="exact", head="energy"))
    # A different stoichiometry catches misordered element baselines. Use an
    # interacting periodic image so the independent stress comparison is nonzero.
    atoms = Atoms("HOO", positions=[[0.2, 1, 1], [2.9, 1.2, 1.4], [0.6, 2, 1.2]],
                  cell=[4, 5, 6], pbc=True)
    atoms.calc = reference
    expected = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
    atoms.calc = candidate
    assert atoms.get_potential_energy() == pytest.approx(expected[0], rel=0, abs=1e-10 * len(atoms))
    np.testing.assert_allclose(atoms.get_forces(), expected[1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(atoms.get_stress(), expected[2], rtol=0, atol=1e-10)


def test_unsupported_archive_and_head(checkpoint):
    with pytest.raises(UnsupportedModelError, match="original metatrain .ckpt"):
        export_model_file(checkpoint / "model.pt")
    with pytest.raises(UnsupportedModelError, match="magnetic"):
        export_model_file(checkpoint / "model.ckpt", head="magnetic")


def test_unsupported_model_components(checkpoint):
    import torch
    from metatrain.utils.io import load_model
    from turbomace.export.checkpoint import _export_metatrain

    model = load_model(checkpoint / "model.ckpt").eval()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model.dataset_info, "length_unit", "nm")
        with pytest.raises(UnsupportedModelError, match="nm"):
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
