"""macOS source installs must share LLVM OpenMP with an installed PyTorch wheel."""

import sys
from importlib.util import find_spec

import pytest

from support.process_helpers import python_env, run_python


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS dynamic loader")
@pytest.mark.parametrize("first", ["torch", "turbomace"])
def test_two_thread_cpu_model_shares_openmp(first):
    if find_spec("torch") is None:
        pytest.skip("requires torch")
    run_python("""
import importlib, json, sys
from pathlib import Path

importlib.import_module(sys.argv[1])
import torch
import turbomace
from ase import Atoms
from turbomace._openmp import loaded_openmp_images
from turbomace_doctor._probe import DATA

data = Path(DATA)
case = json.loads((data / "doctor.json").read_text())
atoms = Atoms(numbers=case["numbers"], positions=case["positions"], cell=case["cell"], pbc=case["pbc"])
torch.set_num_threads(2)
torch.ones(32768).sum()
images = loaded_openmp_images()
assert len(images) == 1, images
model = turbomace.load(data / "doctor.tmace", device="cpu", precision="fp64", num_threads=2)
energy = float(model.compute(atoms)["energy"])
assert abs(energy - case["energy"]) < 1e-8, energy
assert loaded_openmp_images() == images
""", first, env=python_env(remove=("KMP_DUPLICATE_LIB_OK",)))
