"""Exporter + torch reference executor vs mace-torch. The reference executor is the FD-checked oracle of the
Chebyshev variant's forces and stress (mace-torch's Chebyshev basis has no autograd); exporter and engine together are
checked on every variant in tests/qualification/test_q1_parity.py."""

import numpy as np
import pytest

from support.model_cases import ENERGY_ONLY, variant_export
from support.process_helpers import python_env, run_python
from turbomace.program import Program
from turbomace.reference.executor import compute


def check_fd_forces(prog, o, r, h=1e-5, n_check=4):
    """Forces = -dE/dx by central finite differences (reference executor)."""
    for a in range(n_check):
        for k in range(3):
            pos = o["positions"].copy()
            e = []
            for sgn in (1, -1):
                p = pos.copy()
                p[a, k] += sgn * h
                e.append(compute(prog, p, o["species"], o["edge_index"], o["unit_shifts"],
                                 o["cell"], o["batch"], o["n_systems"])["energy"].sum())
            fd = -(e[0] - e[1]) / (2 * h)
            assert abs(fd - r["forces"][a, k]) < 1e-6 * max(1.0, abs(fd)), (a, k, fd)


@pytest.mark.parametrize("name", ["residual", "chebyshev_basis"])
def test_reference_matches_mace(name, tmp_path, variant_cases):
    for prog, o in variant_cases(name):
        path = tmp_path / f"{name}.tmace"
        prog.save(str(path))
        prog = Program.load(str(path))
        r = compute(prog, o["positions"], o["species"], o["edge_index"], o["unit_shifts"],
                    o["cell"], o["batch"], o["n_systems"], features=o["features"])
        n_atoms = np.bincount(o["batch"])
        # absolute tolerances, scaled up only for models with huge outputs
        se = max(1.0, np.abs(o["energy"] / n_atoms).max())
        sf = max(1.0, np.abs(o["forces"]).max())
        ss = max(1.0, np.abs(o["stress"][:2]).max())
        assert np.abs((o["energy"] - r["energy"]) / n_atoms).max() < 1e-10 * se
        if name in ENERGY_ONLY:
            check_fd_forces(prog, o, r)
            continue
        assert np.abs(o["forces"] - r["forces"]).max() < 1e-9 * sf
        assert np.abs(o["stress"][:2] - r["stress"][:2]).max() < 1e-10 * ss  # periodic


FRESH = """
import sys, torch
from ase import Atoms
from turbomace.bloch import force_constants
allowed = getattr(torch.serialization, "get_safe_globals", list)
if sys.argv[2] == "True":
    torch.serialization.add_safe_globals([slice])
before = set(allowed())
force_constants(sys.argv[1], Atoms("HO", positions=[[0, 0, 0], [1, 1, 1]], cell=[3, 3, 3], pbc=True), [[0, 0, 0]])
assert set(allowed()) == before
"""


@pytest.mark.parametrize("allowed", [False, True])
def test_a_fresh_process_needs_no_override_of_weights_only_loading(allowed, tmp_path):
    """e3nn 0.4 unpickles its own constants on import, which PyTorch 2.6 refuses by default. The tests run with
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD, a user's process does not. PyTorch's allowed globals stay the caller's."""
    if allowed and not hasattr(__import__("torch").serialization, "add_safe_globals"):
        pytest.skip("PyTorch without allowed globals")
    variant_export("residual").save(tmp_path / "model.tmace")
    run_python(FRESH, tmp_path / "model.tmace", allowed, env=python_env(remove=["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]))
