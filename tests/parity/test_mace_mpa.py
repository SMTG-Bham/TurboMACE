"""MACE-MPA-0 medium (density-normalised blocks, Agnesi transform, ZBL) against mace-torch.

Needs the checkpoint (``mace_mp(model="medium-mpa-0")`` caches it as ``macempa0mediummodel``) at
``$TM_MPA0_MODEL``; skipped otherwise. Rattled SrTiO3 (135 atoms) with energy, forces and stress; tolerances as
in ``test_mace_off.py``: fp64 1e-6 eV/atom and 1e-4 eV/A, fp32 2e-5 eV/atom and 5e-4 eV/A. Measured on the A100
node (#23 density): fp64 1.3e-10 eV/atom and 1.4e-7 eV/A on CPU and CUDA, fp32 below 2.8e-7 and 3e-6.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

PATH = os.environ.get("TM_MPA0_MODEL", "")
DEVICES = [("cpu", "fp64"), ("cpu", "fp32"),
           pytest.param("cuda", "fp64", marks=pytest.mark.cuda), pytest.param("cuda", "fp32", marks=pytest.mark.cuda)]


@pytest.fixture(scope="module")
def mpa0():
    if not os.path.exists(PATH):
        pytest.skip("set TM_MPA0_MODEL to the MACE-MPA-0 medium checkpoint")
    import torch
    from turbomace.export.mace_export import export_model

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
    from memory_breakdown import perovskite

    model = torch.load(PATH, map_location="cpu", weights_only=False).double()
    atoms = perovskite(3)
    from mace.calculators import MACECalculator

    calc = MACECalculator(models=[model], device="cpu", default_dtype="float64")
    atoms.calc = calc
    ref = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(voigt=False))
    atoms.calc = None
    return export_model(model), atoms, ref


@pytest.mark.parametrize("device,precision", DEVICES)
def test_mpa0_against_mace(mpa0, device, precision):
    from turbomace import load

    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
    prog, atoms, (e0, f0, w0) = mpa0  # w0: stress, eV/A^3
    tm = load(prog, device=device, precision=precision)
    r = tm.compute(atoms)
    e_tol, f_tol = (1e-6, 1e-4) if precision == "fp64" else (2e-5, 5e-4)
    assert abs(float(np.sum(r["energy"])) - e0) / len(atoms) < e_tol
    assert np.abs(np.asarray(r["forces"]) - f0).max() < f_tol
    assert np.abs(np.asarray(r["stress"]).reshape(3, 3) - w0).max() <= 10 * e_tol
