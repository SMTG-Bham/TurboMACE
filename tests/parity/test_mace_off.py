"""MACE-OFF23 checkpoints against mace-torch (energy, forces, stress) on water and organic molecules.

Needs the checkpoints (MACE-OFF23_small.model, MACE-OFF23_medium.model) in ``$TM_MACE_OFF_DIR``; skipped
otherwise. Tolerances are the spline-mode targets used elsewhere: fp64 1e-6 eV/atom and 1e-4 eV/A (the spline
tables are the only approximation), fp32 2e-5 eV/atom and 5e-4 eV/A.
"""

import os

import numpy as np
import pytest

from support.molecules import organic_molecules, water_box
from turbomace import _core

pytestmark = pytest.mark.slow

DIR = os.environ.get("TM_MACE_OFF_DIR", "")
SIZES = [s for s in ("small", "medium") if os.path.exists(os.path.join(DIR, f"MACE-OFF23_{s}.model"))]


def _oracle(path, atoms):
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
    a = atoms.copy()
    a.calc = calc
    out = {"energy": a.get_potential_energy(), "forces": a.get_forces()}
    if a.pbc.all():
        out["stress"] = a.get_stress(voigt=False)
    return out


@pytest.mark.skipif(not SIZES, reason="set TM_MACE_OFF_DIR to a directory with the MACE-OFF23 checkpoints")
@pytest.mark.parametrize("size", SIZES or ["small"])
def test_mace_off_matches_mace_torch(size, tmp_path):
    from turbomace import load
    from turbomace.export.mace_export import export_model

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    path = os.path.join(DIR, f"MACE-OFF23_{size}.model")
    import torch

    tmace = str(tmp_path / f"off_{size}.tmace")
    export_model(torch.load(path, map_location="cpu", weights_only=False)).save(tmace)
    structures = {"water": water_box(), "organics": organic_molecules(), "cluster": organic_molecules(pbc=False)}
    configs = [("cpu", "fp64", 1e-6, 1e-4)]
    if _core.has_cuda and torch.cuda.is_available():
        configs += [("cuda", "fp64", 1e-6, 1e-4), ("cuda", "fp32", 2e-5, 5e-4)]
    for name, atoms in structures.items():
        ref = _oracle(path, atoms)
        n = len(atoms)
        for device, precision, tol_e, tol_f in configs:
            tm = load(tmace, device=device, precision=precision)
            out = tm.compute(atoms, stress=bool(atoms.pbc.all()))
            de = abs(float(out["energy"]) - ref["energy"]) / n
            df = np.abs(np.asarray(out["forces"]) - ref["forces"]).max()
            print(f"OFF-{size} {name} {device} {precision}: dE/atom {de:.2e} eV, max dF {df:.2e} eV/A")
            assert de <= tol_e, (name, device, precision, de)
            assert df <= tol_f, (name, device, precision, df)
            if "stress" in ref:
                ds = np.abs(np.asarray(out["stress"]).reshape(3, 3) - ref["stress"]).max()
                print(f"    stress {ds:.2e} eV/A^3")
                assert ds <= 10 * tol_e, (name, device, precision, ds)
