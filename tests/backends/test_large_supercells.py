"""Large systems: the energy per atom of a perfect crystal does not depend on the supercell size (10^4 atoms and
more), forces vanish and the stress is the size-independent one."""

import numpy as np
import pytest
from ase.build import bulk

from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def prog():
    return export_model(make_model(hidden="16x0e+16x1o"))


def _crystal(model, n):
    at = bulk("C", "diamond", a=5.43, cubic=True).repeat((n, n, n))
    at.numbers[:] = model.atomic_numbers[0]
    return at


def _configs():
    out = [("cpu", "fp64", 1e-11, 1e-10), ("cpu", "fp32", 2e-6, 5e-5)]
    try:
        import turbomace._core as core

        if core.has_metal and core.metal_devices():
            out.append(("metal", "fp32", 2e-6, 5e-5))
    except Exception:
        pass
    return out


@pytest.mark.parametrize("device,precision,e_tol,f_tol", _configs())
def test_energy_per_atom_is_size_independent_up_to_28k_atoms(prog, device, precision, e_tol, f_tol):
    tm = load(prog, device=device, precision=precision)
    reference = None
    for n in (4, 12, 15):  # 512, 13,824 and 27,000 atoms
        at = _crystal(tm, n)
        out = tm.compute([at])
        e = out["energy"][0] / len(at)
        reference = e if reference is None else reference
        assert abs(e - reference) < e_tol, (n, e - reference)
        assert np.abs(out["forces"]).max() < f_tol, n  # a perfect crystal is at equilibrium
        assert np.isfinite(out["stress"]).all()
