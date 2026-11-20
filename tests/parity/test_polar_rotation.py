"""MACE-POLAR-1 rotation error of open-boundary systems, against mace-torch's own (#386).

graph_longrange's real-space electrostatics (``pbc=False``) evaluate each l = 1 multipole as point charges displaced
by a small ``delta`` along the lab-frame axes, so a model with atomic dipoles is not exactly rotationally invariant
there (ACEsuit/mace#1719). TurboMACE copies that formulation (``rs_charges`` in ``cpp/src/polar_common.hpp``) to match
mace-torch. These tests rotate isolated molecules and require TurboMACE's rotation error (the energy change and the
residual of the rotated forces) to equal mace-torch's. A mace-torch release that changes the real-space evaluation,
for example to the analytic l = 1 form discussed upstream, changes mace-torch's error and fails them: then follow it
in ``polar_common.hpp``, the CPU and CUDA ops and the reference executor. Charge-only models (l = 0) and periodic
structures rotated together with their cell must be invariant in both codes.

Slow. Each checkpoint is read from ``$TM_POLAR1S_MODEL``, ``$TM_POLAR1M_MODEL``, ``$TM_POLAR1L_MODEL`` (or
``~/.cache/mace/MACE-POLAR-1-{S,M,L}.model``) and skipped when absent. ``-s`` prints the measured errors.
"""

import os

import numpy as np
import pytest

from support.polar_cases import oracle_skip

_SKIP = oracle_skip()
SIZES = ("S", "M", "L")
PATHS = {s: os.environ.get(f"TM_POLAR1{s}_MODEL", os.path.expanduser(f"~/.cache/mace/MACE-POLAR-1-{s}.model"))
         for s in SIZES}


def _rotation(axis, degrees):
    """Rotation matrix about ``axis`` (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    t = np.radians(degrees)
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * k @ k


# 157 degrees as in ACEsuit/mace#1719 (about z and about the body diagonal), and two general rotations
ROTATIONS = [_rotation((0, 0, 1), 157.0), _rotation((1, 1, 1), 157.0), _rotation((1, -2, 0.5), 63.0),
             _rotation((0.3, 1, -0.7), 241.0)]


def _structures():
    """Open molecules (real-space path), one of them a cation doublet, and a periodic crystal (k-space path)."""
    from ase.build import bulk, molecule

    so2 = molecule("SO2")
    water = molecule("H2O")
    water.rattle(0.02, seed=4)
    ion = molecule("CH3CH2OH")
    ion.rattle(0.05, seed=2)
    ion.info.update(charge=1, spin=2)
    nacl = bulk("NaCl", "rocksalt", a=5.64) * (2, 2, 2)
    nacl.rattle(0.05, seed=1)
    return {"SO2": so2, "H2O": water, "C2H5OH+": ion, "NaCl": nacl}


def _rotated(at, rot):
    """``at`` rotated about the origin; a periodic cell rotates with it."""
    a = at.copy()
    a.info.update(at.info)
    a.positions = at.positions @ rot.T
    if a.cell.rank:
        a.set_cell(at.cell.array @ rot.T, scale_atoms=False)
    return a


def _evaluate(calc, at):
    a = at.copy()
    a.info.update(at.info)
    a.calc = calc
    return a.get_potential_energy(), a.get_forces()


def _errors(calc, at):
    """Per rotation: E(rotated) - E, and F(rotated) - F rotated."""
    e0, f0 = _evaluate(calc, at)
    out = []
    for rot in ROTATIONS:
        e, f = _evaluate(calc, _rotated(at, rot))
        out.append((e - e0, f - f0 @ rot.T))
    return out


@pytest.fixture(scope="module", params=SIZES)
def checkpoint(request):
    """(size, exported program, structures, mace-torch's errors per structure)."""
    size = request.param
    if _SKIP:
        pytest.skip(_SKIP)
    if not os.path.exists(PATHS[size]):
        pytest.skip(f"set TM_POLAR1{size}_MODEL to the MACE-POLAR-1-{size} checkpoint")
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    mc = MACECalculator(model_paths=PATHS[size], device="cpu", default_dtype="float64", model_type="PolarMACE")
    prog = export_model(mc.models[0])
    structs = _structures()
    return size, prog, structs, {name: _errors(mc, at) for name, at in structs.items()}


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_rotation_error_matches_mace_torch(checkpoint, device):
    """fp64, exact radial MLP: TurboMACE's rotation error equals mace-torch's for every structure and rotation; it is
    zero for periodic structures and charge-only models, and present for open molecules with l = 1 multipoles."""
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    size, prog, structs, ref = checkpoint
    lmax = prog.meta["polar"]["multipoles_l"]
    tc = TurboMACECalculator(load(prog, device=device, precision="fp64", radial="exact"))
    largest = 0.0
    for name, at in structs.items():
        for k, ((de_m, df_m), (de_t, df_t)) in enumerate(zip(ref[name], _errors(tc, at))):
            print(f"MACE-POLAR-1-{size} (l={lmax}) {device} {name} rotation {k}: mace-torch dE {de_m:+.3e} eV, "
                  f"max |dF| {np.abs(df_m).max():.3e} eV/A; TurboMACE dE {de_t:+.3e} eV, "
                  f"max |dF| {np.abs(df_t).max():.3e} eV/A")
            msg = (f"{name}, rotation {k}: TurboMACE's rotation error no longer matches mace-torch's. If mace-torch "
                   "changed its open-boundary l = 1 evaluation, follow it (#386)")
            assert abs(de_t - de_m) < 1e-9, msg
            assert np.abs(df_t - df_m).max() < 1e-8, msg
            if lmax == 0 or all(at.pbc):
                assert abs(de_m) < 1e-9 * len(at) and np.abs(df_m).max() < 1e-8, f"{name} should be invariant"
            else:
                largest = max(largest, abs(de_m))
    if lmax >= 1:  # at least ten times the matching tolerance (MACE-POLAR-1-S: 3e-8 eV), so the match means something
        assert largest > 1e-8, "no rotation error on open molecules: the check above did not exercise it"
