"""Per-atom virials of the CPU and CUDA engines (#429, for LAMMPS compute stress/atom).

engine.set_atom_virial_output(ptr) makes the calls write [N][9] float64: each edge's vec (x) dE/dvec, symmetrised,
half at its sender and half at its receiver, in the caller's atom order. That is mace-torch's convention
(compute_atomic_stresses: atomic_virials, which carry the opposite sign), so the engines must match mace-torch on a
periodic structure (a residual and an attention model), sum to the stress times the volume, and on CUDA give the
same values with receiver tiles, per-tile geometry or not (the tiles add both halves). Polar models refuse.
"""
import numpy as np
import pytest

from turbomace import _core

DEVICES = ["cpu"] + (["cuda"] if _core.has_cuda else [])


def _cuda_ok():
    import torch

    return _core.has_cuda and torch.cuda.is_available()


@pytest.fixture(scope="module")
def models():
    import torch

    from support.helpers import make_model
    from support.model_cases import VARIANTS as MODELS
    from turbomace.export.mace_export import export_model

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = {}
        for kind in ("residual", "att"):
            m = make_model(**MODELS[kind])
            out[kind] = (m, export_model(m))
        yield out
    finally:
        torch.set_default_dtype(old)


def _structure(reps=1):
    from support.lammps_helpers import lammps_structure

    return lammps_structure() * (reps, reps, reps)


def _mace(model, atoms):
    """mace-torch's per-atom dE/dstrain shares (minus its atomic_virials), [N][3][3]."""
    import torch

    from support.helpers import mace_batch

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = model(mace_batch(model, [atoms]).to_dict(), compute_force=True, compute_stress=True,
                    compute_atomic_stresses=True, training=False)
    finally:
        torch.set_default_dtype(old)
    return -out["atomic_virials"].detach().numpy()


def _atom_virials(tm, atoms, device):
    """One compute with the per-atom output set: (result, [N][3][3])."""
    import torch

    buf = torch.zeros((len(atoms), 9), dtype=torch.float64, device="cuda" if device == "cuda" else "cpu")
    tm.engine.set_atom_virial_output(buf.data_ptr())
    try:
        r = tm.compute(atoms, forces=True, stress=True)
    finally:
        tm.engine.set_atom_virial_output(0)
    if device == "cuda":
        torch.cuda.synchronize()
    return r, buf.cpu().numpy().reshape(-1, 3, 3)


@pytest.mark.parametrize("kind", ["residual", "att"])
@pytest.mark.parametrize("device", DEVICES)
def test_atom_virials_match_mace(models, device, kind):
    if device == "cuda" and not _cuda_ok():
        pytest.skip("needs a CUDA device")
    from turbomace import load

    model, program = models[kind]
    atoms = _structure()
    tm = load(program, device=device, precision="fp64", radial="exact")
    r, W = _atom_virials(tm, atoms, device)
    ref = _mace(model, atoms)
    scale = np.abs(ref).max()
    assert np.abs(W - ref).max() <= 1e-8 * scale, (np.abs(W - ref).max(), scale)
    total = np.asarray(r["stress"]).reshape(3, 3) * atoms.get_volume()  # ASE stress: dE/dstrain / V
    assert np.abs(W.sum(0) - total).max() <= 1e-9 * max(1.0, np.abs(total).max())
    _, again = _atom_virials(tm, atoms, device)
    assert np.array_equal(again, W)  # deterministic
    tm.compute(atoms, forces=True, stress=True)  # unset: nothing is written any more


@pytest.mark.parametrize("geometry", [1, 0])
def test_cuda_atom_virials_with_tiles(models, geometry):
    if not _cuda_ok():
        pytest.skip("needs a CUDA device")
    from turbomace import load

    _, program = models["residual"]
    atoms = _structure(2)
    tm = load(program, device="cuda", precision="fp64", radial="exact")
    e = tm.engine
    _, ref = _atom_virials(tm, atoms, "cuda")
    e.tile_rows, e.tile_geometry = 97, geometry
    try:
        _, W = _atom_virials(tm, atoms, "cuda")
        assert e.memory_report()["tile_rows_active"] == 97
        assert e.geometry_tiled == bool(geometry)
    finally:
        e.tile_rows, e.tile_geometry = 0, -1
    assert np.abs(W - ref).max() <= 1e-12 * np.abs(ref).max()


@pytest.mark.parametrize("device", DEVICES)
def test_polar_models_refuse_atom_virials(device):
    if device == "cuda" and not _cuda_ok():
        pytest.skip("needs a CUDA device")
    import torch

    try:
        from turbomace._testing import make_polar_model
        from turbomace.export.mace_export import export_model

        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            program = export_model(make_polar_model(num_interactions=1, recursion_steps=1))
        finally:
            torch.set_default_dtype(old)
    except ImportError as exc:  # graph_longrange / PolarMACE are optional
        pytest.skip(f"polar model unavailable ({exc})")
    from support.polar_cases import structures, with_inputs
    from turbomace import load

    atoms = with_inputs(structures())[0]
    tm = load(program, device=device, precision="fp64", radial="exact")
    with pytest.raises((ValueError, RuntimeError), match="not available for polar models"):
        _atom_virials(tm, atoms, device)
