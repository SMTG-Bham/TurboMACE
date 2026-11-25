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
from support.devices import cuda_available

DEVICES = ["cpu"] + (["cuda"] if _core.has_cuda else [])


def _cuda_ok():
    return cuda_available()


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
    # the front ends (#477) refuse before the engine runs
    with pytest.raises(ValueError, match="not available for polar models"):
        tm.compute(atoms, atom_virial=True)
    from turbomace.ase import TurboMACECalculator

    assert "stresses" not in TurboMACECalculator(tm).implemented_properties


# ---------------------------------------------------------------- the front ends' atom_virial (#477)

def _per_system(W, counts):
    return np.stack([w.sum(0) for w in np.split(W, np.cumsum(counts)[:-1])])


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_compute_returns_the_engine_atom_virials(models, precision):
    """``compute(atom_virial=True)`` returns what the engine writes, in input order; the atoms sum to the stress times
    the volume; the other outputs are bit-identical to a call without it."""
    from turbomace import load

    _, program = models["residual"]
    atoms = _structure()
    tm = load(program, device="cpu", precision=precision, radial="exact")
    _, ref = _atom_virials(tm, atoms, "cpu")
    plain = tm.compute(atoms, node_energy=True)
    r = tm.compute(atoms, node_energy=True, atom_virial=True)
    assert "atom_virial" not in plain
    assert r["atom_virial"].shape == (len(atoms), 3, 3) and r["atom_virial"].dtype == np.float64
    assert np.array_equal(r["atom_virial"], ref)
    for k in ("energy", "forces", "stress", "node_energy"):
        assert np.array_equal(r[k], plain[k]), k
    total = r["stress"] * atoms.get_volume()
    assert np.abs(r["atom_virial"].sum(0) - total).max() <= 1e-9 * max(1.0, np.abs(total).max())
    assert np.array_equal(r["atom_virial"], np.swapaxes(r["atom_virial"], 1, 2))  # symmetric


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_graph_and_torch_atom_virials_agree_and_sum_per_system(models, precision):
    """A batch of a crystal, a cell shorter than the cutoff and an open molecule: ``compute_graph``,
    ``compute_torch`` and ``compute`` give the same per-atom virials, each system's atoms sum to its ``dE_dstrain``,
    and they are returned (the same values) when neither forces nor the virial are asked for."""
    import torch

    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    _, program = models["att"]
    tm = load(program, device="cpu", precision=precision, radial="exact")
    ats = sample_structures()
    counts = [len(a) for a in ats]
    g, cells, pbcs = build_graph(ats, tm.r_max, tm.species_of)
    full = tm.compute_graph(g, node_energy=True, atom_virial=True)
    W = full["atom_virial"]
    assert W.shape == (sum(counts), 3, 3)
    scale = max(1.0, np.abs(full["dE_dstrain"]).max())
    assert np.abs(_per_system(W, counts) - full["dE_dstrain"]).max() <= 1e-9 * scale
    assert np.abs(W).max() > 1e-3  # not trivially zero
    bare = tm.compute_graph(g, forces=False, virial=False, atom_virial=True)
    assert set(bare) == {"energy", "atom_virial"}
    assert np.array_equal(bare["atom_virial"], W)
    assert np.array_equal(bare["energy"], full["energy"])

    def t(x, dt):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=dt)

    res = tm.compute_torch(t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
                           t(g.sender, torch.int32), t(g.receiver, torch.int32),
                           t(np.asarray(g.shifts).reshape(-1, 3), torch.float64), g.n_systems, g.version,
                           virial=False, atom_virial=True)
    assert "dE_dstrain" not in res and res["atom_virial"].dtype == torch.float64
    assert np.array_equal(res["atom_virial"].numpy(), W)
    np.testing.assert_array_equal(res["forces"].numpy(), full["forces"])
    out = tm.compute(ats, atom_virial=True)
    # compute's own graph (integer image shifts): the same edges, so rounding apart
    np.testing.assert_allclose(out["atom_virial"], W, rtol=0, atol=(1e-12 if precision == "fp64" else 1e-5) * scale)
    vol = np.array([abs(np.linalg.det(a.cell.array)) for a in ats])
    periodic = [bool(np.all(a.pbc)) for a in ats]
    sums = _per_system(out["atom_virial"], counts)
    for s in range(len(ats)):
        if periodic[s]:
            np.testing.assert_allclose(sums[s], out["stress"][s] * vol[s], rtol=0, atol=1e-9 * scale)
        else:
            assert not out["stress"][s].any()  # no stress, but the atoms still carry their dE/dstrain shares
    with pytest.raises(ValueError, match="out="):
        tm.compute_torch(t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
                         t(g.sender, torch.int32), t(g.receiver, torch.int32),
                         t(np.asarray(g.shifts).reshape(-1, 3), torch.float64), g.n_systems, g.version,
                         atom_virial=True, out=(None, None, None))


def test_atom_virial_output_is_unset_after_every_call(models, monkeypatch):
    """The engine's output pointer is set for an ``atom_virial`` call only and reset afterwards, also when the call
    raises (a stale pointer would be written through by the next call)."""
    from turbomace import load
    from turbomace.neighbors import build_graph

    _, program = models["residual"]
    tm = load(program, device="cpu", precision="fp64", radial="exact")
    calls = []

    class Spy:
        def __init__(self, engine):
            self._engine = engine

        def set_atom_virial_output(self, ptr):
            calls.append(ptr)
            self._engine.set_atom_virial_output(ptr)

        def __getattr__(self, name):
            return getattr(self._engine, name)

    monkeypatch.setattr(tm, "engine", Spy(tm.engine))
    atoms = _structure()
    tm.compute(atoms)
    assert calls == []  # not asked: the engine is not touched
    tm.compute(atoms, atom_virial=True)
    assert len(calls) == 2 and calls[0] != 0 and calls[-1] == 0
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of, images=True)  # integer image shifts need cells=
    with pytest.raises(ValueError, match="needs cells"):
        tm.compute_graph(g, atom_virial=True)
    assert len(calls) == 4 and calls[-1] == 0


def test_front_ends_refuse_atom_virials_of_a_polar_stand_in(models, monkeypatch):
    """Needs no graph_longrange: a model marked polar is refused before any engine state is set, and the ASE
    calculator does not list ``stresses`` for it (#477)."""
    from turbomace import load
    from turbomace.ase import TurboMACECalculator
    from turbomace.neighbors import build_graph

    _, program = models["residual"]
    tm = load(program, device="cpu", precision="fp64", radial="exact")
    monkeypatch.setattr(tm, "is_polar", True)
    atoms = _structure()
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
    for call in (lambda: tm.compute(atoms, atom_virial=True), lambda: tm.compute_graph(g, atom_virial=True)):
        with pytest.raises(ValueError, match="not available for polar models"):
            call()
    props = TurboMACECalculator(tm).implemented_properties
    assert "stresses" not in props and "charges" in props


def test_atom_virial_is_refused_with_dispersion(models):
    from turbomace import Dispersion, load

    _, program = models["residual"]
    try:
        tm = load(program, device="cpu", precision="fp64", radial="exact", dispersion=Dispersion(method="pbe"))
    except RuntimeError as exc:  # a build without the dispersion code
        pytest.skip(f"dispersion unavailable ({exc})")
    with pytest.raises(ValueError, match="dispersion"):
        tm.compute(_structure(), atom_virial=True)
    from turbomace.ase import TurboMACECalculator

    assert "stresses" not in TurboMACECalculator(tm).implemented_properties
