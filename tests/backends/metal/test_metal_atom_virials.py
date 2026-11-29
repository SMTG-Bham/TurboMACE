"""Per-atom virials on the Metal engine (#513, as the CPU and CUDA engines, #429/#477): each edge's symmetrised
vec (x) dE/dvec, half at its sender and half at its receiver. Host arrays give float64 from the engine's float64
dE/dvec (as the forces), resident ``mps`` tensors float32 from the GPU. They match the CPU engine's fp64 values to
fp32 rounding, mace-torch's atomic virials likewise, and the atoms sum to the virial."""

import numpy as np
import pytest

from support.devices import requires_metal
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

pytestmark = [pytest.mark.metal, requires_metal]

# fp32 against fp64, relative to the largest per-atom value (the contract of the forces)
REL = 5e-5


@pytest.fixture(scope="module")
def programs():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = {}
        for kind in ("residual", "nonlinear", "att"):
            m = make_model(**VARIANTS[kind])
            out[kind] = (m, export_model(m))
        return out
    finally:
        torch.set_default_dtype(old)


def _structure():
    from support.lammps_helpers import lammps_structure

    return lammps_structure()


def _per_system(W, counts):
    return np.stack([w.sum(0) for w in np.split(W, np.cumsum(counts)[:-1])])


@pytest.mark.parametrize("kind", ["att", "residual", "nonlinear"])
def test_metal_atom_virials_match_cpu_and_mace(programs, kind):
    """compute(atom_virial=True) on Metal against the CPU engine in fp64 and mace-torch's atomic virials; the atoms
    sum to the stress times the volume (float64 sums of the same dE/dvec: to rounding); symmetric; deterministic."""
    from support.helpers import mace_batch

    model, program = programs[kind]
    atoms = _structure()
    ref = load(program, device="cpu", precision="fp64", radial="exact").compute(atoms, atom_virial=True)["atom_virial"]
    tm = load(program, device="metal", precision="fp32")
    r = tm.compute(atoms, forces=True, stress=True, atom_virial=True)
    W = r["atom_virial"]
    assert W.shape == (len(atoms), 3, 3) and W.dtype == np.float64
    scale = np.abs(ref).max()
    assert np.abs(W - ref).max() <= REL * scale, (np.abs(W - ref).max(), scale)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = model(mace_batch(model, [atoms]).to_dict(), compute_force=True, compute_stress=True,
                    compute_atomic_stresses=True, training=False)
    finally:
        torch.set_default_dtype(old)
    mace = -out["atomic_virials"].detach().numpy()
    assert np.abs(W - mace).max() <= REL * scale
    total = np.asarray(r["stress"]).reshape(3, 3) * atoms.get_volume()
    assert np.abs(W.sum(0) - total).max() <= 1e-9 * max(1.0, np.abs(total).max())
    assert np.array_equal(W, np.swapaxes(W, 1, 2))
    plain = tm.compute(atoms, forces=True, stress=True)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(np.asarray(r[k]), np.asarray(plain[k])), k  # the other outputs are unchanged
    assert np.array_equal(tm.compute(atoms, atom_virial=True)["atom_virial"], W)  # deterministic


def test_metal_atom_virials_per_system_and_graph(programs):
    """A batch (crystal, a cell shorter than the cutoff, an open molecule): compute_graph's per-atom virials sum to
    each system's dE_dstrain, and are returned when neither forces nor the virial are asked for."""
    _, program = programs["residual"]
    tm = load(program, device="metal", precision="fp32")
    ats = sample_structures()
    counts = [len(a) for a in ats]
    g, _, _ = build_graph(ats, tm.r_max, tm.species_of)
    full = tm.compute_graph(g, atom_virial=True)
    W = full["atom_virial"]
    scale = max(1.0, np.abs(full["dE_dstrain"]).max())
    assert np.abs(_per_system(W, counts) - full["dE_dstrain"]).max() <= 1e-9 * scale
    bare = tm.compute_graph(g, forces=False, virial=False, atom_virial=True)
    assert set(bare) == {"energy", "atom_virial"}
    assert np.array_equal(bare["atom_virial"], W)
    cpu = load(program, device="cpu", precision="fp64", radial="exact").compute_graph(g, atom_virial=True)
    assert np.abs(W - cpu["atom_virial"]).max() <= REL * np.abs(cpu["atom_virial"]).max()


@mps
def test_metal_atom_virials_on_mps_tensors(programs):
    """compute_torch on resident mps tensors: float32 per-atom virials on mps (formed on the GPU), as the host-array
    values to fp32 rounding, summing to the float32 dE_dstrain."""
    _, program = programs["residual"]
    tm = load(program, device="metal", precision="fp32")
    ats = sample_structures()
    counts = [len(a) for a in ats]
    g, _, _ = build_graph(ats, tm.r_max, tm.species_of)
    host = tm.compute_graph(g, atom_virial=True)["atom_virial"]

    def t(x, dt):
        return torch.as_tensor(np.ascontiguousarray(x)).to(dtype=dt, device="mps")

    res = tm.compute_torch(t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32),
                           t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float32),
                           g.n_systems, -1, atom_virial=True)
    W = res["atom_virial"]
    assert W.device.type == "mps" and W.dtype == torch.float32 and tuple(W.shape) == (len(g.species), 3, 3)
    W = W.cpu().double().numpy()
    scale = np.abs(host).max()
    assert np.abs(W - host).max() <= REL * scale
    sums = _per_system(W, counts)
    assert np.abs(sums - res["dE_dstrain"].cpu().double().numpy()).max() <= 1e-5 * scale
    res2 = tm.compute_torch(t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32),
                            t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float32),
                            g.n_systems, -1, virial=False, atom_virial=True)
    assert "dE_dstrain" not in res2


def test_metal_atom_virial_output_is_unset(programs, monkeypatch):
    """The output pointer is set for the atom_virial call only."""
    _, program = programs["residual"]
    tm = load(program, device="metal", precision="fp32")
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
    assert calls == []
    tm.compute(atoms, atom_virial=True)
    assert len(calls) == 2 and calls[0] != 0 and calls[-1] == 0


def test_metal_ase_stresses(programs):
    """The ASE calculator lists ``stresses`` for Metal models; they sum to the stress."""
    from turbomace.ase import TurboMACECalculator

    _, program = programs["residual"]
    tm = load(program, device="metal", precision="fp32")
    calc = TurboMACECalculator(tm)
    assert "stresses" in calc.implemented_properties
    atoms = _structure()
    atoms.calc = calc
    s = atoms.get_stresses()
    assert s.shape == (len(atoms), 6)
    np.testing.assert_allclose(s.sum(0), atoms.get_stress(), rtol=0, atol=1e-9 * max(1.0, np.abs(s).max()))
