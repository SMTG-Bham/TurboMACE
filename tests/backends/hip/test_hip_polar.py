"""HIP polar host routing on CPU and optional AMD numerical gates (#555)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from support.hip_accuracy import worst_component
from support.polar_cases import structures, with_inputs
from support.synthetic_polar import make_synthetic_polar_program
from support.tolerances import FP32_CONTRACT
from turbomace import Program, load
from turbomace.neighbors import build_graph
from turbomace.polar import system_inputs


def _shapes(counts, mode):
    n, b = int(np.sum(counts)), len(counts)
    shapes = dict(energy=(b,), charges=(n,), dipoles=(n, 3), dipole=(b, 3), spins=(n,),
                  spin_charge_density=(n, 2, 4))
    if mode != "graph":
        shapes["node_energy"] = (n,)
    if mode != "energy":
        shapes["forces"] = (n, 3)
    if mode == "stress":
        shapes["stress"] = (b, 3, 3)
    return shapes


def _compare(result, ref, counts, precision, mode):
    """Use the polar reference gates, including energy per atom and the spin difference allowance."""
    e, f, s = (1.e-10, 1.e-9, 1.e-10) if precision == "fp64" else FP32_CONTRACT
    q = 1.e-10 if precision == "fp64" else 5.e-5
    spin = q if precision == "fp64" else 4 * q
    tolerances = dict(energy=e, forces=f, stress=s, node_energy=f, spins=spin, spin_charge_density=spin)
    shapes = _shapes(counts, mode)
    assert result.keys() == ref.keys() == shapes.keys()
    for key, shape in shapes.items():
        a, b = np.asarray(result[key]), np.asarray(ref[key])
        assert a.shape == b.shape == shape, (key, a.shape, b.shape, shape)
        if key == "energy":
            a, b = a / counts, b / counts
        tol = tolerances.get(key, q)
        err = worst_component(key, a, b)
        assert err["scaled"] <= tol, (key, err, tol)


def _exercise(model, ref):
    import torch

    atoms = with_inputs(structures())
    for group in [[a] for a in atoms] + [atoms]:
        counts = np.array([len(a) for a in group])
        for derivatives in (True, False):
            kw = dict(forces=derivatives, stress=derivatives, node_energy=True, max_atoms=1000)
            _compare(model.compute(group, **kw), ref.compute(group, **kw), counts, model.precision,
                     "stress" if derivatives else "energy")
    # Reuse the graph with new charge and field inputs, including a host torch call.
    g, cells, pbc = build_graph(atoms, model.r_max, model.species_of)
    args = [torch.as_tensor(v) for v in (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]
    for field in ([.1, .1, .2], [0., -.2, .1]):
        atoms[1].info.update(total_charge=0., external_field=field)
        kw = dict(cells=cells, pbc=pbc, **system_inputs(atoms, polar=True))
        expected = ref.compute_graph(g, virial=False, **kw)
        out = model.compute_torch(*args, len(atoms), version=9, virial=False, **kw)
        _compare(out, expected, np.array([len(a) for a in atoms]), model.precision, "graph")


@pytest.mark.parametrize("mode, key", [
    ("graph", "forces"), ("energy", "node_energy"), ("stress", "stress"), ("stress", "energy"),
    ("graph", "dipoles"), ("graph", "spin_charge_density"), ("energy", "charges"),
])
def test_matching_but_incomplete_cpu_and_hip_results_fail(mode, key):
    counts = np.array([4, 8])
    ref = {k: np.zeros(shape) for k, shape in _shapes(counts, mode).items()}
    for malformed in (ref[key][:1], np.full_like(ref[key], np.inf), None):
        result = {**ref, key: malformed}
        if malformed is None:
            del result[key]
        with pytest.raises(AssertionError):
            _compare(result, result, counts, "fp32", mode)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_hip_host_polar_paths_with_cpu_substitute(monkeypatch, precision):
    """The CPU engine implements the same array interface. No HIP numerical claim."""
    from turbomace import _hip_backend, _isa

    backend = SimpleNamespace(has_inference=True, HipEngine=lambda *a, device: _isa.cpu.Engine(*a),
                              HipEngineF32=lambda *a, device: _isa.cpu.EngineF32(*a),
                              device_info=lambda index: {"total_memory": 16 << 30},
                              mem_get_info=lambda index: (8 << 30, 16 << 30))
    monkeypatch.setattr(_hip_backend, "import_module", lambda name: backend)
    p = make_synthetic_polar_program()
    model = load(p, device="hip", precision=precision, radial="exact")
    _exercise(model, load(p, device="cpu", precision="fp64", radial="exact"))
    empty = model.compute([])
    assert empty["dipole"].shape == (0, 3) and empty["charges"].shape == (0,)
    assert empty["spin_charge_density"].shape == (0, 2, 4)


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("trained", [False, True], ids=["synthetic", "trained"])
def test_hip_polar(monkeypatch, precision, trained):
    from turbomace._hip_backend import load_backend

    path = os.environ.get("TM_HIP_POLAR_MODEL")
    if trained and not path:
        pytest.skip("set TM_HIP_POLAR_MODEL to an exported MACE-POLAR-1-S .tmace file")
    pytest.importorskip("torch")  # initialise the ROCm Python runtime before the native device query
    hip = pytest.importorskip("turbomace._hip")
    if not hip.device_count():
        pytest.skip("requires an AMD GPU")
    assert load_backend().has_inference
    p = Program.load(path) if trained else make_synthetic_polar_program()
    monkeypatch.delenv("TM_HIP_POLAR", raising=False)
    with pytest.raises(ValueError, match="polar .*HIP backend"):
        load(p, device="hip", precision=precision, radial="exact")
    monkeypatch.setenv("TM_HIP_POLAR", "1")
    model = load(p, device="hip", precision=precision, radial="exact")
    _exercise(model, load(p, device="cpu", precision="fp64", radial="exact"))


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_hip_polar_caller_stream(monkeypatch, precision):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    monkeypatch.setenv("TM_HIP_POLAR", "1")
    p = make_synthetic_polar_program()
    model = load(p, device="hip:0", precision=precision, radial="exact")
    ref = load(p, device="cpu", precision="fp64", radial="exact")
    atoms = with_inputs(structures())
    g, cells, pbc = build_graph(atoms, ref.r_max, ref.species_of)
    streams = [torch.cuda.Stream(device=0) for _ in range(2)]
    previous = []
    for i, stream in enumerate(streams):
        atoms[1].info["total_charge"] = float(i)
        kw = dict(cells=cells, pbc=pbc, **system_inputs(atoms, polar=True))
        expected = ref.compute_graph(g, virial=False, **kw)
        with torch.cuda.stream(stream):
            args = [torch.as_tensor(t, device="cuda:0") for t in
                    (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]
            actual = model.compute_torch(*args, len(atoms), version=7, virial=False, **kw)
            previous.append((actual, expected))
    for stream, (actual, expected) in zip(streams, previous):
        stream.synchronize()
        _compare({k: t.cpu().numpy() for k, t in actual.items()}, expected,
                 np.array([len(a) for a in atoms]), precision, "graph")
