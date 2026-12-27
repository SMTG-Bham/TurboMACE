"""HIP polar host routing on CPU and optional AMD numerical gates (#555)."""
import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from support.hip_accuracy import compare_polar, polar_shapes
from support.polar_cases import structures, with_inputs
from support.synthetic_polar import make_synthetic_polar_program
from turbomace import Program, load
from turbomace.neighbors import build_graph
from turbomace.polar import system_inputs


def _exercise(model, ref, record=None):
    import torch

    atoms = with_inputs(structures())
    for group in [[a] for a in atoms] + [atoms]:
        counts = np.array([len(a) for a in group])

        def save(errors):
            if record is not None:
                record(dict(atoms=counts.tolist(), pbc=[a.pbc.tolist() for a in group],
                            total_charges=[a.info["total_charge"] for a in group], errors=errors))

        for derivatives in (True, False):
            kw = dict(forces=derivatives, stress=derivatives, node_energy=True, max_atoms=1000)
            compare_polar(model.compute(group, **kw), ref.compute(group, **kw), counts, model.precision,
                          "stress" if derivatives else "energy", save if derivatives else None)
    # Reuse the graph with new charge and field inputs, including a host torch call.
    g, cells, pbc = build_graph(atoms, model.r_max, model.species_of)
    args = [torch.as_tensor(v) for v in (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]
    for field in ([.1, .1, .2], [0., -.2, .1]):
        atoms[1].info.update(total_charge=0., external_field=field)
        kw = dict(cells=cells, pbc=pbc, **system_inputs(atoms, polar=True))
        expected = ref.compute_graph(g, virial=False, **kw)
        out = model.compute_torch(*args, len(atoms), version=9, virial=False, **kw)
        compare_polar(out, expected, np.array([len(a) for a in atoms]), model.precision, "graph")


@pytest.mark.parametrize("mode, key", [
    ("graph", "forces"), ("energy", "node_energy"), ("stress", "stress"), ("stress", "energy"),
    ("graph", "dipoles"), ("graph", "spin_charge_density"), ("energy", "charges"),
])
def test_matching_but_incomplete_cpu_and_hip_results_fail(mode, key):
    counts = np.array([4, 8])
    ref = {k: np.zeros(shape) for k, shape in polar_shapes(counts, mode).items()}
    for malformed in (ref[key][:1], np.full_like(ref[key], np.inf), None):
        result = {**ref, key: malformed}
        if malformed is None:
            del result[key]
        with pytest.raises(AssertionError):
            compare_polar(result, result, counts, "fp32", mode)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_hip_host_polar_paths_with_cpu_substitute(monkeypatch, precision):
    """The CPU engine implements the same array interface. No HIP numerical claim."""
    from turbomace import _hip_backend, _isa

    backend = SimpleNamespace(has_inference=True, HipEngine=lambda *a, device: _isa.cpu.Engine(*a),
                              HipEngineF32=lambda *a, device: _isa.cpu.EngineF32(*a),
                              device_info=lambda index: {"total_memory": 16 << 30},
                              mem_get_info=lambda index: (8 << 30, 16 << 30))
    monkeypatch.setattr(_hip_backend, "import_module", lambda name: backend)
    rows = []
    p, save = _polar_case(None, precision, lambda key, value: rows.append((key, json.loads(value))))
    model = load(p, device="hip", precision=precision, radial="exact")
    _exercise(model, load(p, device="cpu", precision="fp64", radial="exact"), save)
    assert len(rows) == 6 and all(k == f"turbomace.hip.polar.synthetic-{precision}" for k, _ in rows)
    assert rows[2][1]["pbc"] == [[True, True, False]]
    assert rows[-1][1]["atoms"] == [16, 4, 8, 16, 2]
    empty = model.compute([])
    assert empty["dipole"].shape == (0, 3) and empty["charges"].shape == (0,)
    assert empty["spin_charge_density"].shape == (0, 2, 4)


def test_trained_polar_case_rejects_synthetic_backbone(tmp_path):
    path = str(tmp_path / "model.tmace")
    make_synthetic_polar_program().save(path)
    with pytest.raises(AssertionError, match="PolarMACE export"):
        _polar_case(path, "fp32", None)


def test_failed_measurement_reaches_the_polar_report():
    counts = np.array([4])
    ref = {k: np.zeros(shape) for k, shape in polar_shapes(counts, "stress").items()}
    rows = []
    with pytest.raises(AssertionError, match="stress"):
        compare_polar({**ref, "stress": np.full((1, 3, 3), 1e-4)}, ref, counts, "fp32", "stress", rows.append)
    assert rows[0]["stress"]["scaled"] == 1e-4


def _polar_case(path, precision, record):
    digest = None
    if path:
        with open(path, "rb") as stream:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                sha.update(chunk)
            digest = sha.hexdigest()
        p = Program.load(path)
        assert p.meta.get("model_class") == "PolarMACE" and p.meta.get("polar"), "expected a PolarMACE export"
        assert len(p.meta.get("program_heads") or ()) <= 1, "use a single-head export"
    else:
        p = make_synthetic_polar_program()
    kind = "trained" if path else "synthetic"
    model = dict(sha256=digest, interactions=p.meta["num_interactions"], elements=len(p.meta["atomic_numbers"]))

    def save(row):
        value = json.dumps(dict(row, model=model), allow_nan=False)
        record(f"turbomace.hip.polar.{kind}-{precision}", value)

    return p, save


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("trained", [False, True], ids=["synthetic", "trained"])
def test_hip_polar(monkeypatch, precision, trained, record_testsuite_property):
    from turbomace._hip_backend import load_backend

    path = os.environ.get("TM_HIP_POLAR_MODEL")
    if trained and not path:
        pytest.skip("set TM_HIP_POLAR_MODEL to an exported MACE-POLAR-1-S .tmace file")
    pytest.importorskip("torch")  # initialise the ROCm Python runtime before the native device query
    hip = pytest.importorskip("turbomace._hip")
    if not hip.device_count():
        pytest.skip("requires an AMD GPU")
    assert load_backend().has_inference
    p, save = _polar_case(path if trained else None, precision, record_testsuite_property)
    monkeypatch.delenv("TM_HIP_POLAR", raising=False)
    with pytest.raises(ValueError, match="polar .*HIP backend"):
        load(p, device="hip", precision=precision, radial="exact")
    monkeypatch.setenv("TM_HIP_POLAR", "1")
    model = load(p, device="hip", precision=precision, radial="exact")
    _exercise(model, load(p, device="cpu", precision="fp64", radial="exact"), save)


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
        compare_polar({k: t.cpu().numpy() for k, t in actual.items()}, expected,
                      np.array([len(a) for a in atoms]), precision, "graph")
