"""Undefined or unrepresentable geometry is rejected without invalidating the engine.

Representable positive separations remain valid, with no arbitrary minimum bond length.
"""

import numpy as np
import pytest

from support.helpers import make_model
from turbomace import Graph, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def prog():
    return export_model(make_model())


def _pair(separation, species=(0, 1), dx=(1.0, 0.0, 0.0)):
    """Two atoms joined by both directed edges; ``separation`` scales the vector between them."""
    pos = np.array([[0.0, 0.0, 0.0], np.asarray(dx) * separation])
    return Graph(positions=pos, species=np.array(species, dtype=np.int32), system=np.zeros(2, dtype=np.int32),
                 sender=np.array([0, 1], dtype=np.int32), receiver=np.array([1, 0], dtype=np.int32),
                 shifts=np.zeros((2, 3)), n_systems=1, version=-1)


BAD = [("coincident atoms", 0.0, "coincident"), ("underflowing separation", 1e-200, "too small"),
       ("nan position", float("nan"), "nonfinite"), ("inf position", float("inf"), "nonfinite")]


def _configs():
    out = [("cpu", "fp64", {}), ("cpu", "fp32", {})]
    try:
        import turbomace._core as core

        if core.has_metal and core.metal_devices():
            out.append(("metal", "fp32", {}))
    except Exception:
        pass
    return out


@pytest.mark.parametrize("device,precision,_", _configs())
@pytest.mark.parametrize("label,sep,error", BAD)
def test_compute_graph_rejects_undefined_geometry(prog, device, precision, _, label, sep, error):
    tm = load(prog, device=device, precision=precision)
    with pytest.raises(RuntimeError, match=error):
        tm.compute_graph(_pair(sep))
    good = tm.compute_graph(_pair(1.5))  # the engine is still usable
    assert np.isfinite(good["energy"]).all() and np.isfinite(good["forces"]).all()


@pytest.mark.parametrize("device,precision,_", _configs())
def test_short_but_defined_bonds_are_evaluated(prog, device, precision, _):
    tm = load(prog, device=device, precision=precision)
    for sep in (1e-13, 0.05, 0.3):  # physically absurd, but representable: no rejection
        out = tm.compute_graph(_pair(sep))
        assert np.isfinite(out["energy"]).all() and np.isfinite(out["forces"]).all()


def test_rejection_names_the_edge_and_applies_per_batch_member(prog):
    tm = load(prog)
    g = _pair(1.5)
    g.positions = np.vstack([g.positions, g.positions + [10, 0, 0]])
    g.species = np.array([0, 1, 0, 1], dtype=np.int32)
    g.system = np.array([0, 0, 1, 1], dtype=np.int32)
    g.sender = np.array([0, 1, 2, 3], dtype=np.int32)
    g.receiver = np.array([1, 0, 3, 2], dtype=np.int32)
    g.shifts = np.zeros((4, 3))
    g.n_systems = 2
    g.positions[3] = g.positions[2]  # second system: coincident pair
    with pytest.raises(RuntimeError, match=r"coincident atoms .* on edge [23]"):
        tm.compute_graph(g)


def test_compute_torch_cpu_rejects_undefined_geometry(prog):
    torch = pytest.importorskip("torch")
    tm = load(prog)
    g = _pair(0.0)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    with pytest.raises(RuntimeError, match="coincident"):
        tm.compute_torch(t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
                         t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float64), 1)


@pytest.mark.metal
def test_metal_zero_copy_path_rejects_undefined_geometry(prog):
    torch = pytest.importorskip("torch")
    import turbomace._core as core

    if not (core.has_metal and core.metal_devices() and torch.backends.mps.is_available()):
        pytest.skip("needs a Metal device and torch MPS")
    tm = load(prog, device="metal", precision="fp32")

    def run(sep):
        g = _pair(sep)
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(device="mps", dtype=dt)  # noqa: E731
        return tm.compute_torch(t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32),
                                t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float32), 1)

    for sep, error in ((0.0, "coincident"), (float("nan"), "nonfinite")):
        with pytest.raises(RuntimeError, match=error):
            run(sep)
    assert torch.isfinite(run(1.5)["energy"]).all()  # reusable afterwards
