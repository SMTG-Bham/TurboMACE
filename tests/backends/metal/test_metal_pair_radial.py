"""Element-pair radial functions on Metal (#508): per-pair spline grids (as the CPU and CUDA engines; TM_PAIR_GRID=0
keeps one grid shared by every pair) and the first attention layer exported as an element-pair radial (TM_ATT_PAIR,
the exporter's default for every backend)."""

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

_KEYS = ("energy", "forces", "dE_dstrain")


def _close(a, b, rel, keys=_KEYS):
    for k in keys:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(np.asarray(a[k]) - np.asarray(b[k])).max() <= rel * scale, (k, np.abs(a[k] - b[k]).max())


def _resident(tm, g):
    dev = torch.device("mps")
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=dev)  # noqa: E731
    r = tm.compute_torch(positions=t(g.positions, torch.float32), species=t(g.species, torch.int32),
                         system=t(g.system, torch.int32), sender=t(g.sender, torch.int32),
                         receiver=t(g.receiver, torch.int32), shifts=t(g.shifts, torch.float32),
                         n_systems=g.n_systems, version=-1)
    return {k: r[k].cpu().double().numpy() for k in ("energy", "forces")}


@pytest.mark.parametrize("name", ["agnesi_zbl", "soft_transform", "nonlinear"])
def test_metal_per_pair_grids(name, monkeypatch, capfd):
    """Models with several pair tables (distance transforms, element-pair inputs) get per-pair grids: smaller tables,
    and the host and resident (GPU locate) paths agree with the fp64 exact radial and with the shared grid to fp32
    rounding."""
    prog = export_model(make_model(**VARIANTS[name]))
    ref = load(prog, device="cpu", precision="fp64", radial="exact")
    g, _, _ = build_graph(sample_structures(), ref.r_max, ref.species_of)
    r0 = ref.compute_graph(g)
    monkeypatch.setenv("TM_DEBUG", "1")
    capfd.readouterr()
    tm = load(prog, device="metal", precision="fp32")
    a = tm.compute_graph(g)
    err = capfd.readouterr().err
    assert "per-pair grids" in err
    monkeypatch.setenv("TM_PAIR_GRID", "0")
    shared = load(prog, device="metal", precision="fp32")
    b = shared.compute_graph(g)
    assert "per-pair grids" not in capfd.readouterr().err
    monkeypatch.delenv("TM_DEBUG")
    for r in (a, b):
        _close(r, r0, 5e-6)
    _close(a, b, 5e-6)
    if torch.backends.mps.is_available():
        _close(_resident(tm, g), r0, 5e-6, ("energy", "forces"))
        _close(_resident(tm, g), a, 5e-6, ("energy", "forces"))


def test_metal_per_pair_grids_new_element():
    """A graph with a new element extends the prepared tables (the pairs already built are kept): the same results as
    an engine prepared for all elements at once."""
    prog = export_model(make_model(**VARIANTS["agnesi_zbl"]))
    structures = sample_structures()
    tm = load(prog, device="metal", precision="fp32")
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    zs = sorted(set(int(z) for s in structures for z in s.numbers))
    assert len(zs) >= 3
    sub = [s.copy() for s in structures]
    for s in sub:  # without the last element
        z = s.numbers.copy()
        z[z == zs[-1]] = zs[0]
        s.numbers = z
    gs, _, _ = build_graph(sub, tm.r_max, tm.species_of)
    tm.compute_graph(gs)  # tables for a subset of the elements first
    a = tm.compute_graph(g)
    b = load(prog, device="metal", precision="fp32").compute_graph(g)
    _close(a, b, 1e-6)


@pytest.mark.parametrize("name", ["att", "att_mixed"])
def test_metal_att_first_layer_pair_radial(name, monkeypatch):
    """The first attention layer as an element-pair radial (the default export) and as a per-edge edge_mlp
    (TM_ATT_PAIR=0) agree on Metal, and both with the fp64 CPU engine on the edge_mlp export, to fp32 rounding."""
    monkeypatch.setenv("TM_ATT_PAIR", "0")
    prog_mlp = export_model(make_model(**VARIANTS[name]))
    monkeypatch.setenv("TM_ATT_PAIR", "1")
    prog_pair = export_model(make_model(**VARIANTS[name]))
    kinds = [op.op for op in prog_pair.ops]
    assert "radial" in kinds and kinds.count("edge_mlp") == 1
    ref = load(prog_mlp, device="cpu", precision="fp64", radial="exact")
    g, _, _ = build_graph(sample_structures(), ref.r_max, ref.species_of)
    r0 = ref.compute_graph(g)
    a = load(prog_pair, device="metal", precision="fp32").compute_graph(g)
    b = load(prog_mlp, device="metal", precision="fp32").compute_graph(g)
    _close(a, r0, 2e-5)
    _close(b, r0, 2e-5)
    _close(a, b, 2e-5)
