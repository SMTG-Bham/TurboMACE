"""Metal backend (Apple GPU): float32 on the GPU, float64 geometry and outputs on the host."""

import numpy as np
import pytest

from helpers import FEATURES, make_model, mace_oracle, sample_structures
from test_engine_cpu import check, engine_on_oracle_graph
from test_export_reference import VARIANTS
from turbomace import _core, load
from turbomace.export.mace_export import export_model

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(),
                                 reason="needs a Metal device")]

METAL_VARIANTS = ["residual", "density", "agnesi_zbl", "corr4", "three_layers", "nonlinear", "att",
                  "per_layer_corr", "embedding", "hidden_l2", "bias_readout_multihead"]


@pytest.mark.parametrize("name", METAL_VARIANTS)
def test_metal_matches_mace(name):
    """Energy/forces/stress within fp32 tolerances of mace-torch (fp64)."""
    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in (kw.get("heads") or [None]):
        prog = export_model(model, head=head)
        tm = load(prog, device="metal", precision="fp32")
        o = mace_oracle(model, sample_structures(), head=head,
                        features=FEATURES if kw.get("embedding") else None)
        check(o, engine_on_oracle_graph(tm, o), 2e-5, 2e-4, 2e-5)


@pytest.mark.parametrize("name", ["residual", "corr4", "att"])
def test_metal_close_to_cpu_fp32(name):
    model = make_model(**VARIANTS[name])
    prog = export_model(model)
    o = mace_oracle(model, sample_structures())
    a = engine_on_oracle_graph(load(prog, precision="fp32", spline_tol=1e-10), o)
    b = engine_on_oracle_graph(load(prog, device="metal", precision="fp32", spline_tol=1e-10), o)
    for k, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(a[k]).max())
        assert np.abs(a[k] - b[k]).max() < tol * scale, (name, k)
        assert b[k].dtype == np.float64


def test_metal_deterministic():
    model = make_model()
    tm = load(export_model(model), device="metal", precision="fp32")
    o = mace_oracle(model, sample_structures())
    r1 = engine_on_oracle_graph(tm, o, version=3)
    r2 = engine_on_oracle_graph(tm, o, version=3)
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])
    assert np.array_equal(r1["stress"], r2["stress"])


def test_metal_node_energy_sums_to_total():
    model = make_model()
    tm = load(export_model(model), device="metal", precision="fp32")
    atoms = sample_structures()
    res = tm.compute(atoms, node_energy=True)
    sizes = np.cumsum([0] + [len(a) for a in atoms])
    sums = [res["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, res["energy"], atol=1e-9)


def test_metal_option_contracts():
    prog = export_model(make_model())
    with pytest.raises(ValueError, match="float32"):
        load(prog, device="metal")  # default precision is fp64
    with pytest.raises(ValueError, match="spline"):
        load(prog, device="metal", precision="fp32", radial="exact")
    with pytest.raises(ValueError, match="device must be"):
        load(prog, device="mps", precision="fp32")  # torch MPS tensors are not supported yet


# ---------------------------------------------------------------- zero-copy MPS tensors (float32)
def mps_graph(o):
    snd, rcv = o["edge_index"]
    cell = o["cell"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], cell[o["batch"][snd]])
    dev = torch.device("mps")
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=dev)  # noqa: E731
    return dict(positions=t(o["positions"], torch.float32), species=t(o["species"], torch.int32),
                system=t(o["batch"], torch.int32), sender=t(snd, torch.int32),
                receiver=t(rcv, torch.int32), shifts=t(shifts, torch.float32),
                n_systems=o["n_systems"])


def engine_on_mps(tm, o, version=-1, **kw):
    res = tm.compute_torch(**mps_graph(o), version=version, **kw)
    vol = np.abs(np.linalg.det(o["cell"]))
    out = {k: v.cpu().double().numpy() for k, v in res.items()}
    out["stress"] = out["dE_dstrain"] / vol[:, None, None]
    return out


@mps
@pytest.mark.parametrize("name", ["residual", "agnesi_zbl", "corr4", "nonlinear", "att", "embedding"])
def test_metal_mps_tensors_match_mace(name):
    """Zero-copy float32 path (geometry, forces, virial on the GPU) against mace-torch."""
    kw = VARIANTS[name]
    model = make_model(**kw)
    tm = load(export_model(model), device="metal", precision="fp32")
    o = mace_oracle(model, sample_structures(), features=FEATURES if kw.get("embedding") else None)
    res = tm.compute_torch(**mps_graph(o), version=-1, features=o.get("features"))
    assert all(v.device.type == "mps" and v.dtype == torch.float32 for v in res.values())
    check(o, engine_on_mps_result(res, o), 5e-5, 5e-4, 5e-5)


def engine_on_mps_result(res, o):
    vol = np.abs(np.linalg.det(o["cell"]))
    out = {k: v.cpu().double().numpy() for k, v in res.items()}
    out["stress"] = out["dE_dstrain"] / vol[:, None, None]
    return out


@mps
def test_metal_mps_matches_host_path_and_is_deterministic():
    model = make_model()
    tm = load(export_model(model), device="metal", precision="fp32")
    o = mace_oracle(model, sample_structures())
    host = engine_on_oracle_graph(tm, o, version=1)
    a = engine_on_mps(tm, o, version=2)
    b = engine_on_mps(tm, o, version=2)
    for k, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(host[k]).max())
        assert np.abs(host[k] - a[k]).max() < tol * scale, k
    assert np.array_equal(a["forces"], b["forces"]) and np.array_equal(a["energy"], b["energy"])


@mps
def test_metal_mps_node_energy_and_offsets():
    """Outputs and inputs may be views with a storage offset."""
    model = make_model()
    tm = load(export_model(model), device="metal", precision="fp32")
    o = mace_oracle(model, sample_structures())
    g = mps_graph(o)
    base = engine_on_mps(tm, o, version=1, node_energy=True)
    pos_big = torch.cat([torch.zeros(7, 3, dtype=torch.float32, device="mps"), g["positions"]])
    g["positions"] = pos_big[7:]
    res = tm.compute_torch(**g, version=1, node_energy=True)
    np.testing.assert_allclose(res["forces"].cpu().double().numpy(), base["forces"], atol=1e-6)
    sizes = np.cumsum([0] + list(np.bincount(o["batch"])))
    ne = res["node_energy"].cpu().double().numpy()
    sums = [ne[i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, res["energy"].cpu().double().numpy(), atol=1e-4)


@mps
def test_metal_mps_rejects_wrong_dtype():
    model = make_model()
    tm = load(export_model(model), device="metal", precision="fp32")
    o = mace_oracle(model, sample_structures())
    g = mps_graph(o)
    g["shifts"] = g["shifts"].to(torch.int32)
    with pytest.raises(TypeError, match="shifts must have dtype"):
        tm.compute_torch(**g)


@mps
def test_metal_torch_op_gradient_matches_forces():
    from turbomace.torch_op import energy

    model = make_model()
    tm = load(export_model(model), device="metal", precision="fp32")
    o = mace_oracle(model, sample_structures())
    g = mps_graph(o)
    pos = g["positions"].clone().requires_grad_(True)
    e = energy(tm, pos, g["species"], g["system"], g["sender"], g["receiver"], g["shifts"], g["n_systems"])
    e.sum().backward()
    np.testing.assert_allclose(-pos.grad.cpu().double().numpy(), o["forces"], atol=5e-4 * max(1.0, np.abs(o["forces"]).max()))


# ---------------------------------------------------------------- torch-sim on the Apple GPU
@mps
def test_metal_torchsim_matches_cpu_model_and_reuses_skin():
    ts = pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    model = make_model(zs=(1, 6, 8, 12, 14, 26))
    prog = export_model(model)
    atoms = sample_structures(zs=(1, 6, 8))[:2]
    cpu_state = ts.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    mps_state = ts.io.atoms_to_state(atoms, device=torch.device("mps"), dtype=torch.float32)
    ref = TorchSimModel(load(prog, precision="fp32", spline_tol=1e-10), skin=0.6)
    ours = TorchSimModel(load(prog, device="metal", precision="fp32", spline_tol=1e-10),
                         device=torch.device("mps"), dtype=torch.float32, skin=0.6)
    rng = np.random.default_rng(0)
    rebuilds = 0
    for step in range(6):
        a, b = ours(mps_state), ref(cpu_state)
        for k, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
            x, y = a[k].cpu().double(), b[k]
            assert (x - y).abs().max() < tol * max(1.0, y.abs().max()), (step, k)
        assert all(v.device.type == "mps" and v.dtype == torch.float32 for v in a.values())
        v_before = ours._cache["version"]
        d = 0.03 * rng.normal(size=(cpu_state.n_atoms, 3))
        cpu_state.positions = cpu_state.positions + torch.from_numpy(d)
        mps_state.positions = mps_state.positions + torch.from_numpy(d).to(torch.float32).to("mps")
        ours(mps_state)
        rebuilds += ours._cache["version"] != v_before
    assert rebuilds < 6  # the skin was actually reused


@mps
def test_metal_torchsim_dtype_contract():
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    tm = load(export_model(make_model()), device="metal", precision="fp32")
    with pytest.raises(ValueError, match="float32"):
        TorchSimModel(tm, device=torch.device("mps"))  # default dtype is float64
