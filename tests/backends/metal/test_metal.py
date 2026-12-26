"""Metal backend (Apple GPU): float32 on the GPU, float64 geometry and outputs on the host."""

import warnings

import numpy as np
import pytest

from support.helpers import assert_spline_tables_used, make_model, sample_structures
from support.model_cases import VARIANTS, check, engine_on_oracle_graph, variant_model
from support.tolerances import FP32_CONTRACT
from support.devices import requires_metal, virtual_metal_gpu
from turbomace import TurboMACEWarning, load
from turbomace.export.mace_export import export_model

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

pytestmark = [pytest.mark.metal,
              requires_metal]

@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_metal_matches_mace(name, variant_cases):
    """Energy/forces/stress within fp32 tolerances of mace-torch (fp64)."""
    for prog, o in variant_cases(name, reference_forces=True):
        tm = load(prog, device="metal", precision="fp32")
        r = engine_on_oracle_graph(tm, o)
        assert_spline_tables_used(tm)
        check(o, r, *FP32_CONTRACT)
        assert all(r[k].dtype == np.float64 for k in ("energy", "forces", "stress"))


def test_metal_zbl_forces_near_its_cutoff(variant_cases):
    """Isolated pairs of atoms from 0.8 to 1 times the sum of their covalent radii, where the ZBL envelope goes to
    zero: the float32 forces stay within rounding of the CPU's in float64."""
    from ase import Atoms
    from ase.data import covalent_radii

    (prog, _), = variant_cases("plain_mace")
    cpu = load(prog, device="cpu", precision="fp64")
    metal = load(prog, device="metal", precision="fp32")
    x = np.linspace(0.8, 1.0, 64, endpoint=False)
    sites = 12.0 * np.stack(np.meshgrid(*3 * [np.arange(4)], indexing="ij"), -1).reshape(-1, 3) + 3.0
    u = np.array([2.0, 3.0, 6.0]) / 7.0
    for a, b in ((1, 6), (1, 8), (6, 6), (6, 8), (8, 8)):
        r = x * (covalent_radii[a] + covalent_radii[b])
        atoms = Atoms(numbers=[a] * 64 + [b] * 64, positions=np.concatenate([sites, sites + r[:, None] * u]),
                      cell=3 * [48.0], pbc=True)
        error = np.abs(metal.compute(atoms)["forces"] - cpu.compute(atoms)["forces"])
        assert error.max() < 6e-6, (a, b, error.max())


def test_metal_conv_compile_failure_warns_once_and_uses_generic_kernels(variant_cases, monkeypatch, capfd):
    (prog, oracle), = variant_cases()
    monkeypatch.setenv("TM_JIT", "1")
    monkeypatch.setenv("TM_TEST_METAL_CONV_COMPILE_FAILURE", "1")
    notice = "a convolution layer could not use the model-specialised Metal kernels"
    with pytest.warns(TurboMACEWarning, match=notice) as caught:
        tm = load(prog, device="metal", precision="fp32")
        result = engine_on_oracle_graph(tm, oracle, version=1)
    assert sum(notice in str(w.message) for w in caught) == 1
    assert "compiling specialised convolution shaders failed" in capfd.readouterr().err
    check(oracle, result, *FP32_CONTRACT)
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, oracle, version=2)
    assert "compiling specialised convolution shaders failed" not in capfd.readouterr().err


@pytest.mark.parametrize("name", ["att", "att_mixed"])
def test_metal_materialised_weight_conv_kernels_match_generic(name, variant_cases, monkeypatch, capfd):
    """The attention block's edge_mlp weights run the model-specialised conv kernels; they agree with the
    generic kernels (TM_METAL_CONV_WM=0) to fp32 rounding, energies, forces and stress (dE/dWm reaches dE/dr)."""
    for prog, o in variant_cases(name):
        monkeypatch.setenv("TM_METAL_CONV_WM", "0")
        generic = engine_on_oracle_graph(load(prog, device="metal", precision="fp32"), o)
        monkeypatch.delenv("TM_METAL_CONV_WM")
        monkeypatch.setenv("TM_DEBUG", "1")
        capfd.readouterr()
        tm = load(prog, device="metal", precision="fp32")
        r = engine_on_oracle_graph(tm, o)
        monkeypatch.delenv("TM_DEBUG")
        assert "specialised kernels for materialised weights" in capfd.readouterr().err
        for key in ("energy", "forces", "stress"):
            scale = max(1.0, float(np.abs(generic[key]).max()))
            assert np.abs(r[key] - generic[key]).max() <= 1e-5 * scale, key


@pytest.mark.parametrize("name", ["att", "att_mixed"])
def test_metal_lean_edge_mlp_matches_previous_passes(name, variant_cases, monkeypatch):
    """The lean attention edge MLP (the cutoff mask on the last hidden layer, the last GEMM straight into the
    edge value) agrees with the previous passes (TM_METAL_MLP_LEAN=0) to fp32 rounding; att_mixed (no cutoff in the
    radial basis) covers the mask's dE/dr term."""
    for prog, o in variant_cases(name):
        tm = load(prog, device="metal", precision="fp32")
        lean = engine_on_oracle_graph(tm, o, version=7)
        monkeypatch.setenv("TM_METAL_MLP_LEAN", "0")  # read at every call
        old = engine_on_oracle_graph(tm, o, version=7)
        monkeypatch.delenv("TM_METAL_MLP_LEAN")
        for key in ("energy", "forces", "stress"):
            scale = max(1.0, float(np.abs(old[key]).max()))
            assert np.abs(lean[key] - old[key]).max() <= 1e-5 * scale, key


@pytest.mark.parametrize("block", ["RealAgnosticResidualNonLinearInteractionBlock",
                                   "RealAgnosticAttResidualInteractionBlock"])
def test_metal_conv_receiver_in_channel_slices_matches_one_dispatch(block, monkeypatch, capfd):
    """The specialised receiver pass split over channel slices (for a pipeline thread limit below the channel
    count, as in a 1024-channel first layer) adds the same gradients as one dispatch, to fp32 rounding, for
    spline weights (NonLinear block) and materialised ones (attention block). 64 channels: two slices of 32."""
    from support.helpers import mace_oracle

    model = make_model(block=block, first_block=block, hidden="64x0e+64x1o", seed=5)
    prog = export_model(model)
    o = mace_oracle(model.double(), sample_structures(seed=4)[:2])
    monkeypatch.setenv("TM_DEBUG", "1")
    capfd.readouterr()
    one = engine_on_oracle_graph(load(prog, device="metal", precision="fp32"), o)
    assert "receiver pass in 1 channel slice(s) of 64 threads (C=64" in capfd.readouterr().err
    monkeypatch.setenv("TM_TEST_METAL_RECV_THREADS", "32")
    tm = load(prog, device="metal", precision="fp32")
    sliced = engine_on_oracle_graph(tm, o, version=3)
    assert "receiver pass in 2 channel slice(s) of 32 threads (C=64" in capfd.readouterr().err
    again = engine_on_oracle_graph(tm, o, version=3)  # the same graph again: replayed, bitwise
    check(o, sliced, *FP32_CONTRACT)
    for key in ("energy", "forces", "stress"):
        scale = max(1.0, float(np.abs(one[key]).max()))
        assert np.abs(sliced[key] - one[key]).max() <= 1e-5 * scale, key
        assert np.array_equal(again[key], sliced[key]), key


def test_metal_fused_conv_backward_matches_the_gather(monkeypatch, capfd):
    """The fused convolution backward (default) stores dE/dh per edge in the receiver pass and sums it by sender; it
    gives the gradients of the sender pass that gathers dE/dout (TM_FUSE=0, and the fallback above the per-edge
    budget) to fp32 rounding. A second layer with l = 1 features, so the sender pass runs."""
    from support.helpers import mace_oracle

    model = make_model(hidden="32x0e+32x1o", seed=3)
    prog = export_model(model)
    o = mace_oracle(model.double(), sample_structures(seed=6)[:2])
    monkeypatch.setenv("TM_DEBUG", "1")
    capfd.readouterr()
    results = {}
    for name, env in (("fused", {}), ("unfused", {"TM_FUSE": "0"}), ("over budget", {"TM_TEST_METAL_HE_BUDGET": "1"})):
        for key in ("TM_FUSE", "TM_TEST_METAL_HE_BUDGET"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        tm = load(prog, device="metal", precision="fp32")
        results[name] = engine_on_oracle_graph(tm, o)
        err = capfd.readouterr().err
        assert ("sender pass sums the per-edge dE/dh" in err) == (name == "fused"), (name, err)
        assert ("sender pass gathers dE/dout" in err) == (name != "fused"), (name, err)
        check(o, results[name], *FP32_CONTRACT)
    for name in ("unfused", "over budget"):
        for key in ("energy", "forces", "stress"):
            scale = max(1.0, float(np.abs(results[name][key]).max()))
            assert np.abs(results["fused"][key] - results[name][key]).max() <= 1e-5 * scale, (name, key)


@pytest.fixture(scope="module")
def wide_model():
    """1024 channels in the first interaction, as MACE-OMOL-0 extra-large: the generic receiver kernel's per-channel
    columns (17 x 1088 floats) exceed the 32 KB of threadgroup memory."""
    model = make_model(hidden="1024x0e", max_ell=3, correlation=1, num_interactions=1, radial_MLP=(8,), mlp="4x0e",
                       seed=7)
    return model, export_model(model)


def test_metal_runs_a_1024_channel_conv_with_the_specialised_kernels(wide_model):
    """A 1024-channel layer loads and matches mace-torch (the specialised kernels must be used and
    the receiver must stay within the pipeline's thread limit)."""
    from support.helpers import mace_oracle

    at = sample_structures(seed=2)[:1]
    model, prog = wide_model
    o = mace_oracle(model, at)
    tm = load(prog, device="metal", precision="fp32")
    r = engine_on_oracle_graph(tm, o, version=5)
    check(o, r, *FP32_CONTRACT)
    again = engine_on_oracle_graph(tm, o, version=5)
    for key in ("energy", "forces", "stress"):
        assert np.array_equal(again[key], r[key]), key


def test_metal_1024_channel_conv_without_specialised_kernels_names_the_cause(wide_model, monkeypatch):
    _, prog = wide_model
    monkeypatch.setenv("TM_JIT", "0")
    with pytest.raises(RuntimeError, match="receiver kernel needs .* bytes of threadgroup memory.*TM_JIT=0"):
        load(prog, device="metal", precision="fp32").compute(sample_structures(seed=2)[:1])


@mps
# On the macOS runners' virtual M1 GPU (macOS 26.7, torch 2.8) torch's MPS ``linear`` returns wrong values for
# mace-torch's radial MLP (input 1290x38, weight 16x38: 56% off), so the mace-torch reference itself is wrong there.
# TurboMACE's Metal engine does not use torch's kernels and is checked against the CPU elsewhere in this file.
@pytest.mark.skipif(virtual_metal_gpu(), reason="torch MPS linear gives wrong results on a virtual GPU, so the "
                    "mace-torch reference on mps cannot be trusted")
@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "three_layers", "nonlinear", "att"])
def test_metal_matches_mace_torch_on_mps(name):
    """Both float32 on the Apple GPU: mace-torch on ``mps`` and TurboMACE's Metal engine, on the same graph.
    mace-torch on ``mps`` is first held to the fp32 contract against itself in fp64 on the CPU, so a failure of the
    second comparison points at the engine, not the GPU reference. Two fp32 results may each sit a full contract
    from fp64, so they are compared at twice the contract."""
    from support.helpers import mace_on_mps, mace_oracle

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = variant_model(name)
        prog = export_model(model)
        structures = sample_structures()
        oracle = mace_oracle(model, structures)
        on_mps = {**oracle, **mace_on_mps(model, structures)}
    finally:
        torch.set_default_dtype(old)
    check(oracle, on_mps, *FP32_CONTRACT)
    r = engine_on_oracle_graph(load(prog, device="metal", precision="fp32"), oracle)
    check(on_mps, r, *(2 * t for t in FP32_CONTRACT))


@mps
@pytest.mark.parametrize("backend", ["native", "vesin"])
def test_host_neighbor_list_reads_mps_positions(backend):
    """The host neighbour lists copy mps positions and cells to the CPU before widening them to float64: in one
    ``to(device="cpu", dtype=torch.float64)`` PyTorch 2.14 returns wrong values for an mps tensor."""
    if backend == "vesin":
        pytest.importorskip("vesin")
    from turbomace.neighbors import torchsim_neighbor_list

    nl = torchsim_neighbor_list(backend)
    (atoms,) = sample_structures()[:1]
    host = dict(positions=torch.tensor(atoms.positions, dtype=torch.float32),
                cell=torch.tensor(np.array(atoms.cell), dtype=torch.float32).reshape(1, 3, 3),
                pbc=torch.tensor(atoms.pbc).reshape(1, 3), cutoff=torch.tensor(4.0, dtype=torch.float32),
                system_idx=torch.zeros(len(atoms), dtype=torch.int64))
    expected = nl(**host)
    got = nl(**{k: v.to("mps") for k, v in host.items()})
    assert all(g.device.type == "mps" for g in got)
    assert len(expected[0][0]) > 0
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g.cpu().numpy(), e.numpy())


@mps
def test_torchsim_partly_periodic_mps_cell_with_proper_vectors_is_accepted():
    """A slab cell on mps with a proper third vector is not mistaken for a singular one."""
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    cell = torch.diag(torch.tensor([5.0, 5.0, 20.0], dtype=torch.float32)).reshape(1, 3, 3).to("mps")
    TorchSimModel._refuse_open_singular(cell, torch.tensor([[True, True, False]]))


def test_metal_deterministic(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
    r1 = engine_on_oracle_graph(tm, o, version=3)
    r2 = engine_on_oracle_graph(tm, o, version=3)
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])
    assert np.array_equal(r1["stress"], r2["stress"])


def test_metal_node_energy_sums_to_total(variant_cases):
    (prog, _), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
    atoms = sample_structures()
    res = tm.compute(atoms, node_energy=True)
    sizes = np.cumsum([0] + [len(a) for a in atoms])
    sums = [res["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, res["energy"], atol=1e-9)


def test_metal_option_contracts(variant_cases):
    (prog, _), = variant_cases()
    with pytest.raises(ValueError, match="float32"):
        load(prog, device="metal")  # default precision is fp64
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
    return engine_on_mps_result(res, o)


@mps
@pytest.mark.parametrize("name", ["agnesi_zbl", "embedding", "embedding_density", "gaussian_basis",
                                  "soft_transform", "agnostic", "att_mixed", "no_apply_cutoff", "one_layer"])
def test_metal_mps_tensors_match_mace(name, variant_cases):
    """Zero-copy float32 positions, forces and virial against the oracle, including every exported head."""
    for prog, o in variant_cases(name):
        tm = load(prog, device="metal", precision="fp32")
        res = tm.compute_torch(**mps_graph(o), version=-1, features=o.get("features"))
        assert_spline_tables_used(tm)
        assert all(v.device.type == "mps" and v.dtype == torch.float32 for v in res.values())
        check(o, engine_on_mps_result(res, o), 5e-5, 5e-4, 5e-5)


def engine_on_mps_result(res, o):
    vol = np.abs(np.linalg.det(o["cell"]))
    out = {k: v.cpu().double().numpy() for k, v in res.items()}
    out["stress"] = out["dE_dstrain"] / vol[:, None, None]
    return out


@mps
def test_metal_mps_matches_host_path_and_is_deterministic(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
    host = engine_on_oracle_graph(tm, o, version=1)
    a = engine_on_mps(tm, o, version=2)
    b = engine_on_mps(tm, o, version=2)
    for k, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(host[k]).max())
        assert np.abs(host[k] - a[k]).max() < tol * scale, k
    assert np.array_equal(a["forces"], b["forces"]) and np.array_equal(a["energy"], b["energy"])


@mps
def test_metal_mps_node_energy_and_offsets(variant_cases):
    """Outputs and inputs may be views with a storage offset."""
    (prog, o), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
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
def test_metal_mps_rejects_wrong_dtype(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
    g = mps_graph(o)
    g["shifts"] = g["shifts"].to(torch.int32)
    with pytest.raises(TypeError, match="shifts must have dtype"):
        tm.compute_torch(**g)


@mps
def test_metal_torch_op_gradient_matches_forces(variant_cases):
    from turbomace.torch_op import energy

    (prog, o), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
    g = mps_graph(o)
    pos = g["positions"].clone().requires_grad_(True)
    e = energy(tm, pos, g["species"], g["system"], g["sender"], g["receiver"], g["shifts"], g["n_systems"])
    e.sum().backward()
    np.testing.assert_allclose(-pos.grad.cpu().double().numpy(), o["forces"], atol=5e-4 * max(1.0, np.abs(o["forces"]).max()))


# ---------------------------------------------------------------- torch-sim on the Apple GPU
@mps
def test_metal_torchsim_matches_cpu_model_and_reuses_skin():
    ts = pytest.importorskip("torch_sim")
    from torch_sim.models.interface import validate_model_outputs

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

    # torch-sim's integer comparisons use the default floating dtype, which must be supported on MPS.
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        validate_model_outputs(ours, torch.device("mps"), torch.float32)
    finally:
        torch.set_default_dtype(default_dtype)


@mps
def test_metal_torchsim_dtype_contract(variant_cases):
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    (prog, _), = variant_cases()
    tm = load(prog, device="metal", precision="fp32")
    with pytest.raises(ValueError, match="float32"):
        TorchSimModel(tm, device=torch.device("mps"))  # default dtype is float64
