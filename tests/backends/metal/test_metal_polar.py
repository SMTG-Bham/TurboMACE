"""Metal backend: polar models (mace-torch's PolarMACE, MACE-POLAR).

The polar ops (fukui, dot_uvu, scale_uvu, node_mlp, lr_feat, lr_energy) run on the host in float64 inside the Metal
engine, as on the CPU and CUDA engines (metal_polar.mm). Every config of ``support.polar_cases`` on every structure
(k-space crystal, open molecule, slab with the dipole correction, a larger crystal, a cell without k-vectors; each
with its own total charge, spin multiplicity and external field), alone and as one batch: energies, forces, stress
and the multipoles against the CPU fp32 engine (same spline radial) and against mace-torch to the fp32 targets.
Needs the polar oracle (graph_longrange and mace-torch >= 0.3.17; ``PYTHONPATH=$PWD/.conda/oracle``).
"""

import numpy as np
import pytest

from support.polar_cases import (CONFIGS, check, check_multipoles_alone, check_multipoles_batch, graph_inputs, oracle,
                                 oracle_skip, structures, with_inputs)
from support.devices import requires_metal
from support.tolerances import FP32_CONTRACT

torch = pytest.importorskip("torch")

_SKIP = oracle_skip()
pytestmark = [pytest.mark.metal,
              requires_metal,
              pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")]

KEYS = ("energy", "forces", "dE_dstrain", "charges", "dipoles", "dipole")


@pytest.fixture(scope="module")
def cases():
    """Per config: (mace model, program, [(atoms, oracle)] for every structure alone, batch oracle, atoms)."""
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = {}
    ats = with_inputs(structures())
    for name, kw in CONFIGS.items():
        model = make_polar_model(**kw)
        out[name] = (model, export_model(model), [(at, oracle(model, [at])) for at in ats], oracle(model, ats), ats)
    return out


def _against_cpu(atl, r_c, r_m):
    """Metal against the CPU fp32 engine: energies per atom, forces and stress to the fp32 targets (relative to the
    magnitudes), the multipoles as the fp32 batch check."""
    n = np.array([len(at) for at in atl])
    se = np.maximum(1.0, np.abs(r_c["energy"]) / n)
    assert np.all(np.abs(r_m["energy"] - r_c["energy"]) / n <= 2e-5 * se)
    assert np.abs(r_m["forces"] - r_c["forces"]).max() <= 2e-4 * max(1.0, float(np.abs(r_c["forces"]).max()))
    for s, at in enumerate(atl):
        if any(at.pbc):  # dE/dstrain of every periodic system (the slab included), relative to its magnitude
            w_c, w_m = r_c["dE_dstrain"][s], r_m["dE_dstrain"][s]
            assert np.abs(w_m - w_c).max() <= 2e-4 * max(1.0, float(np.abs(w_c).max())), at.get_chemical_formula()
        if all(at.pbc):  # stress to the fp32 target
            vol = abs(np.linalg.det(at.cell.array))
            st_c, st_m = r_c["dE_dstrain"][s] / vol, r_m["dE_dstrain"][s] / vol
            assert np.abs(st_m - st_c).max() <= 2e-5 * max(1.0, float(np.abs(st_c).max())), at.get_chemical_formula()
    for k in ("charges", "dipoles", "dipole"):
        assert np.abs(r_m[k] - r_c[k]).max() <= 1e-4 * max(1.0, float(np.abs(r_c[k]).max())), k


@pytest.mark.parametrize("name", list(CONFIGS))
def test_metal_polar_against_cpu_and_mace(cases, name):
    """Every structure alone and the batch: Metal against the CPU fp32 engine and (alone) mace-torch, deterministic
    run to run, the multipoles the same with and without gradients, and a batch gives each system its own."""
    from turbomace import load

    _, prog, singles, batch, ats = cases[name]
    cpu = load(prog, precision="fp32")
    met = load(prog, device="metal", precision="fp32")
    single = []
    for at, o in singles + [(None, batch)]:
        atl = ats if at is None else [at]
        g, kw = graph_inputs(o, atl)
        r_c, r_m = cpu.compute_graph(g, **kw), met.compute_graph(g, **kw)
        assert all(r_m[k].dtype == np.float64 for k in KEYS)
        _against_cpu(atl, r_c, r_m)
        r_m2 = met.compute_graph(g, **kw)
        for k in KEYS:
            assert np.array_equal(r_m[k], r_m2[k]), k
        if at is not None:
            check(at, o, r_m, *FP32_CONTRACT, rel=True)
            check_multipoles_alone(met, g, kw, o, r_m, "fp32")
            single.append(r_m)
    check_multipoles_batch(r_m, single, ats, "fp32")


def test_metal_polar_compute_and_mps_tensors(cases):
    """compute() reads charge, spin and field from atoms.info; compute_torch on MPS tensors (float32 in, float32 out)
    gives what compute_graph gives, to the float32 rounding of its inputs."""
    from turbomace import load

    if not torch.backends.mps.is_available():
        pytest.skip("needs torch MPS")
    _, prog, _, batch, ats = cases["dipoles"]
    cpu = load(prog, precision="fp32")
    met = load(prog, device="metal", precision="fp32")
    r_c, r_m = cpu.compute(ats), met.compute(ats)
    for k in ("energy", "forces", "stress", "charges", "dipoles", "dipole"):
        a, b = np.asarray(r_c[k]), np.asarray(r_m[k])
        assert np.abs(b - a).max() <= 2e-4 * max(1.0, float(np.abs(a).max())), k
    changed = [at.copy() for at in ats[:1]]
    changed[0].info.update(ats[0].info, total_charge=ats[0].info["total_charge"] + 1.0)
    assert float(met.compute(changed)["energy"][0]) != float(r_m["energy"][0])

    g, kw = graph_inputs(batch, ats)
    ref = met.compute_graph(g, **kw)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device="mps")  # noqa: E731
    args = (t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32),
            t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float32), g.n_systems)
    r1, r2 = met.compute_torch(*args, **kw), met.compute_torch(*args, **kw)
    for k in KEYS:
        assert r1[k].device.type == "mps" and r1[k].dtype == torch.float32, k
        assert torch.equal(r1[k], r2[k]), k
        got = r1[k].cpu().double().numpy()
        assert np.abs(got - ref[k]).max() <= 2e-4 * max(1.0, float(np.abs(ref[k]).max())), k
    # an engine-owned graph (#391): the polar path on MPS falls back to the host compute() without edge arrays
    from turbomace import next_graph_version

    v = next_graph_version()
    img = batch["batch"]["unit_shifts"].numpy()
    met.prepare_graph(*args[1:5], t(img, torch.int32), g.n_systems, v)
    owned = met.compute_torch(*args[:3], None, None, None, g.n_systems, v,
                              **dict(kw, cells=torch.as_tensor(kw["cells"], dtype=torch.float64)))
    for k in KEYS:
        assert np.abs(owned[k].cpu().double().numpy() - r1[k].cpu().double().numpy()).max() <= \
            2e-5 * max(1.0, float(np.abs(ref[k]).max())), k


def test_metal_polar_contracts(cases):
    """The polar input checks and the engine's errors reach Python on Metal, and the engine stays usable after an
    error raised inside a polar op (a periodic system under ``molecule_in_box``); an open molecule under it (the
    molecule-in-box corrections of the CPU ops, #511) as on the CPU."""
    import copy

    from turbomace import load

    _, prog, singles, _, _ = cases["dipoles"]
    met = load(prog, device="metal", precision="fp32")
    at, o = singles[0]
    g, kw = graph_inputs(o, [at])
    with pytest.raises(RuntimeError, match="node_output"):
        met.engine.node_output(met._rho_id, np.empty((len(at), 4)))
    with pytest.raises(ValueError, match="cells"):
        met.compute_graph(g)
    p2 = copy.deepcopy(prog)
    for op in p2.ops:
        if op.op in ("lr_feat", "lr_energy"):
            op.attrs["mode"] = "molecule_in_box"
    met2, cpu2 = load(p2, device="metal", precision="fp32"), load(p2, precision="fp32")
    with pytest.raises(ValueError, match="open systems only"):
        met2.compute_graph(g, **kw)
    at_m, o_m = singles[1]
    g_m, kw_m = graph_inputs(o_m, [at_m])
    _against_cpu([at_m], cpu2.compute_graph(g_m, **kw_m), met2.compute_graph(g_m, **kw_m))


def test_metal_polar_torchsim_mps(cases):
    """torch-sim on MPS hands the cells, periodic flags, charge and spin of the state to a polar model."""
    ts = pytest.importorskip("torch_sim")
    from turbomace import load
    from turbomace.torchsim import TorchSimModel

    if not torch.backends.mps.is_available():
        pytest.skip("needs torch MPS")
    _, prog, _, _, ats = cases["dipoles"]
    met = load(prog, device="metal", precision="fp32")
    model = TorchSimModel(met, dtype=torch.float32)
    for at in ats[:2]:  # crystal, molecule
        a = at.copy()
        a.info.update(at.info, external_field=[0.0, 0.0, 0.0])  # torch-sim states carry no field
        st = ts.io.atoms_to_state([a], device=torch.device("mps"), dtype=torch.float32)
        st.charge = torch.tensor([a.info["total_charge"]], dtype=torch.float32, device="mps")
        st.spin = torch.tensor([a.info["total_spin"]], dtype=torch.float32, device="mps")
        want = float(met.compute(a)["energy"])
        assert abs(float(model(st)["energy"][0]) - want) <= 1e-5 * max(len(a), abs(want))
