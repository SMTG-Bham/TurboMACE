"""Polar models (mace-torch's PolarMACE, MACE-POLAR): long-range electrostatics against mace-torch.

Seeded synthetic PolarMACE models (``support.polar_cases.CONFIGS``: charges and dipoles, scalar or vector field
features, one or two field steps, the self-interaction flags) on a crystal (k-space), an open molecule (real
space), a TTF slab (k-space + dipole correction), a larger crystal and a cell too small for any k-vector, each with
its own total charge, spin multiplicity and external field. The reference executor and the CPU engine (exact
radial MLP) must agree with mace-torch to the fp64 targets; fp32 relative to the magnitudes; CUDA with the CPU
engine. Forces and stress are also checked against finite differences, and the atomic charges, atomic dipoles and
total dipoles (mace-torch's ``charges``, ``density_coefficients`` and ``dipole``) against mace-torch on both
devices.

The mace-torch oracle needs graph_longrange and mace-torch >= 0.3.17 (on the workstation run with
``PYTHONPATH=$PWD/.conda/oracle``); without them the tests that need it are skipped. The MACE-POLAR-1-S check
(slow) reads ``$TM_POLAR1S_MODEL`` or ``~/.cache/mace/MACE-POLAR-1-S.model``.
"""

import os

import numpy as np
import pytest

from support.polar_cases import CONFIGS, graph_inputs, oracle, oracle_skip, structures, with_inputs

_SKIP = oracle_skip()
needs_oracle = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")


@pytest.fixture(scope="module")
def cases():
    """Per config: (mace model, program, [(atoms, oracle)] for every structure alone, batch oracle)."""
    if _SKIP:
        pytest.skip(_SKIP)
    import torch

    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = {}
    ats = with_inputs(structures())
    for name, kw in CONFIGS.items():
        model = make_polar_model(**kw)
        prog = export_model(model)
        out[name] = (model, prog, [(at, oracle(model, [at])) for at in ats], oracle(model, ats), ats)
    return out


def _check(at, ref, res, tol_e, tol_f, tol_s, rel=False):
    n = len(at)
    se = max(1.0, abs(float(ref["energy"][0])) / n) if rel else 1.0
    sf = max(1.0, float(np.abs(ref["forces"]).max())) if rel else 1.0
    de = abs(float(res["energy"][0]) - float(ref["energy"][0])) / n
    df = float(np.abs(res["forces"] - ref["forces"]).max())
    assert de <= tol_e * se, (at.get_chemical_formula(), de)
    assert df <= tol_f * sf, (at.get_chemical_formula(), df)
    if all(at.pbc):
        st = res["dE_dstrain"][0] / abs(np.linalg.det(at.cell.array))
        ss = max(1.0, float(np.abs(ref["stress"]).max())) if rel else 1.0
        ds = float(np.abs(st - ref["stress"][0]).max())
        assert ds <= tol_s * ss, (at.get_chemical_formula(), ds)


@needs_oracle
@pytest.mark.parametrize("name", list(CONFIGS))
def test_reference_executor_against_mace(cases, name):
    from turbomace.reference.executor import compute as ref_compute

    _, prog, singles, _, _ = cases[name]
    for at, o in singles:
        b = o["batch"]
        r = ref_compute(prog, b["positions"].detach().numpy(), b["node_attrs"].argmax(-1).numpy(),
                        b["edge_index"].numpy(), b["unit_shifts"].numpy(), b["cell"].numpy().reshape(-1, 3, 3),
                        b["batch"].numpy(), 1, pbc=np.array([at.pbc]), total_charge=[at.info["total_charge"]],
                        total_spin=[at.info["total_spin"]], external_field=[at.info["external_field"]])
        r["dE_dstrain"] = r["stress"] * abs(np.linalg.det(at.cell.array))
        _check(at, o, r, 1e-10, 1e-9, 1e-10)


@needs_oracle
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", list(CONFIGS))
def test_cpu_engine_against_mace(cases, name, precision):
    from turbomace import load

    _, prog, singles, batch, ats = cases[name]
    tm = load(prog, radial="exact", precision=precision)
    tol = (1e-10, 1e-9, 1e-10) if precision == "fp64" else (2e-5, 2e-4, 2e-5)
    single = []
    for at, o in singles:
        g, kw = graph_inputs(o, [at])
        res = tm.compute_graph(g, node_energy=True, **kw)
        _check(at, o, res, *tol, rel=precision == "fp32")
        assert abs(res["node_energy"].sum() - res["energy"][0]) < 1e-9 * max(1.0, abs(res["energy"][0]))
        single.append(res)
    # one batch of every structure: each system as when evaluated alone (to rounding: the batch sorts the atoms
    # of all systems together)
    g, kw = graph_inputs(batch, ats)
    res = tm.compute_graph(g, **kw)
    rel = 1e-11 if precision == "fp64" else 1e-5
    for s, (at, r) in enumerate(zip(ats, single)):
        assert abs(res["energy"][s] - r["energy"][0]) <= rel * max(len(at), abs(r["energy"][0]))


@needs_oracle
@pytest.mark.parametrize("name", ["dipoles_scalar_field", "si_flags"])
def test_cpu_fp32_batches_with_native_neighbors(cases, name):
    """Changing batch size/order must not amplify fp32 rounding through charge normalization."""
    from turbomace import load

    _, prog, _, _, ats = cases[name]
    tm = load(prog, radial="exact", precision="fp32")
    singles = [tm.compute(at) for at in ats]
    # Native neighbour ordering differs from the oracle's; cross the row-block boundary too.
    for ids in (list(range(5)), list(reversed(range(5))), list(range(5)) * 2, list(range(5)) * 4):
        batch = [ats[i] for i in ids]
        got = tm.compute(batch)
        offset = 0
        for s, i in enumerate(ids):
            want, n = singles[i], len(ats[i])
            assert abs(got["energy"][s] - want["energy"]) <= 1e-5 * max(n, abs(want["energy"]))
            f = got["forces"][offset:offset + n]
            assert np.abs(f - want["forces"]).max() <= 2e-4 * max(1.0, np.abs(want["forces"]).max())
            offset += n
        tm.engine.release_workspace()
        again = tm.compute(batch)
        for key in ("energy", "forces", "stress", "charges", "dipoles", "dipole"):
            np.testing.assert_array_equal(again[key], got[key], err_msg=key)


@needs_oracle
@pytest.mark.parametrize("width", [16, 65])
def test_cpu_fp32_tensor_product_shared_input(cases, width):
    """Both derivative contributions survive when the dot product reads one feature value twice."""
    from copy import deepcopy

    from turbomace import load
    from turbomace.reference.executor import compute as ref_compute

    _, original, singles, _, _ = cases["charges_one_step"]
    if width != 16:
        from turbomace._testing import make_polar_model
        from turbomace.export.mace_export import export_model

        original = export_model(make_polar_model(hidden=f"{width}x0e+{width}x1o", **CONFIGS["charges_one_step"]))
    prog = deepcopy(original)
    dot = next(op for op in prog.ops if op.op == "dot_uvu")
    assert dot.attrs["irreps_in1"] == dot.attrs["irreps_in2"]
    dot.inputs[1] = dot.inputs[0]
    at, o = singles[0]
    b = o["batch"]
    ref = ref_compute(prog, b["positions"].detach().numpy(), b["node_attrs"].argmax(-1).numpy(),
                      b["edge_index"].numpy(), b["unit_shifts"].numpy(), b["cell"].numpy().reshape(-1, 3, 3),
                      b["batch"].numpy(), 1, pbc=np.array([at.pbc]), total_charge=[at.info["total_charge"]],
                      total_spin=[at.info["total_spin"]], external_field=[at.info["external_field"]])
    g, kw = graph_inputs(o, [at])
    result = load(prog, radial="exact", precision="fp32").compute_graph(g, **kw)
    _check(at, ref, result, 2e-5, 2e-4, 2e-5, rel=True)


@needs_oracle
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_cpu_polar_channel_tails_and_workspace(precision):
    """Wide odd channel counts enter the packed kernel, including its padded tail and cache reuse."""
    from turbomace import load
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    model = make_polar_model(hidden="65x0e+65x1o", num_interactions=1, recursion_steps=1)
    tm = load(export_model(model), radial="exact", precision=precision)
    ats = with_inputs(structures())[:2]
    tol = (1e-10, 1e-9, 1e-10) if precision == "fp64" else (2e-5, 2e-4, 2e-5)
    for at in ats:
        ref = oracle(model, [at])
        graph, kw = graph_inputs(ref, [at])
        _check(at, ref, tm.compute_graph(graph, **kw), *tol, rel=precision == "fp32")
    singles = [tm.compute(at) for at in ats]
    rel = 1e-11 if precision == "fp64" else 1e-5
    for ids in ([0, 1], [1, 0, 1], [0, 1] * 9):
        got = tm.compute([ats[i] for i in ids])
        offset = 0
        for s, i in enumerate(ids):
            want, n = singles[i], len(ats[i])
            assert abs(got["energy"][s] - want["energy"]) <= rel * max(n, abs(want["energy"]))
            assert np.abs(got["forces"][offset:offset + n] - want["forces"]).max() <= rel * max(1, np.abs(want["forces"]).max())
            offset += n
        tm.engine.release_workspace()
        assert tm.engine.memory_report()["op_workspaces"] == 0


@needs_oracle
@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", list(CONFIGS))
def test_cuda_against_cpu_and_mace(cases, name, precision):
    import torch

    from turbomace import load

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    _, prog, singles, batch, ats = cases[name]
    cpu = load(prog, radial="exact", precision="fp64")
    gpu = load(prog, radial="exact", precision=precision, device="cuda")
    for at, o in singles + [(None, batch)]:
        atl = ats if at is None else [at]
        g, kw = graph_inputs(o, atl)
        r_c, r_g = cpu.compute_graph(g, **kw), gpu.compute_graph(g, **kw)
        if precision == "fp64":  # relative: the CPU and CUDA engines sum in different orders
            for k in ("energy", "forces", "dE_dstrain"):
                scale = max(1.0, float(np.abs(r_c[k]).max()))
                assert np.abs(r_g[k] - r_c[k]).max() <= 1e-9 * scale, k
        elif at is not None:
            _check(at, o, r_g, 2e-5, 2e-4, 2e-5, rel=True)
        # deterministic run to run
        r_g2 = gpu.compute_graph(g, **kw)
        assert np.array_equal(r_g["forces"], r_g2["forces"]) and np.array_equal(r_g["energy"], r_g2["energy"])


def _check_multipoles(o, res, tol):
    """Charges, Cartesian atomic dipoles and total dipoles against mace-torch, relative to the magnitudes."""
    dc = o["density_coefficients"]
    p = dc[:, [3, 1, 2]] if dc.shape[1] == 4 else np.zeros((len(dc), 3))  # [q, p_y, p_z, p_x]
    assert res["dipoles"].shape == p.shape
    for k, ref in (("charges", o["charges"]), ("dipoles", p), ("dipole", o["dipole"])):
        scale = max(1.0, float(np.abs(ref).max()))
        assert float(np.abs(res[k] - ref).max()) <= tol * scale, (k, float(np.abs(res[k] - ref).max()), scale)


@needs_oracle
@pytest.mark.parametrize("device,precision", [("cpu", "fp64"), ("cpu", "fp32"),
                                              pytest.param("cuda", "fp64", marks=pytest.mark.cuda),
                                              pytest.param("cuda", "fp32", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("name", list(CONFIGS))
def test_charges_and_dipoles_against_mace(cases, name, device, precision):
    """compute_graph returns mace-torch's atomic charges, atomic dipoles and total dipole of every structure, with
    and without gradients (the multipoles are kept to the end of the call either way); a batch gives each system
    what it gets alone."""
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
    from turbomace import load

    _, prog, singles, batch, ats = cases[name]
    tm = load(prog, radial="exact", device=device, precision=precision)
    # fp32: up to 1.2e-5 of the magnitudes from mace-torch (charge equilibration in the field steps)
    tol = 1e-10 if precision == "fp64" else 5e-5
    single = []
    for at, o in singles:
        g, kw = graph_inputs(o, [at])
        res = tm.compute_graph(g, **kw)
        _check_multipoles(o, res, tol)
        assert res["dipole"].shape == (1, 3)
        e_only = tm.compute_graph(g, forces=False, virial=False, **kw)
        for k in ("charges", "dipoles", "dipole"):
            assert np.array_equal(e_only[k], res[k]), k
        single.append(res)
    g, kw = graph_inputs(batch, ats)
    res = tm.compute_graph(g, **kw)
    sys_of = np.repeat(np.arange(len(ats)), [len(at) for at in ats])
    rel = 1e-11 if precision == "fp64" else 1e-4  # fp32: the batch sorts the atoms of all systems together
    for s, r in enumerate(single):
        for k, got in (("charges", res["charges"][sys_of == s]), ("dipoles", res["dipoles"][sys_of == s]),
                       ("dipole", res["dipole"][s:s + 1])):
            assert np.abs(got - r[k]).max() <= rel * max(1.0, float(np.abs(r[k]).max())), (s, k)
    if device == "cuda":  # compute_torch: device tensors, the same bits run to run
        import torch

        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device="cuda")  # noqa: E731
        args = (t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
                t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
        r1, r2 = tm.compute_torch(*args, **kw), tm.compute_torch(*args, **kw)
        for k in ("charges", "dipoles", "dipole"):
            assert r1[k].device.type == "cuda" and r1[k].dtype == torch.float64
            assert torch.equal(r1[k], r2[k]), k
            assert np.array_equal(r1[k].cpu().numpy(), res[k]), k


@needs_oracle
@pytest.mark.cuda
def test_cuda_compute_large_batch(cases):
    """compute() from 128 atoms on CUDA (GPU neighbour list, engine-owned graph) against the CPU engine."""
    import torch
    from ase.build import bulk

    from turbomace import load

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    _, prog, singles, _, _ = cases["dipoles"]
    big = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
    big.set_atomic_numbers(np.random.default_rng(7).choice((1, 6, 8), size=len(big)))
    big.rattle(0.1, seed=7)
    big.info.update(total_charge=1.0, total_spin=2.0, external_field=[0.0, 0.05, 0.0])
    ats = [big] + [at for at, _ in singles[:3]]
    r_c = load(prog, radial="exact").compute(ats)
    r_g = load(prog, radial="exact", device="cuda").compute(ats)
    for k in ("energy", "forces", "stress", "charges", "dipoles", "dipole"):
        scale = max(1.0, float(np.abs(r_c[k]).max()))
        assert np.abs(np.asarray(r_g[k]) - np.asarray(r_c[k])).max() <= 1e-9 * scale, k


@needs_oracle
@pytest.mark.parametrize("which", [0, 1, 2])  # crystal, molecule, slab
def test_finite_differences(cases, which):
    """Forces of a few atoms and (for periodic cells) the strain derivative against central differences."""
    from turbomace import load
    from turbomace.neighbors import build_graph

    _, prog, singles, _, _ = cases["dipoles"]
    at = singles[which][0]
    tm = load(prog, radial="exact")

    def run(a, forces=True):
        g, cells, pbcs = build_graph([a], tm.r_max, tm.species_of)
        return tm.compute_graph(g, forces=forces, virial=forces, cells=cells, pbc=pbcs,
                                total_charges=[a.info["total_charge"]], total_spins=[a.info["total_spin"]],
                                external_fields=[a.info["external_field"]])

    ref = run(at)
    for i in (0, len(at) - 1):  # the synthetic models are steep: the best step of a sweep (as in item 2)
        for k in range(3):
            errs = []
            for h in (1e-3, 1e-4, 1e-5):
                p, m = at.copy(), at.copy()
                p.info.update(at.info)
                m.info.update(at.info)
                p.positions[i, k] += h
                m.positions[i, k] -= h
                fd = -(run(p, False)["energy"][0] - run(m, False)["energy"][0]) / (2 * h)
                errs.append(abs(fd - ref["forces"][i, k]) / max(1.0, abs(fd)))
            assert min(errs) < 1e-7, (i, k, errs)
    if any(at.pbc):
        for a, b in ((0, 0), (2, 2), (0, 1), (1, 2)):
            errs = []
            for eps in (1e-4, 1e-5, 1e-6):
                vals = []
                for sgn in (1, -1):
                    strain = np.eye(3)
                    strain[a, b] += sgn * eps / (1 if a == b else 2)
                    strain[b, a] = strain[a, b]
                    s = at.copy()
                    s.info.update(at.info)
                    s.set_cell(at.cell.array @ strain, scale_atoms=True)
                    vals.append(run(s, False)["energy"][0])
                fd = (vals[0] - vals[1]) / (2 * eps)
                errs.append(abs(fd - ref["dE_dstrain"][0][a, b]) / max(1.0, abs(fd)))
            assert min(errs) < 1e-7, (a, b, errs)


@needs_oracle
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_compute_and_ase_calculator_read_inputs(cases, device, monkeypatch):
    """compute() and the ASE calculator read charge, spin and field from atoms.info and notice their changes."""
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        # The packed host shortcuts must preserve polar inputs and charge/dipole outputs too.
        monkeypatch.setenv("TM_PACKED_IO", "1")
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    model, prog, singles, _, _ = cases["dipoles"]
    tm = load(prog, radial="exact", device=device)
    at, o = singles[2]  # the slab
    r = tm.compute(at)
    assert abs(float(r["energy"]) - float(o["energy"][0])) < 1e-9
    assert r["dipole"].shape == (3,) and r["charges"].shape == (len(at),)
    assert np.abs(r["charges"] - o["charges"]).max() < 1e-10 and np.abs(r["dipole"] - o["dipole"][0]).max() < 1e-10
    rb = tm.compute([at, singles[0][0]])  # a batch: per-atom outputs concatenated, one dipole per structure
    assert rb["dipole"].shape == (2, 3) and rb["dipoles"].shape == (len(at) + len(singles[0][0]), 3)
    calc = TurboMACECalculator(tm)
    assert {"charges", "dipole"} <= set(calc.implemented_properties)
    a = at.copy()
    a.info.update(at.info)
    a.calc = calc
    e1 = a.get_potential_energy()
    if device == "cpu":
        assert np.array_equal(a.get_charges(), r["charges"]) and np.array_equal(a.get_dipole_moment(), r["dipole"])
    else:  # the CUDA skin list and compute() can order the edges differently
        np.testing.assert_allclose(a.get_charges(), r["charges"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(a.get_dipole_moment(), r["dipole"], rtol=1e-10, atol=1e-10)
    a.info["total_charge"] = a.info["total_charge"] + 1.0
    e2 = a.get_potential_energy()
    assert e2 != e1
    a2 = a.copy()
    a2.info.update(a.info)
    assert abs(e2 - float(oracle(model, [a2])["energy"][0])) < 1e-9
    a.info["external_field"] = [0.0, 0.0, 0.2]
    assert a.get_potential_energy() != e2


@needs_oracle
def test_batched_drivers_pass_inputs(cases):
    """relax and md read each structure's charge, spin and field: their first energies equal compute()'s."""
    from turbomace import load
    from turbomace.md import MD, NVE
    from turbomace.relax import NoCell, Relaxation

    _, prog, singles, _, _ = cases["dipoles"]
    tm = load(prog, radial="exact")
    ats = [at for at, _ in singles[:3]]  # crystal, molecule, slab
    ref = [float(tm.compute(at)["energy"]) for at in ats]
    res = MD(tm, ensemble=NVE(), log_interval=1).run(ats, temperature=50.0, steps=2)
    for r, e in zip(res, ref):
        assert not r.failed
        assert abs(r.log["energy"][0] - e) <= 1e-9 * max(1.0, abs(e))
    rel = Relaxation(tm, cell=NoCell()).run(ats, steps=3)
    assert all(np.isfinite(r.energy) and not r.failed for r in rel)


@needs_oracle
def test_torchsim_model_matches_mace_torchsim(cases):
    """The torch-sim model reads state.charge and state.spin (the multiplicity) as mace-torch's torch-sim model."""
    import torch
    import torch_sim as ts

    pytest.importorskip("mace.calculators.mace_torchsim")
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    from turbomace import TurboMACEWarning, load
    from turbomace.torchsim import TorchSimModel

    model, prog, singles, _, _ = cases["dipoles"]
    ats = [singles[0][0].copy(), singles[3][0].copy()]  # both periodic (torch-sim needs equal pbc)
    ats[0].info.update(charge=1.0, spin=2.0)
    ats[1].info.update(charge=0.0, spin=1.0)
    state = ts.io.atoms_to_state(ats, device=torch.device("cpu"), dtype=torch.float64)
    ours = TorchSimModel(load(prog, radial="exact"))(state)
    ref = MaceTorchSimModel(model, device=torch.device("cpu"))(state)
    for k in ("energy", "forces", "stress"):
        scale = max(1.0, float(ref[k].abs().max()))
        assert float((ours[k] - ref[k].to(ours[k].dtype)).abs().max()) <= 1e-9 * scale, k
    for at in ats:
        at.info.pop("spin")
    zero = ts.io.atoms_to_state(ats, device=torch.device("cpu"), dtype=torch.float64)  # torch-sim's spin 0
    with pytest.warns(TurboMACEWarning, match="total_spin = 0"):
        TorchSimModel(load(prog, radial="exact"))(zero)


@needs_oracle
def test_contracts(cases):
    import turbomace._core as core
    from turbomace import load

    _, prog, singles, _, _ = cases["dipoles"]
    tm = load(prog, radial="exact")
    at, o = singles[0]
    g, kw = graph_inputs(o, [at])
    with pytest.raises(ValueError, match="cells"):
        tm.compute_graph(g)
    with pytest.raises(ValueError, match="total_charge"):
        tm.compute_graph(g, **dict(kw, total_charges=[np.nan]))
    with pytest.raises(ValueError, match="external_field"):
        tm.compute_graph(g, **dict(kw, external_fields=[[0.0, 1.0]]))
    tm.compute_graph(g, **kw)
    tm.engine.release_workspace()  # the multipoles of the last call are gone with the arena
    with pytest.raises(RuntimeError, match="node_output"):
        tm.engine.node_output(tm._rho_id, np.empty((len(at), 4)))
    if getattr(core, "has_metal", False):
        with pytest.raises(ValueError, match="Metal"):
            load(prog, device="metal", precision="fp32")
    # molecule-in-box electrostatics are not implemented: an open system under mixed_periodic raises
    import copy

    p2 = copy.deepcopy(prog)
    for op in p2.ops:
        if op.op in ("lr_feat", "lr_energy"):
            op.attrs["mode"] = "mixed_periodic"
    tm2 = load(p2, radial="exact")
    at_m, o_m = singles[1]
    g_m, kw_m = graph_inputs(o_m, [at_m])
    with pytest.raises(ValueError, match="molecule-in-box"):
        tm2.compute_graph(g_m, **kw_m)


POLAR1S = os.environ.get("TM_POLAR1S_MODEL", os.path.expanduser("~/.cache/mace/MACE-POLAR-1-S.model"))


@pytest.mark.slow
@pytest.mark.parametrize("device,precision", [("cpu", "fp64"), ("cpu", "fp32"),
                                              pytest.param("cuda", "fp64", marks=pytest.mark.cuda),
                                              pytest.param("cuda", "fp32", marks=pytest.mark.cuda)])
def test_mace_polar_1_s(device, precision):
    """MACE-POLAR-1-S on NaCl, a cation and water in a field against mace-torch's calculator (exact radial MLP):
    energies, forces, stress, atomic charges and total dipoles."""
    if _SKIP:
        pytest.skip(_SKIP)
    if not os.path.exists(POLAR1S):
        pytest.skip("set TM_POLAR1S_MODEL to the MACE-POLAR-1-S checkpoint")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
    from ase.build import molecule
    from ase.build import bulk as ase_bulk
    from mace.calculators import MACECalculator

    from turbomace import load
    from turbomace.ase import TurboMACECalculator
    from turbomace.export.mace_export import export_model

    mc = MACECalculator(model_paths=POLAR1S, device="cpu", default_dtype="float64", model_type="PolarMACE")
    tc = TurboMACECalculator(load(export_model(mc.models[0]), device=device, precision=precision, radial="exact"))
    nacl = ase_bulk("NaCl", "rocksalt", a=5.64) * (2, 2, 2)
    nacl.rattle(0.05, seed=1)
    ion = molecule("CH3CH2OH")
    ion.rattle(0.05, seed=2)
    ion.info.update(charge=1, spin=2)
    water = molecule("H2O")
    water.info["external_field"] = [0.0, 0.0, 0.05]
    tol_e, tol_f = (1e-10, 1e-9) if precision == "fp64" else (2e-6, 2e-5)
    tol_q = 1e-10 if precision == "fp64" else 5e-5
    for at in (nacl, ion, water):
        res = []
        for calc in (mc, tc):
            a = at.copy()
            a.info.update(at.info)
            a.calc = calc
            res.append((a.get_potential_energy(), a.get_forces(), a.get_stress() if all(a.pbc) else np.zeros(6),
                        np.asarray(calc.results["charges"]), np.asarray(calc.results["dipole"]).reshape(3)))
        assert abs(res[0][0] - res[1][0]) / len(at) < tol_e
        assert np.abs(res[0][1] - res[1][1]).max() < tol_f
        assert np.abs(res[0][2] - res[1][2]).max() < tol_e
        for k in (3, 4):  # charges (mace-torch keeps them in results without listing the property), dipole
            assert np.abs(res[0][k] - res[1][k]).max() < tol_q * max(1.0, float(np.abs(res[0][k]).max())), k
