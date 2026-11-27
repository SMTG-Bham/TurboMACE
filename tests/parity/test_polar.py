"""Polar models (mace-torch's PolarMACE, MACE-POLAR): long-range electrostatics against mace-torch.

Seeded synthetic PolarMACE models (``support.polar_cases.CONFIGS``: charges and dipoles, scalar or vector field
features, one or two field steps, the self-interaction flags) on a crystal (k-space), an open molecule (real
space), a TTF slab (k-space + dipole correction), a larger crystal and a cell too small for any k-vector, each with
its own total charge, spin multiplicity and external field. The reference executor and the CPU engine (exact
radial MLP) must agree with mace-torch to the fp64 targets; fp32 relative to the magnitudes; CUDA with the CPU
engine. Forces and stress are also checked against finite differences, and the atomic charges, atomic dipoles and
total dipoles (mace-torch's ``charges``, ``density_coefficients`` and ``dipole``) against mace-torch on both
devices. Models exported with pbc_handling ``mixed_periodic`` or ``molecule_in_box`` put an open molecule in
mace-torch's box with graph_longrange's molecule-in-box corrections (the CPU engine, #511).

The mace-torch oracle needs graph_longrange and mace-torch >= 0.3.17 (on the workstation run with
``PYTHONPATH=$PWD/.conda/oracle``); without them the tests that need it are skipped. The MACE-POLAR-1-S check
(slow) reads ``$TM_POLAR1S_MODEL`` or ``~/.cache/mace/MACE-POLAR-1-S.model``.
"""

import ast
import os

import numpy as np
import pytest

from support.polar_cases import CONFIGS, graph_inputs, oracle, oracle_skip, structures, with_inputs
from support.polar_cases import check as _check
from support.polar_cases import check_multipoles_alone as _check_multipoles_alone
from support.polar_cases import check_multipoles_batch as _check_multipoles_batch
from support.devices import skip_unless_cuda
from support.tolerances import FP32_CONTRACT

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
    """Energies, forces, stress and (with and without gradients) mace-torch's atomic charges, atomic dipoles and total
    dipole of every structure; a batch gives each system what it gets alone."""
    from turbomace import load

    _, prog, singles, batch, ats = cases[name]
    tm = load(prog, radial="exact", precision=precision)
    tol = (1e-10, 1e-9, 1e-10) if precision == "fp64" else FP32_CONTRACT
    single = []
    for at, o in singles:
        g, kw = graph_inputs(o, [at])
        res = tm.compute_graph(g, node_energy=True, **kw)
        _check(at, o, res, *tol, rel=precision == "fp32")
        assert abs(res["node_energy"].sum() - res["energy"][0]) < 1e-9 * max(1.0, abs(res["energy"][0]))
        _check_multipoles_alone(tm, g, kw, o, res, precision)
        single.append(res)
    # one batch of every structure: each system as when evaluated alone (to rounding: the batch sorts the atoms
    # of all systems together)
    g, kw = graph_inputs(batch, ats)
    res = tm.compute_graph(g, **kw)
    rel = 1e-11 if precision == "fp64" else 1e-5
    for s, (at, r) in enumerate(zip(ats, single)):
        assert abs(res["energy"][s] - r["energy"][0]) <= rel * max(len(at), abs(r["energy"][0]))
    _check_multipoles_batch(res, single, ats, precision)


@needs_oracle
def test_cpu_fp32_batches_with_native_neighbors(cases):
    """Changing batch size/order must not amplify fp32 rounding through charge normalization."""
    from turbomace import load

    _, prog, _, _, ats = cases["dipoles_scalar_field"]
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
    _check(at, ref, result, *FP32_CONTRACT, rel=True)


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
    tol = (1e-10, 1e-9, 1e-10) if precision == "fp64" else FP32_CONTRACT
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

    skip_unless_cuda()
    _, prog, singles, batch, ats = cases[name]
    cpu = load(prog, radial="exact", precision="fp64")
    gpu = load(prog, radial="exact", precision=precision, device="cuda")
    single = []
    for at, o in singles + [(None, batch)]:
        atl = ats if at is None else [at]
        g, kw = graph_inputs(o, atl)
        r_c, r_g = cpu.compute_graph(g, **kw), gpu.compute_graph(g, **kw)
        if precision == "fp64":  # relative: the CPU and CUDA engines sum in different orders
            for k in ("energy", "forces", "dE_dstrain"):
                scale = max(1.0, float(np.abs(r_c[k]).max()))
                assert np.abs(r_g[k] - r_c[k]).max() <= 1e-9 * scale, k
        elif at is not None:
            _check(at, o, r_g, *FP32_CONTRACT, rel=True)
        # deterministic run to run
        r_g2 = gpu.compute_graph(g, **kw)
        assert np.array_equal(r_g["forces"], r_g2["forces"]) and np.array_equal(r_g["energy"], r_g2["energy"])
        if at is not None:
            _check_multipoles_alone(gpu, g, kw, o, r_g, precision)
            single.append(r_g)
    _check_multipoles_batch(r_g, single, ats, precision)
    # compute_torch: device tensors, the multipoles the same bits run to run and as compute_graph's
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device="cuda")  # noqa: E731
    args = (t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
            t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    r1, r2 = gpu.compute_torch(*args, **kw), gpu.compute_torch(*args, **kw)
    for k in ("charges", "dipoles", "dipole"):
        assert r1[k].device.type == "cuda" and r1[k].dtype == torch.float64
        assert torch.equal(r1[k], r2[k]), k
        assert np.array_equal(r1[k].cpu().numpy(), r_g[k]), k


@needs_oracle
@pytest.mark.cuda
def test_cuda_compute_large_batch(cases):
    """compute() from 128 atoms on CUDA (GPU neighbour list, engine-owned graph) against the CPU engine."""
    from ase.build import bulk

    from turbomace import load

    skip_unless_cuda()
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
def test_finite_differences(cases):
    """Forces of a few atoms and the strain derivative of the slab (k-space and the slab correction) against central
    differences."""
    from turbomace import load
    from turbomace.neighbors import build_graph

    _, prog, singles, _, _ = cases["dipoles"]
    at = singles[2][0]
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
        skip_unless_cuda()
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
    # The random-weight model puts ~4500 eV/A on a hydrogen of the slab: at the default 1 fs its first half-kick
    # moves it ~21 A per step, which the #382 runaway check rightly fails. 0.1 fs keeps every atom below 0.3 A.
    res = MD(tm, ensemble=NVE(), log_interval=1, timestep=0.1).run(ats, temperature=50.0, steps=2)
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

    import inspect
    import warnings

    def to_state(ats):
        # torch-sim >= 0.6 reads atoms.info into the state only when asked (system_extras_map); older releases
        # read charge and spin always, 0 when absent
        kw = {}
        if "system_extras_map" in inspect.signature(ts.io.atoms_to_state).parameters:
            kw["system_extras_map"] = {"charge": "charge", "spin": "spin"}
        return ts.io.atoms_to_state(ats, device=torch.device("cpu"), dtype=torch.float64, **kw)

    def matches(state):
        ours = TorchSimModel(load(prog, radial="exact"))(state)
        ref = MaceTorchSimModel(model, device=torch.device("cpu"))(state)
        for k in ("energy", "forces", "stress"):
            scale = max(1.0, float(ref[k].abs().max()))
            assert float((ours[k] - ref[k].to(ours[k].dtype)).abs().max()) <= 1e-9 * scale, k

    model, prog, singles, _, _ = cases["dipoles"]
    ats = [singles[0][0].copy(), singles[3][0].copy()]  # both periodic (torch-sim needs equal pbc)
    ats[0].info.update(charge=1.0, spin=2.0)
    ats[1].info.update(charge=0.0, spin=1.0)
    state = to_state(ats)
    assert state.spin.tolist() == [2.0, 1.0] and state.charge.tolist() == [1.0, 0.0]  # really on the state
    matches(state)
    for at in ats:
        at.info["spin"] = 0.0
    with pytest.warns(TurboMACEWarning, match="total_spin = 0"):
        TorchSimModel(load(prog, radial="exact"))(to_state(ats))
    bare = ts.io.atoms_to_state(ats, device=torch.device("cpu"), dtype=torch.float64)
    if getattr(bare, "spin", None) is None:  # torch-sim >= 0.6 without extras: both default to charge 0, spin 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)
            matches(bare)


@needs_oracle
def test_contracts(cases):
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
    # pbc_handling="molecule_in_box" takes open systems only (mace-torch's calculator refuses the others too), #511
    import copy

    p2 = copy.deepcopy(prog)
    for op in p2.ops:
        if op.op in ("lr_feat", "lr_energy"):
            op.attrs["mode"] = "molecule_in_box"
    tm2 = load(p2, radial="exact")
    with pytest.raises(ValueError, match="open systems only"):
        tm2.compute_graph(g, **kw)
    at_m, o_m = singles[1]
    g_m, kw_m = graph_inputs(o_m, [at_m])
    assert np.isfinite(tm2.compute_graph(g_m, **kw_m)["energy"][0])  # the engine stays usable


@needs_oracle
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_singular_open_cell_says_what_to_do(cases, device):
    """A slab or wire whose cell spans no volume along its non-periodic directions (ASE's slab cell [a, b, 0]) is
    refused by the k-space sum with a message that says what to do (#511; no vacuum length is made up for it), and
    doing it works: with atoms.center(vacuum=10.0, axis=...) the energy is mace-torch's with that cell."""
    from support.helpers import open_cell_cases

    from turbomace import load

    if device == "cuda":
        skip_unless_cuda()
    model, prog, _, _, _ = cases["dipoles"]
    tm = load(prog, radial="exact", device=device)
    want = {"slab_zero_c": ("x, y", "z", "2"), "slab_c_in_plane": ("x, y", "z", "2"),
            "wire_x": ("x", "y, z", "(1, 2)"), "wire_z_b_only": ("z", "x, y", "(0, 1)")}
    for name, (per, open_, axis) in want.items():
        at = open_cell_cases()[name][0]
        at.info.update(total_charge=1.0, total_spin=2.0, external_field=[0.0, 0.01, 0.0])
        with pytest.raises(RuntimeError) as err:
            tm.compute(at)
        msg = str(err.value)
        assert (f"polar: system 0 has a singular cell (periodic along {per} only; the cell spans no volume along "
                f"{open_}): the k-space sum of a polar model needs a cell of non-zero volume, so give each "
                "non-periodic direction a cell vector with vacuum beyond the atoms, e.g. in ASE "
                f"atoms.center(vacuum=10.0, axis={axis}); the energy depends on that vacuum length") in msg, msg
        if name in ("slab_zero_c", "wire_x"):  # the advice works (a zero vector; ASE completes the cell)
            fixed = at.copy()
            fixed.info.update(at.info)
            fixed.center(vacuum=10.0, axis=ast.literal_eval(axis))
            assert abs(np.linalg.det(fixed.cell.array)) > 1.0
            e = float(tm.compute(fixed)["energy"])
            ref = float(oracle(model, [fixed])["energy"][0])
            assert abs(e - ref) <= 1e-9 * max(1.0, abs(ref)), (name, e, ref)


# ------------------------------------------------------------------ molecule in a box (#511)
MIB_CONFIGS = ("dipoles", "charges_only", "dipoles_scalar_field")


def _mib_molecule():
    """An off-origin charged doublet molecule (atom 0 inside the extent along every axis) in a 12 A box, open."""
    from ase import Atoms

    rng = np.random.default_rng(4)
    pos = np.array([[0, 0, 0], [1.1, 0.1, 0], [-0.3, 1.0, 0.1], [0.4, -0.9, 0.6], [1.5, 1.2, -0.4],
                    [-1.2, -0.2, -0.5]], dtype=float)
    pos += rng.normal(scale=0.05, size=pos.shape) + np.array([3.0, 4.0, 5.0])
    mol = Atoms(numbers=[6, 1, 1, 8, 1, 8], positions=pos, cell=np.eye(3) * 12.0, pbc=False)
    mol.info.update(total_charge=1.0, total_spin=2.0, external_field=[0.02, -0.01, 0.03])
    return mol


def _mib_oracle(model, ats):
    """oracle() plus mace-torch's virials (-dE/dstrain; its stress is zero for open systems)."""
    o = oracle(model, ats)
    out = model(o["batch"].to_dict(), compute_force=True, compute_virials=True, training=False)
    o["virials"] = out["virials"].detach().numpy().reshape(-1, 3, 3)
    return o


@pytest.fixture(scope="module")
def mib_cases():
    """Per (config, pbc_handling): the model, its program, [(atoms, oracle)] (the open molecule in a box, the sample
    molecule with an isolated atom 20 A away and, for mixed_periodic, a crystal) and, for mixed_periodic, the
    molecule's periodic twin in the box mace-torch gives the open one (a charged molecule in a tight periodic box:
    energies of 1e3 eV)."""
    if _SKIP:
        pytest.skip(_SKIP)
    import torch

    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = {}
    for name in MIB_CONFIGS:
        for mode in ("mixed_periodic", "molecule_in_box"):
            model = make_polar_model(pbc_handling=mode, **CONFIGS[name])
            prog = export_model(model)
            assert all(op.attrs["mode"] == mode for op in prog.ops if op.op in ("lr_feat", "lr_energy"))
            mol = _mib_molecule()
            o_mol = _mib_oracle(model, [mol])
            sample = with_inputs(structures())[1]  # an open molecule with an isolated atom 20 A away (40 A cell)
            ats, twin = [(mol, o_mol), (sample, _mib_oracle(model, [sample]))], None
            if mode == "mixed_periodic":
                t = mol.copy()
                t.info.update(mol.info)
                t.set_cell(o_mol["batch"]["cell"].numpy().reshape(3, 3))
                t.pbc = True
                twin = (t, oracle(model, [t]))
                crystal = with_inputs(structures())[0]
                ats.append((crystal, _mib_oracle(model, [crystal])))
            out[name, mode] = (model, prog, ats, twin)
    return out


@needs_oracle
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("mode", ["mixed_periodic", "molecule_in_box"])
@pytest.mark.parametrize("name", MIB_CONFIGS)
def test_cpu_molecule_in_box_against_mace(mib_cases, name, mode, precision):
    """An open molecule under pbc_handling mixed_periodic / molecule_in_box: k-space in mace-torch's box around the
    atoms (extent + 2 r_max + 1 along x, y, z; the given cell is not used) plus graph_longrange's monopole, dipole and
    quadrupole corrections of the energy and the field features. Energies, forces, the strain derivative (mace-torch's
    virials), charges and dipoles against mace-torch; the same bits with another cell; compute() with the native
    neighbour list; a batch gives each system what it gets alone; the periodic twin in the same box differs."""
    from turbomace import load

    model, prog, ats, twin = mib_cases[name, mode]
    tm = load(prog, radial="exact", precision=precision)
    fp64 = precision == "fp64"
    # relative to the magnitudes in both precisions: the synthetic models give energies of 1e2-1e3 eV here
    tol = (1e-10, 1e-9, 1e-10) if fp64 else FP32_CONTRACT
    singles = []
    for at, o in ats:
        g, kw = graph_inputs(o, [at])
        res = tm.compute_graph(g, node_energy=True, **kw)
        _check(at, o, res, *tol, rel=True)
        _check_multipoles_alone(tm, g, kw, o, res, precision)
        assert abs(res["node_energy"].sum() - res["energy"][0]) < 1e-9 * max(1.0, abs(res["energy"][0]))
        dv = np.abs(res["dE_dstrain"][0] + o["virials"][0]).max()
        assert dv <= (1e-9 if fp64 else 1e-4) * max(1.0, float(np.abs(o["virials"]).max())), (at.pbc, dv)
        if not any(at.pbc):  # the cell of an open system is not used
            other = tm.compute_graph(g, node_energy=True, **dict(kw, cells=np.eye(3)[None] * 7.0))
            for k in ("energy", "forces", "dE_dstrain", "charges", "dipoles"):
                assert np.array_equal(other[k], res[k]), k
            nat = tm.compute(at)  # native neighbour list (another edge order), atoms.cell (12 or 40 A) not used
            _check(at, o, {"energy": [float(nat["energy"])], "forces": nat["forces"]}, *tol, rel=True)
        singles.append(res)
    if twin is not None:  # the molecule-in-box corrections matter: the periodic twin is another energy
        t_at, t_o = twin
        g, kw = graph_inputs(t_o, [t_at])
        rt = tm.compute_graph(g, **kw)
        assert abs(rt["energy"][0] - t_o["energy"][0]) <= tol[0] * abs(t_o["energy"][0])  # (the fp32 contract)
        assert abs(float(singles[0]["energy"][0]) - float(rt["energy"][0])) > 1.0
        batch_ats = [at for at, _ in ats] + [t_at]
        singles.append(rt)
        g, kw = graph_inputs(oracle(model, batch_ats), batch_ats)
        res = tm.compute_graph(g, **kw)
        rel = 1e-11 if fp64 else 1e-5
        for s, (at, r) in enumerate(zip(batch_ats, singles)):
            assert abs(res["energy"][s] - r["energy"][0]) <= rel * max(len(at), abs(r["energy"][0])), s
        _check_multipoles_batch(res, singles, batch_ats, precision)


@needs_oracle
def test_molecule_in_box_finite_differences(mib_cases):
    """Forces of the open molecule in a box against central differences of the energy, for an atom inside the
    extent along every axis (moving it leaves mace-torch's box unchanged; the forces are fixed-box derivatives, as
    mace-torch's)."""
    from turbomace import load

    _, prog, ats, _ = mib_cases["dipoles", "mixed_periodic"]
    tm = load(prog, radial="exact")
    at = ats[0][0]
    ref = tm.compute(at)
    for k in range(3):
        errs = []
        for h in (1e-3, 1e-4, 1e-5):
            p, m = at.copy(), at.copy()
            p.info.update(at.info)
            m.info.update(at.info)
            p.positions[0, k] += h
            m.positions[0, k] -= h
            fd = -(float(tm.compute(p, forces=False)["energy"]) - float(tm.compute(m, forces=False)["energy"])) / (2 * h)
            errs.append(abs(fd - ref["forces"][0, k]) / max(1.0, abs(fd)))
        assert min(errs) < 1e-7, (k, errs)


@needs_oracle
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["mixed_periodic", "molecule_in_box"])
@pytest.mark.parametrize("name", MIB_CONFIGS)
def test_cuda_molecule_in_box_against_cpu(mib_cases, name, mode):
    """The CUDA engine builds mace-torch's box around an open molecule and runs the molecule-in-box corrections
    (#511), as the CPU engine: energy, forces, the strain derivative, charges and dipoles against the CPU engine
    (fp64, relative to the magnitudes: the engines sum in different orders), the box following the atoms when they
    move or are stretched between calls (a stale k-vector set would show; repeated calls of one structure agree to
    the bit), and a batch of an open molecule, a molecule with a far atom and (mixed_periodic) a crystal."""
    from turbomace import load

    skip_unless_cuda()
    model, prog, ats, twin = mib_cases[name, mode]
    cpu = load(prog, radial="exact")
    gpu = load(prog, radial="exact", device="cuda")

    def close(a, b, what):
        for k in ("energy", "forces", "dE_dstrain", "charges", "dipoles"):
            if k in a and k in b:
                scale = max(1.0, float(np.abs(b[k]).max()))
                assert np.abs(np.asarray(a[k]) - np.asarray(b[k])).max() <= 1e-9 * scale, (what, k)

    for i, (at, o) in enumerate(ats):
        g, kw = graph_inputs(o, [at])
        close(gpu.compute_graph(g, **kw), cpu.compute_graph(g, **kw), f"structure {i}")
    at, o = ats[0]
    for rep in range(2):  # the same structure again: no stale geometry, same bits
        g, kw = graph_inputs(o, [at])
        r1, r2 = gpu.compute_graph(g, **kw), gpu.compute_graph(g, **kw)
        assert np.array_equal(r1["energy"], r2["energy"]) and np.array_equal(r1["forces"], r2["forces"])
    for scale in (1.3, 0.85, 1.3, 1.0):  # the box (atoms' extent) changes with the positions
        s = at.copy()
        s.info.update(at.info)
        s.positions = s.positions.mean(0) + (s.positions - s.positions.mean(0)) * scale
        rg, rc = gpu.compute(s), cpu.compute(s)
        close(rg, rc, f"stretched x{scale}")
    batch_ats = [a for a, _ in ats]
    g, kw = graph_inputs(oracle(model, batch_ats), batch_ats)
    close(gpu.compute_graph(g, **kw), cpu.compute_graph(g, **kw), "batch")


@needs_oracle
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["mixed_periodic", "molecule_in_box"])
@pytest.mark.parametrize("name", MIB_CONFIGS)
def test_cuda_molecule_in_box_fp32_against_mace(mib_cases, name, mode):
    """The fp32 CUDA engine in mace-torch's box (#511): energies, forces and multipoles against mace-torch within the
    fp32 contract, as the CPU engine's fp32 test above."""
    from turbomace import load

    skip_unless_cuda()
    _, prog, ats, _ = mib_cases[name, mode]
    gpu = load(prog, radial="exact", precision="fp32", device="cuda")
    for at, o in ats:
        g, kw = graph_inputs(o, [at])
        res = gpu.compute_graph(g, node_energy=True, **kw)
        _check(at, o, res, *FP32_CONTRACT, rel=True)
        _check_multipoles_alone(gpu, g, kw, o, res, "fp32")


@needs_oracle
@pytest.mark.cuda
@pytest.mark.parametrize("name", MIB_CONFIGS)
def test_cuda_lr_feat_tiled_k_sums_match_default(mib_cases, monkeypatch, name):
    """TM_LR_GSUM=1 (#511: the backward sums over atoms of lr_feat with a thread per k-vector) gives the default's
    energies, forces, strain derivative, charges and dipoles to rounding (1e-10 of the magnitudes, fp64); the default
    is deterministic. A batch of an open molecule in its box, a molecule with a far atom and a crystal: several
    systems, tiles that end inside a system's k-vectors."""
    from turbomace import load

    skip_unless_cuda()
    from ase.build import bulk

    model, prog, ats, _ = mib_cases[name, "mixed_periodic"]
    # and a periodic system of 48 atoms: more atoms than one tile of the atom loop (32), not a multiple of it
    big = bulk("C", "diamond", a=3.57, cubic=True) * (3, 2, 1)
    big.set_atomic_numbers(np.random.default_rng(7).choice((1, 6, 8), size=len(big)))
    big.rattle(0.1, seed=2)
    batch_ats = [a for a, _ in ats] + with_inputs([big], index=0)
    g, kw = graph_inputs(oracle(model, batch_ats), batch_ats)
    monkeypatch.delenv("TM_LR_GSUM", raising=False)
    base_model = load(prog, radial="exact", device="cuda")
    base, again = base_model.compute_graph(g, **kw), base_model.compute_graph(g, **kw)
    assert np.array_equal(base["energy"], again["energy"]) and np.array_equal(base["forces"], again["forces"])
    monkeypatch.setenv("TM_LR_GSUM", "1")
    tiled = load(prog, radial="exact", device="cuda").compute_graph(g, **kw)
    for k in ("energy", "forces", "dE_dstrain", "charges", "dipoles"):
        scale = max(1.0, float(np.abs(base[k]).max()))
        assert np.abs(np.asarray(tiled[k]) - np.asarray(base[k])).max() <= 1e-10 * scale, k


# ------------------------------------------------------------------ an open structure under pbc / slab (#511)
@pytest.fixture(scope="module")
def open_box_cases():
    """Per (config, pbc_handling "pbc" / "slab"): the model, its program, [(atoms, oracle)] for the open molecule in a
    12 A cell, the sample molecule with an isolated atom 20 A away (40 A cell) and a crystal, and the molecule's
    periodic twin in its 12 A cell (no atom within r_max of another's image: the oracle of polar_open_cell="given")."""
    if _SKIP:
        pytest.skip(_SKIP)
    import torch

    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = {}
    for name in MIB_CONFIGS:
        for mode in ("pbc", "slab"):
            model = make_polar_model(pbc_handling=mode, **CONFIGS[name])
            prog = export_model(model)
            mol = _mib_molecule()
            sample, crystal = with_inputs(structures())[1], with_inputs(structures())[0]
            ats = [(at, _mib_oracle(model, [at])) for at in (mol, sample, crystal)]
            twin = mol.copy()
            twin.info.update(mol.info)
            twin.pbc = True
            out[name, mode] = (model, prog, ats, (twin, oracle(model, [twin])))
    return out


@needs_oracle
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("mode", ["pbc", "slab"])
@pytest.mark.parametrize("name", MIB_CONFIGS)
def test_cpu_open_structure_pbc_slab_against_mace(open_box_cases, name, mode, precision):
    """An open structure under pbc_handling pbc / slab runs in mace-torch's box around its atoms by default, as
    mace-torch's calculator does (#511): energies, forces, the strain derivative (mace-torch's virials), charges and
    dipoles against mace-torch with the structure's own cell (12 or 40 A), the same bits with a zero cell, compute()
    with the native neighbour list and a zero cell; a batch gives each system what it gets alone. polar_open_cell=
    "given" (the behaviour before) gives mace-torch's energy of the periodic twin in the given cell instead."""
    from turbomace import load

    model, prog, ats, (_, o_twin) = open_box_cases[name, mode]
    tm = load(prog, radial="exact", precision=precision)
    fp64 = precision == "fp64"
    tol = (1e-10, 1e-9, 1e-10) if fp64 else FP32_CONTRACT
    # charges_only / slab is ill-conditioned in fp32 for two of the structures; its fp64 case pins them. The charged
    # molecule in the box (charges up to 9 e, forces 6e3 eV/A, energy 10 eV): mace-torch's own float32 evaluation is
    # 2.9e-4 eV/atom, 99 eV/A and 8e-3 e from its float64 one, TurboMACE fp32 2.1e-4, 62 and 5e-3 (job 62887589).
    # The crystal (periodic, not changed by #511; the slab correction of a charged 3D cell: 7.4e4 eV, forces 4.6e7
    # eV/A): mace-torch 2.5 eV/atom and 4e4 eV/A, TurboMACE 0.27 and 4.5e3 (job 62893511).
    singles, ill = [], not fp64 and (name, mode) == ("charges_only", "slab")
    ats = ats[1:2] if ill else ats
    for at, o in ats:
        g, kw = graph_inputs(o, [at])
        kw["cells"] = at.cell.array[None]  # not mace-torch's box (graph_inputs' cells): the structure's own cell
        res = tm.compute_graph(g, node_energy=True, **kw)
        _check(at, o, res, *tol, rel=True)
        _check_multipoles_alone(tm, g, kw, o, res, precision)
        assert abs(res["node_energy"].sum() - res["energy"][0]) < 1e-9 * max(1.0, abs(res["energy"][0]))
        dv = np.abs(res["dE_dstrain"][0] + o["virials"][0]).max()
        assert dv <= (1e-9 if fp64 else 1e-4) * max(1.0, float(np.abs(o["virials"]).max())), (at.pbc, dv)
        if not any(at.pbc):
            zero = tm.compute_graph(g, node_energy=True, **dict(kw, cells=np.zeros((1, 3, 3))))
            for k in ("energy", "forces", "dE_dstrain", "charges", "dipoles"):
                assert np.array_equal(zero[k], res[k]), k
            z = at.copy()
            z.info.update(at.info)
            z.set_cell(np.zeros((3, 3)))
            nat = tm.compute(z)  # native neighbour list (another edge order), a zero cell (ASE's molecule())
            _check(at, o, {"energy": [float(nat["energy"])], "forces": nat["forces"]}, *tol, rel=True)
        singles.append(res)
    batch_ats = [at for at, _ in ats]
    o_b = oracle(model, batch_ats)
    g, kw = graph_inputs(o_b, batch_ats)
    kw["cells"] = np.stack([at.cell.array for at in batch_ats])
    res = tm.compute_graph(g, **kw)
    rel = 1e-11 if fp64 else 1e-5
    for s, (at, r) in enumerate(zip(batch_ats, singles)):
        assert abs(res["energy"][s] - r["energy"][0]) <= rel * max(len(at), abs(r["energy"][0])), s
    _check_multipoles_batch(res, singles, batch_ats, precision)
    # the given cell: the periodic twin's energy and forces in that cell; the crystal unchanged, bit for bit
    given = load(prog, radial="exact", precision=precision, polar_open_cell="given")
    (mol, o_mol), _, (crystal, _) = open_box_cases[name, mode][2]
    r_g = given.compute(mol)
    _check(mol, o_twin, {"energy": [float(r_g["energy"])], "forces": r_g["forces"]}, *tol, rel=True)
    assert abs(float(r_g["energy"]) - float(o_mol["energy"][0])) > 0.1  # the two choices differ here
    assert np.array_equal(given.compute(crystal)["energy"], tm.compute(crystal)["energy"])


@needs_oracle
@pytest.mark.parametrize("mode", ["pbc", "slab"])
def test_open_structure_box_finite_differences_and_reference(open_box_cases, mode):
    """In mace-torch's box (#511): forces of an atom inside the extent along every axis against central differences
    of the energy (the box is fixed for the forces, as in mace-torch), and the reference executor against
    mace-torch."""
    from turbomace import load
    from turbomace.reference.executor import compute as ref_compute

    _, prog, ats, _ = open_box_cases["dipoles", mode]
    tm = load(prog, radial="exact")
    at, o = ats[0]
    ref = tm.compute(at)
    for k in range(3):
        errs = []
        for h in (1e-4, 1e-5, 1e-6):  # a charged molecule in a tight box (1e3 eV): steep, smaller steps than above
            p, m = at.copy(), at.copy()
            p.info.update(at.info)
            m.info.update(at.info)
            p.positions[0, k] += h
            m.positions[0, k] -= h
            fd = -(float(tm.compute(p, forces=False)["energy"]) - float(tm.compute(m, forces=False)["energy"])) / (2 * h)
            errs.append(abs(fd - ref["forces"][0, k]) / max(1.0, abs(fd)))
        assert min(errs) < 1e-7, (k, errs)
    b = o["batch"]
    r = ref_compute(prog, b["positions"].detach().numpy(), b["node_attrs"].argmax(-1).numpy(), b["edge_index"].numpy(),
                    b["unit_shifts"].numpy(), at.cell.array[None], b["batch"].numpy(), 1, pbc=np.array([at.pbc]),
                    total_charge=[at.info["total_charge"]], total_spin=[at.info["total_spin"]],
                    external_field=[at.info["external_field"]])
    _check(at, o, r, 1e-10, 1e-9, 1e-10, rel=True)
    dv = np.abs(r["stress"][0] * abs(np.linalg.det(at.cell.array)) + o["virials"][0]).max()
    assert dv <= 1e-9 * max(1.0, float(np.abs(o["virials"]).max())), dv


@needs_oracle
def test_polar_open_cell_option(open_box_cases):
    """load(polar_open_cell=) is checked, kept in the program (so a saved file or a model built from it keeps it) and
    ignored by non-polar programs; None keeps the program's choice."""
    from turbomace import load
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.polar import open_cell

    _, prog, ats, _ = open_box_cases["dipoles", "pbc"]
    assert open_cell(prog) == "box"
    with pytest.raises(ValueError, match="polar_open_cell"):
        load(prog, radial="exact", polar_open_cell="cell")
    given = load(prog, radial="exact", polar_open_cell="given")
    assert open_cell(given.program) == "given" and open_cell(prog) == "box"  # a copy: the caller's program unchanged
    at = ats[0][0]
    again = load(given.program, radial="exact")
    assert np.array_equal(again.compute(at)["energy"], given.compute(at)["energy"])
    back = load(given.program, radial="exact", polar_open_cell="box")
    assert np.array_equal(back.compute(at)["energy"], load(prog, radial="exact").compute(at)["energy"])
    plain = export_model(make_model())
    assert load(plain, radial="exact", polar_open_cell="given").program is plain


def _open_state(mol, device="cpu"):
    """A torch-sim state of the open molecule with its charge and multiplicity, and the same molecule for compute().
    A torch-sim state carries no external field, so the molecule's field is set to zero for compute()."""
    import inspect

    import torch
    import torch_sim as ts

    at = mol.copy()
    at.info.update(total_charge=mol.info["total_charge"], total_spin=mol.info["total_spin"],
                   charge=mol.info["total_charge"], spin=mol.info["total_spin"], external_field=[0.0, 0.0, 0.0])
    kw = {}
    if "system_extras_map" in inspect.signature(ts.io.atoms_to_state).parameters:
        kw["system_extras_map"] = {"charge": "charge", "spin": "spin"}
    state = ts.io.atoms_to_state([at], device=torch.device(device), dtype=torch.float64, **kw)
    assert state.charge.tolist() == [1.0] and state.spin.tolist() == [2.0]
    return state, at


@needs_oracle
@pytest.mark.parametrize("mode", ["pbc", "slab"])
def test_torchsim_open_cell_defaults_to_given(open_box_cases, mode, tmp_path):
    """TorchSimModel's polar_open_cell defaults to "given" (#511): an open structure under pbc / slab runs in the
    state's cell, as mace-torch's torch-sim model and as load(polar_open_cell="given"). A loaded model with the box
    is not changed (the adapter wraps a model built from its program); "box" and None keep the loaded model."""
    import torch

    pytest.importorskip("torch_sim")
    pytest.importorskip("mace.calculators.mace_torchsim")
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    from turbomace import load
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.polar import open_cell
    from turbomace.torchsim import TorchSimModel

    model, prog, ats, _ = open_box_cases["dipoles", mode]
    state, at = _open_state(ats[0][0])
    boxed = load(prog, radial="exact")
    ts_model = TorchSimModel(boxed)
    assert ts_model.tm is not boxed and open_cell(ts_model.tm.program) == "given"
    assert open_cell(boxed.program) == "box"  # the caller's model unchanged
    out = ts_model(state)
    want = load(prog, radial="exact", polar_open_cell="given").compute(at)
    scale = max(1.0, abs(float(want["energy"])))
    assert abs(float(out["energy"][0]) - float(want["energy"])) <= 1e-10 * scale
    assert float((out["forces"] - torch.as_tensor(want["forces"])).abs().max()) <= 1e-9 * max(1.0, float(abs(want["forces"]).max()))
    ref = MaceTorchSimModel(model, device=out["energy"].device)(state)  # mace-torch's torch-sim model: the state's cell
    for k in ("energy", "forces"):
        s = max(1.0, float(ref[k].abs().max()))
        assert float((out[k] - ref[k].to(out[k].dtype)).abs().max()) <= 1e-9 * s, k
    box = boxed.compute(at)
    assert abs(float(box["energy"]) - float(want["energy"])) > 0.1  # the two choices differ here
    for value in ("box", None):
        kept = TorchSimModel(boxed, polar_open_cell=value)
        assert kept.tm is boxed
        assert abs(float(kept(state)["energy"][0]) - float(box["energy"])) <= 1e-10 * max(1.0, abs(float(box["energy"])))
    with pytest.raises(ValueError, match="polar_open_cell"):
        TorchSimModel(boxed, polar_open_cell="cell")
    path = tmp_path / "polar.tmace"
    prog.save(str(path))
    assert open_cell(TorchSimModel(str(path), radial="exact").tm.program) == "given"  # loaded with the choice
    assert open_cell(TorchSimModel(str(path), radial="exact", polar_open_cell=None).tm.program) == "box"
    plain = load(export_model(make_model()), radial="exact")
    assert TorchSimModel(plain).tm is plain  # not polar: nothing to change


@needs_oracle
@pytest.mark.cuda
def test_cuda_open_structure_pbc_slab(open_box_cases):
    """CUDA builds mace-torch's box around an open structure under pbc / slab (#511), as the CPU engine: energy,
    forces, strain derivative, charges and dipoles against the CPU engine with the structure's own cell, with a zero
    cell (the cell is not used) and over repeated calls; a periodic structure is unchanged; with
    polar_open_cell="given" it runs in the given cell, as the CPU engine does with that option."""
    from turbomace import load

    skip_unless_cuda()
    for mode in ("pbc", "slab"):
        _, prog, ats, _ = open_box_cases["dipoles", mode]
        (mol, o_mol), _, (crystal, o_c) = ats
        gpu = load(prog, radial="exact", device="cuda")
        cpu_box = load(prog, radial="exact")
        g, kw = graph_inputs(o_mol, [mol])
        kw["cells"] = mol.cell.array[None]
        want = cpu_box.compute_graph(g, **kw)
        for kw_i in (kw, dict(kw, cells=np.zeros((1, 3, 3))), kw):
            got = gpu.compute_graph(g, **kw_i)
            for k in ("energy", "forces", "dE_dstrain", "charges", "dipoles"):
                scale = max(1.0, float(np.abs(want[k]).max()))
                assert np.abs(np.asarray(got[k]) - np.asarray(want[k])).max() <= 1e-9 * scale, (mode, k)
        r = gpu.compute(crystal)
        assert abs(float(r["energy"]) - float(o_c["energy"][0])) <= 1e-9 * max(1.0, abs(float(o_c["energy"][0])))
        gpu_g = load(prog, radial="exact", device="cuda", polar_open_cell="given")
        cpu_g = load(prog, radial="exact", polar_open_cell="given")
        r_g, r_c = gpu_g.compute_graph(g, **kw), cpu_g.compute_graph(g, **kw)
        for k in ("energy", "forces", "charges", "dipoles"):
            scale = max(1.0, float(np.abs(r_c[k]).max()))
            assert np.abs(r_g[k] - r_c[k]).max() <= 1e-9 * scale, k
        try:  # TorchSimModel defaults to the given cell, so a model loaded with the box runs there too
            from turbomace.torchsim import TorchSimModel
        except ImportError:
            continue
        state, at = _open_state(mol, device="cuda")
        out = TorchSimModel(gpu)(state)
        want = cpu_g.compute(at)
        assert abs(float(out["energy"][0]) - float(want["energy"])) <= 1e-9 * max(1.0, abs(float(want["energy"])))


POLAR1 = {s: os.environ.get(f"TM_POLAR1{s}_MODEL", os.path.expanduser(f"~/.cache/mace/MACE-POLAR-1-{s}.model"))
          for s in ("S", "M", "L")}


@pytest.mark.slow
@pytest.mark.parametrize("size", ["S", "M", "L"])
@pytest.mark.parametrize("device,precision", [("cpu", "fp64"), ("cpu", "fp32"),
                                              pytest.param("cuda", "fp64", marks=pytest.mark.cuda),
                                              pytest.param("cuda", "fp32", marks=pytest.mark.cuda)])
def test_mace_polar_1(size, device, precision):
    """MACE-POLAR-1-S, -M and -L on NaCl, a cation and water in a field against mace-torch's calculator (exact radial
    MLP): energies, forces, stress, atomic charges and total dipoles (#511: M and L as S)."""
    if _SKIP:
        pytest.skip(_SKIP)
    POLAR1S = POLAR1[size]
    if not os.path.exists(POLAR1S):
        pytest.skip(f"set TM_POLAR1{size}_MODEL to the MACE-POLAR-1-{size} checkpoint")
    if device == "cuda":
        skip_unless_cuda()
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
