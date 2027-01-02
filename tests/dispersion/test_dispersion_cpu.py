"""Host (CPU, OpenMP float64) D3/D4 dispersion: pinned oracles, CUDA parity and CPU-model integration."""

import json

import numpy as np
import pytest

from support.dispersion_helpers import periodic_water as _periodic_water
from support.dispersion_helpers import BOHR, HARTREE, FIXTURES, fixture_config as _config, fixture_geometry as _geometry

from turbomace import Dispersion, _core, load

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

CUTOFFS = {"cn": 6, "disp2": 8, "disp3": 6}

# (model, fixture file, name, parameter set). One row per code path: damping without and with ATM, ATM only,
# zero damping, the D3 ATM exponent other than 16 (P4), the D4 charge-scaling and weighting constants (Q7, Q9),
# 0D/1D/2D/3D, unwrapped and charged cells, EEQ edge cases, extreme coordination, the cutoff edges; the coverage
# rows hold every element of the reference data.
ORACLE_ROWS = [
    ("d3", "molecules", "water", "P1"),
    ("d3", "molecules", "water_dimer", "P2"),
    ("d3", "molecules", "mixed_fragment", "P4"),
    ("d3", "molecules", "water_dimer_compressed", "P5"),
    ("d3", "trimers", "cno_scalene", "P6"),
    ("d3", "trimers", "ar3_linear", "P2"),
    ("d3", "trimers", "edge_atm_outside", "P2"),
    ("d3", "periodic", "kr_one_atom_triclinic", "P2"),
    ("d3", "periodic", "skewed_triclinic", "P1"),
    ("d3", "periodic", "nacl_primitive", "P6"),
    ("d3", "periodic", "c_tiny_cubic", "P1"),
    ("d3", "partial_pbc", "graphene_slab", "P2"),
    ("d3", "partial_pbc", "carbon_wire", "P1"),
    ("d3", "extreme_cn", "h_in_c18_cn16.5", "P2"),
    ("d3", "extreme_cn", "isolated_pair", "P1"),
    *[("d3", "dimers", f"edge_{edge}_{side}", "P1") for edge in ("disp2", "cn")
      for side in ("below", "exact", "above")],
    ("d3", "dimers", "dimer_1_1_0.5", "P1"),
    ("d3", "dimers", "dimer_103_103_c6", "P5"),
    *[("d3", "coverage", f"coverage_{k}", "P2") for k in range(9)],
    ("d4", "molecules", "water", "Q1"),
    ("d4", "molecules", "water_dimer", "Q2"),
    ("d4", "molecules", "mixed_fragment", "Q7"),
    ("d4", "molecules", "benzene", "Q9"),
    ("d4", "molecules", "water_dimer_compressed", "Q5"),
    ("d4", "trimers", "cno_scalene", "Q6"),
    ("d4", "trimers", "ar3_linear", "Q2"),
    ("d4", "trimers", "edge_atm_outside", "Q2"),
    ("d4", "periodic", "skewed_triclinic", "Q2"),
    ("d4", "periodic", "skewed_triclinic_cation", "Q1"),
    ("d4", "periodic", "skewed_triclinic_unwrapped", "Q1"),
    ("d4", "periodic", "kr_one_atom_triclinic", "Q2"),
    ("d4", "periodic", "elongated_cell", "Q1"),
    ("d4", "periodic", "caf2_primitive", "Q2"),
    ("d4", "periodic", "c_tiny_cubic", "Q1"),
    ("d4", "cell_dependence", "mgo_replica_2x2x2", "Q1"),
    ("d4", "eeq_stress", "hydrogen_cluster_indefinite", "Q1"),
    ("d4", "eeq_stress", "hydrogen_solid", "Q1"),
    ("d4", "eeq_stress", "lih_compressed", "Q1"),
    ("d4", "extreme_cn", "h_in_c18_cn16.5", "Q2"),
    ("d4", "extreme_cn", "c_in_c24_cap", "Q2"),
    ("d4", "extreme_cn", "isolated_pair", "Q1"),
    ("d4", "ions", "sulfate", "Q2"),
    ("d4", "ions", "hexaaqua_iron", "Q2"),
    ("d4", "ions", "water_half_cation", "Q2"),
    *[("d4", "coverage", f"coverage_{k}", "Q2") for k in range(9)],
    *[("d4", "dimers", f"edge_{edge}_{side}", "Q1") for edge in ("disp2", "cn", "eeq_cn")
      for side in ("below", "exact", "above")],
    ("d4", "dimers", "dimer_1_1_0.5", "Q1"),
    ("d4", "dimers", "dimer_103_103_c6", "Q5"),
    ("d4", "partial_pbc", "graphene_slab_tilted_vacuum_as_3d", "Q1"),
    ("d4", "zeta", "periodic_h_dianion", "Q2"),
]
# rows that also run the pointer path (gather, scatter) against evaluate
POINTER_ROWS = {("d3", "partial_pbc", "graphene_slab", "P2"), ("d4", "ions", "sulfate", "Q2"),
                ("d4", "periodic", "skewed_triclinic_cation", "Q1")}


def _rows():
    rows = {}
    for model, version in (("d3", "1.6.0"), ("d4", "4.2.0")):
        for path in sorted((FIXTURES / f"dft{model}-{version}").glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if "name" in row and not row.get("known_issue"):
                    rows[model, path.stem, row["name"], row["parameter_set"]] = row
    missing = [key for key in ORACLE_ROWS if key not in rows]
    if missing:
        raise LookupError(f"pinned dispersion oracle rows missing from {FIXTURES}: {missing}")
    return [pytest.param(key[0], rows[key], key in POINTER_ROWS, id="-".join(key)) for key in ORACLE_ROWS]


def _host_ptr(context, positions, cell, pbc, n, charges=False, initial=0.0, accumulate=False):
    out = {"energy": np.full(1, initial), "forces": np.full((n, 3), initial),
           "virial": np.full((3, 3), initial), "node_energy": np.full(n, initial)}
    if charges:
        out["charges"] = np.full(n, initial)
    ptr = lambda key: out[key].ctypes.data if key in out else 0  # noqa: E731
    x = np.ascontiguousarray(positions, dtype=np.float64)
    context.compute_ptr(x.ctypes.data, cell, pbc, ptr("energy"), ptr("forces"), ptr("virial"),
                        ptr("node_energy"), ptr("charges"), 0, accumulate)
    out["energy"] = out["energy"][0]
    return out


@pytest.mark.parametrize("model,row,pointer", _rows())
def test_host_matches_pinned_dispersion_oracles(model, row, pointer):
    config = _config(model, row)
    positions, cell, pbc = _geometry(row)
    context = config.create_context(row["numbers"], device="cpu")
    host = context.evaluate(positions, cell, pbc, True, True, True)
    reference = {"energy": row["energy"] * HARTREE}
    if row.get("gradient") is not None:
        reference["forces"] = -np.array(row["gradient"]) * HARTREE / BOHR
    if row.get("virial") is not None:
        reference["virial"] = np.array(row["virial"]) * HARTREE
    if model == "d4" and row.get("charges") is not None:
        reference["charges"] = row["charges"]
    for key, value in reference.items():
        np.testing.assert_allclose(host[key], value, rtol=2e-10, atol=2e-9, err_msg=key)
    np.testing.assert_allclose(host["node_energy"].sum(), host["energy"], rtol=0, atol=2e-10)
    if pointer:  # the pointer path (gather, scatter) agrees with evaluate
        resident = _host_ptr(config.create_context(row["numbers"], device="cpu"), positions, cell, pbc,
                             len(positions), charges=model == "d4")
        for key in ("energy", "forces", "virial", "node_energy") + (("charges",) if model == "d4" else ()):
            np.testing.assert_allclose(resident[key], host[key], rtol=1e-13, atol=1e-13, err_msg=key)


def _crystal(seed, n=24, box=7.5, numbers=(1, 6, 7, 8)):
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    positions = (grid + 0.5) * (box / 3) + rng.normal(scale=0.15, size=(n, 3))
    cell = np.array([[box, 0.3, 0.0], [0.0, box * 1.05, 0.2], [0.1, 0.0, box * 0.95]])
    return rng.choice(numbers, size=n).astype(np.int32), positions, cell


@pytest.mark.parametrize("model", ["d3", "d4"])
@pytest.mark.parametrize("periodic", [False, True])
def test_host_derivatives_by_finite_difference(model, periodic):
    numbers, positions, cell = _crystal(5, n=10)
    config = Dispersion(model=model, method="pbe", atm=True, cutoff=CUTOFFS, skin=0.0)
    pbc = [periodic] * 3
    context = config.create_context(numbers, device="cpu")
    ref = context.evaluate(positions, cell, pbc, True, True, True)
    h = 1e-5
    for atom, axis in ((0, 0), (3, 2), (7, 1)):
        e = []
        for sign in (-1, 1):
            x = positions.copy()
            x[atom, axis] += sign * h
            e.append(context.evaluate(x, cell, pbc, False, False, False)["energy"])
        np.testing.assert_allclose((e[1] - e[0]) / (2 * h), -ref["forces"][atom, axis], rtol=1e-6, atol=1e-8)
    for mode in (np.diag([1.0, 0, 0]), np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]])):
        e = []
        for sign in (-1, 1):
            deformation = np.eye(3) + sign * h * mode
            e.append(context.evaluate(positions @ deformation, cell @ deformation, pbc,
                                      False, False, False)["energy"])
        np.testing.assert_allclose((e[1] - e[0]) / (2 * h), np.sum(ref["virial"] * mode), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_host_skin_reuse_matches_forced_rebuild(monkeypatch, model):
    monkeypatch.setenv("TM_ATM_SIMD", "2")  # the three-body term over a neighbour list, also in D3
    numbers, positions, cell = _crystal(11)
    config = Dispersion(model=model, method="pbe", atm=True, cutoff=CUTOFFS, skin=0.5)
    cached = config.create_context(numbers, device="cpu")
    fresh = Dispersion(model=model, method="pbe", atm=True, cutoff=CUTOFFS, skin=0.0)
    rng = np.random.default_rng(3)
    for step in range(4):
        x = positions + rng.normal(scale=0.02, size=positions.shape)
        strained = cell @ (np.eye(3) + 0.002 * step * np.diag([1.0, -0.5, 0.3]))
        x = x @ np.linalg.solve(cell, strained)
        a = cached.evaluate(x, strained, [True] * 3, True, True, True)
        b = fresh.create_context(numbers, device="cpu").evaluate(x, strained, [True] * 3, True, True, True)
        for key in ("energy", "forces", "virial", "node_energy"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-12, err_msg=key)
    stats = cached.stats
    assert stats["evaluations"] == 4 and stats["rebuilds"] == 1
    cached.invalidate_neighbors()
    cached.evaluate(positions, cell, [True] * 3, True, False, False)
    assert cached.stats["rebuilds"] == 2


def test_host_large_cell_bins_agree_with_brute_force_cell():
    # 600 atoms of a supercell take the binned builder; the same crystal as one
    # small cell (brute force) has the same energy per atom.
    numbers, positions, cell = _crystal(17, n=8, box=4.0, numbers=(6,))
    reps = (5, 5, 6)
    shifts = np.stack(np.meshgrid(*[np.arange(r) for r in reps], indexing="ij"), -1).reshape(-1, 3)
    big_x = (positions[None] + (shifts @ cell)[:, None]).reshape(-1, 3)
    big_cell = cell * np.array(reps)[:, None]
    config = Dispersion(model="d3", method="pbe", atm=False, cutoff={"cn": 8, "disp2": 12})
    small = config.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, False)
    big = config.create_context(np.tile(numbers, len(shifts)), device="cpu").evaluate(
        big_x, big_cell, [True] * 3, True, True, False)
    np.testing.assert_allclose(big["energy"] / len(shifts), small["energy"], rtol=1e-11)
    np.testing.assert_allclose(big["forces"], np.tile(small["forces"], (len(shifts), 1)), atol=1e-11)
    np.testing.assert_allclose(big["virial"] / len(shifts), small["virial"], rtol=1e-10, atol=1e-12)


def test_host_refuses_huge_image_enumeration_before_allocating(monkeypatch):
    """One atom in a 0.01 A cube with a 12 A pair cutoff (plus the default skin) is within 32000 images along
    each direction but spans about 1e10 images, more image sites than the neighbour search's limit for thin cells,
    2^28: the builder refuses it before it allocates (the binned builder's per-image lists alone were hundreds of GB)."""
    monkeypatch.delenv("TM_NL_MAX_POINTS", raising=False)
    config = Dispersion(model="d3", method="pbe", atm=False, cutoff={"cn": 8, "disp2": 12})
    context = config.create_context(np.array([6], dtype=np.int32), device="cpu")
    with pytest.raises(RuntimeError, match=r"the cell is too thin for the dispersion cutoff: \d+ periodic images "
                                           r"\(\d+ x \d+ x \d+\) of 1 atoms make [0-9.e+]+ image sites, more than "
                                           r"268435456 \(TM_NL_MAX_POINTS raises the limit\)"):
        context.evaluate(np.zeros((1, 3)), np.eye(3) * 0.01, [True] * 3, True, True, False)


def test_host_accumulate_and_index_scatter():
    numbers, positions, cell = _crystal(23, n=12)
    config = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
    order = np.random.default_rng(1).permutation(2 * len(numbers))[: len(numbers)].astype(np.int32)
    glob = np.zeros((2 * len(numbers), 3))
    glob[order] = positions
    direct = config.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, True)
    context = config.create_context(numbers, device="cpu", indices=order)
    n = 2 * len(numbers)
    out = _host_ptr(context, glob, cell, [True] * 3, n, charges=True, initial=1.5, accumulate=True)
    np.testing.assert_allclose(out["energy"], direct["energy"] + 1.5, rtol=1e-14)
    np.testing.assert_allclose(out["forces"][order], direct["forces"] + 1.5, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(out["charges"][order], direct["charges"], rtol=1e-14, atol=1e-14)
    others = np.setdiff1d(np.arange(n), order)
    assert np.all(out["forces"][others] == 1.5) and np.all(out["node_energy"][others] == 1.5)
    assert np.all(out["charges"][others] == 1.5)
    np.testing.assert_allclose(out["virial"], direct["virial"] + 1.5, rtol=1e-14)


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_host_rejects_invalid_geometry_and_recovers(model):
    numbers, positions, cell = _crystal(29, n=6)
    context = Dispersion(model=model, method="pbe", cutoff=CUTOFFS).create_context(numbers, device="cpu")
    good = context.evaluate(positions, cell, [False] * 3, True, False, False)
    bad = positions.copy()
    bad[2, 1] = np.nan
    with pytest.raises(RuntimeError, match="finite"):
        context.evaluate(bad, cell, [False] * 3, True, False, False)
    coincident = positions.copy()
    coincident[1] = coincident[0]
    with pytest.raises(RuntimeError, match="closer"):
        context.evaluate(coincident, cell, [False] * 3, True, False, False)
    again = context.evaluate(positions, cell, [False] * 3, True, False, False)
    np.testing.assert_array_equal(again["forces"], good["forces"])
    partial = context.evaluate(positions, cell, [True, False, False], True, False, False)  # a wire (for D4)
    assert np.isfinite(partial["energy"]) and np.isfinite(partial["forces"]).all()
    empty = Dispersion(model=model, method="pbe").create_context(np.zeros(0, np.int32), device="cpu")
    result = empty.evaluate(np.zeros((0, 3)), cell, [False] * 3, True, True, True)
    assert result["energy"] == 0 and result["forces"].shape == (0, 3)
    np.testing.assert_array_equal(result["virial"], np.zeros((3, 3)))


def test_d4_converged_ewald_and_charge_update():
    numbers, positions, cell = _crystal(31, n=10)
    up = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
    conv = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS, ewald="converged")
    a = up.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, False)
    b = conv.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, False)
    assert abs(a["energy"] - b["energy"]) < 1e-3 * abs(a["energy"])
    np.testing.assert_allclose(a["charges"].sum(), 0.0, atol=1e-12)
    context = up.create_context(numbers, device="cpu")
    context.set_charge(1.0)
    charged = context.evaluate(positions, cell, [True] * 3, True, True, False)
    np.testing.assert_allclose(charged["charges"].sum(), 1.0, atol=1e-12)
    fresh = up.create_context(numbers, device="cpu", charge=1.0).evaluate(positions, cell, [True] * 3, True, True, False)
    np.testing.assert_allclose(charged["energy"], fresh["energy"], rtol=1e-14)


_TEAM_SCRIPT = """
import sys, numpy as np
from turbomace import Dispersion
data = np.load(sys.argv[1])
out = {}
for model in ("d3", "d4"):
    config = Dispersion(model=model, method="pbe", atm=True, cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    for periodic in (False, True):
        result = config.create_context(data["numbers"], device="cpu").evaluate(
            data["positions"], data["cell"], [periodic] * 3, True, True, True)
        for key in ("energy", "forces", "virial", "node_energy"):
            out[f"{model}-{periodic}-{key}"] = np.asarray(result[key])
np.savez(sys.argv[2], **out)
"""


def test_host_threads_smaller_team_than_max_threads(tmp_path):
    """OpenMP teams smaller than omp_get_max_threads() (OMP_THREAD_LIMIT, OMP_DYNAMIC, nested
    regions) leave per-thread scatter buffers unused; the reductions must skip them."""
    from support.process_helpers import python_env, run_python
    numbers, positions, cell = _crystal(17, n=27, box=8.0)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    results = {}
    for name, env in (("serial", {"OMP_NUM_THREADS": "1"}),
                      ("limited", {"OMP_NUM_THREADS": "8", "OMP_THREAD_LIMIT": "2"})):
        out = tmp_path / f"{name}.npz"
        run_python(_TEAM_SCRIPT, geometry, out, env=python_env(env), timeout=300)
        results[name] = np.load(out)
    assert len(results["serial"].files) == 16
    for key in results["serial"].files:
        np.testing.assert_allclose(results["limited"][key], results["serial"][key], rtol=1e-12, atol=1e-12,
                                   err_msg=key)


def test_host_d4_dense_eeq_limit_is_actionable(monkeypatch):
    numbers, positions, cell = _crystal(19, n=10)
    config = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
    monkeypatch.setenv("TM_EEQ_CHOLESKY", "0")  # the packed matrix of so few atoms takes more than the dense one
    monkeypatch.setenv("TM_EEQ_MAX_BYTES", str(8 * 11 * 11 - 1))  # one byte below the 11 x 11 matrix
    context = config.create_context(numbers, device="cpu")
    for pbc in ([False] * 3, [True] * 3):
        with pytest.raises(RuntimeError, match="dense 11 x 11.*O\\(N\\^3\\).*CUDA model"):
            context.evaluate(positions, cell, pbc, True, True, True)
    monkeypatch.setenv("TM_EEQ_MAX_BYTES", str(8 * 11 * 11))
    ok = config.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, True)
    monkeypatch.delenv("TM_EEQ_MAX_BYTES")
    ref = config.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, True)
    np.testing.assert_array_equal(ok["forces"], ref["forces"])
    monkeypatch.setenv("TM_EEQ_MAX_BYTES", "lots")
    with pytest.raises(ValueError, match="TM_EEQ_MAX_BYTES"):
        config.create_context(numbers, device="cpu")


def test_host_d4_warns_for_large_systems(monkeypatch):
    from turbomace import dispersion as dispersion_module
    from turbomace._warn import TurboMACEWarning
    monkeypatch.setattr(dispersion_module, "_HOST_EEQ_WARN_ATOMS", 5)
    numbers = np.full(6, 8, np.int32)
    with pytest.warns(TurboMACEWarning, match="O\\(N\\^3\\)"):
        Dispersion(model="d4", method="pbe").create_context(numbers, device="cpu")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        Dispersion(model="d3", method="pbe").create_context(numbers, device="cpu")
        Dispersion(model="d4", method="pbe").create_context(numbers[:5], device="cpu")


# --------------------------------------------------------------------------- CPU against CUDA

@pytest.mark.cuda
@pytest.mark.parametrize("model,periodic,ewald", [
    ("d3", False, "upstream"), ("d3", True, "upstream"), ("d4", False, "upstream"),
    ("d4", True, "upstream"), ("d4", True, "converged")])
def test_host_matches_cuda_dispersion(model, periodic, ewald):
    torch = pytest.importorskip("torch")
    if not (getattr(_core, "has_dispersion", False) and torch.cuda.is_available()):
        pytest.skip("needs the CUDA dispersion build and a device")
    numbers, positions, cell = _crystal(41, n=27, box=8.0)
    config = Dispersion(model=model, method="pbe", atm=True, ewald=ewald,
                        cutoff={"cn": 9, "disp2": 14, "disp3": 9})
    pbc = [periodic] * 3
    host = config.create_context(numbers, device="cpu").evaluate(positions, cell, pbc, True, True, True)
    cuda = config.create_context(numbers, 0).evaluate(positions, cell, pbc, True, True, True)
    for key in ("energy", "forces", "virial", "node_energy") + (("charges",) if model == "d4" else ()):
        np.testing.assert_allclose(host[key], cuda[key], rtol=1e-10, atol=1e-11, err_msg=key)


# --------------------------------------------------------------------------- CPU models


@pytest.fixture(scope="module")
def program():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    return export_model(make_model(hidden="4x0e+4x1o", max_ell=1, correlation=2))


def _independent(base, config, atoms):
    result = base.compute(atoms, node_energy=True)
    charge = config.charges_from_atoms([atoms])[0]
    correction = config.create_context(atoms.numbers, device="cpu", charge=charge).evaluate(
        atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    vol = atoms.get_volume() if atoms.pbc.all() else None
    return {"energy": result["energy"] + correction["energy"],
            "forces": result["forces"] + correction["forces"],
            "stress": result["stress"] + (correction["virial"] / vol if vol else 0),
            "node_energy": result["node_energy"] + correction["node_energy"]}


@pytest.mark.parametrize("kind,precision", [("d3", "fp64"), ("d4", "fp64"), ("d4", "fp32")])
def test_cpu_combined_outputs_equal_independent_correction(program, kind, precision):
    from turbomace.neighbors import build_graph
    from support.helpers import sample_structures

    atoms = sample_structures()[0].copy()
    atoms.pbc = False
    config = Dispersion(model=kind, method="pbe", cutoff=CUTOFFS)
    base = load(program, precision=precision)
    combined = load(program, precision=precision, dispersion=config)
    graph, cells, pbcs = build_graph([atoms], base.r_max, base.species_of)
    reference = base.compute_graph(graph, node_energy=True)
    context = config.create_context(atoms.numbers, device="cpu", single_pairs=precision == "fp32")
    correction = context.evaluate(atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    actual = combined.compute_graph(graph, node_energy=True, cells=cells, pbc=pbcs)
    if kind == "d4":  # the terms of the triangles in the model's precision
        assert combined._dispersion_state.contexts[0].info["atm_single"] == (precision == "fp32")
    np.testing.assert_allclose(actual["energy"], reference["energy"] + correction["energy"], atol=1e-9)
    np.testing.assert_allclose(actual["forces"], reference["forces"] + correction["forces"], atol=1e-9)
    np.testing.assert_allclose(actual["dE_dstrain"], reference["dE_dstrain"] + correction["virial"], atol=1e-9)
    np.testing.assert_allclose(actual["node_energy"], reference["node_energy"] + correction["node_energy"], atol=1e-9)
    with pytest.raises(ValueError, match="requires cells and pbc"):
        combined.compute_graph(graph)
    # compute_torch and the autograd op on CPU tensors
    import torch
    from turbomace.torch_op import energy
    tensor = lambda value, dtype: torch.as_tensor(np.ascontiguousarray(value), dtype=dtype)  # noqa: E731
    positions = tensor(graph.positions, torch.float64).requires_grad_(True)
    args = [tensor(v, torch.int32) for v in (graph.species, graph.system, graph.sender, graph.receiver)]
    values = energy(combined, positions, *args, tensor(graph.shifts, torch.float64), 1, cells=cells, pbc=pbcs)
    gradient, = torch.autograd.grad(values.sum(), positions)
    np.testing.assert_allclose(values.detach().numpy(), actual["energy"], atol=1e-9)
    np.testing.assert_allclose(gradient.numpy(), -actual["forces"], atol=1e-9)


def test_cpu_interleaved_batch_and_ase(program):
    from turbomace import Graph, next_graph_version
    from turbomace.ase import TurboMACECalculator
    from turbomace.neighbors import build_graph

    config = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
    combined = load(program, dispersion=config)
    reference_model = load(program, dispersion=config)
    base = load(program)
    first = _periodic_water()
    second = first.copy()
    second.positions[1, 0] += 0.05
    first.info["total_charge"], second.info["total_charge"] = -1.0, 1.0
    graph, cells, pbcs = build_graph([first, second], combined.r_max, combined.species_of)
    n = len(first)
    order = np.stack([np.arange(n), np.arange(n, 2 * n)], axis=1).reshape(-1)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    interleaved = Graph(graph.positions[order], graph.species[order], graph.system[order],
                        inverse[graph.sender].astype(np.int32), inverse[graph.receiver].astype(np.int32),
                        graph.shifts, 2, next_graph_version())
    refs = [reference_model.compute(at, node_energy=True) for at in (first, second)]
    actual = combined.compute_graph(interleaved, node_energy=True, cells=cells, pbc=pbcs, total_charges=[-1.0, 1.0])
    np.testing.assert_allclose(actual["energy"], [r["energy"] for r in refs], atol=1e-9)
    np.testing.assert_allclose(actual["forces"], np.concatenate([r["forces"] for r in refs])[order], atol=1e-9)
    np.testing.assert_allclose(actual["node_energy"], np.concatenate([r["node_energy"] for r in refs])[order],
                               atol=1e-9)
    for r, at in zip(refs, (first, second)):
        expected = _independent(base, config, at)
        np.testing.assert_allclose(r["energy"], expected["energy"], atol=1e-9, rtol=1e-9)
    # ASE: a charge-only change must invalidate the cached result.
    atoms = _periodic_water()
    atoms.calc = TurboMACECalculator(combined)
    for step in range(2):
        if step:
            atoms.info["total_charge"] = 1.0
        expected = _independent(base, config, atoms)
        np.testing.assert_allclose(atoms.get_potential_energy(), expected["energy"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_forces(), expected["forces"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_stress(voigt=False), expected["stress"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_potential_energies(), expected["node_energy"], atol=1e-9, rtol=1e-9)


def test_cpu_torchsim_includes_dispersion(program):
    ts = pytest.importorskip("torch_sim")
    import torch
    from turbomace.torchsim import TorchSimModel

    config = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
    combined = load(program, dispersion=config)
    base = load(program)
    atoms = [_periodic_water(), _periodic_water()]
    atoms[1].positions[2, 1] += 0.02
    state = ts.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    result = TorchSimModel(combined, skin=0.5)(state)
    expected = [_independent(base, config, at) for at in atoms]
    np.testing.assert_allclose(result["energy"].numpy(), [e["energy"] for e in expected], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(result["forces"].numpy(), np.concatenate([e["forces"] for e in expected]),
                               atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(result["stress"].numpy(), [e["stress"] for e in expected], atol=1e-9, rtol=1e-9)


def test_cpu_relax_and_md_run_with_dispersion(program):
    from turbomace.md import NVE, MD
    from turbomace.relax import Relaxation

    config = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
    model = load(program, dispersion=config)
    atoms = _periodic_water()
    relaxed = Relaxation(model).run([atoms], steps=5)
    assert len(relaxed) == 1
    trajectory = MD(model, ensemble=NVE(), timestep=0.5).run([atoms], steps=3)
    assert trajectory is not None


@pytest.mark.parametrize("config", [dict(model="d4"), dict(model="d3", atm=True)], ids=["d4", "d3-atm"])
def test_md_evaluates_the_dispersion_every_few_steps(program, config, tmp_path):
    """The model without its correction as the fast model: from its file with one engine, or loaded again with two."""
    from turbomace.md import NVE, MD
    from turbomace.md._multistep import CorrectionSplit

    model, path = load(program, dispersion=Dispersion(method="pbe", cutoff=CUTOFFS, **config)), tmp_path / "model.tmace"
    program.save(path)
    atoms = [_periodic_water(), _periodic_water()]
    atoms[1].info["total_charge"] = 1.0
    atoms[1].rattle(0.02, seed=3)
    drivers = [MD(model, ensemble=NVE(), timestep=0.5, log_interval=4, log_stress=True, **split)
               for split in (dict(fast_model=path, full_every=4), dict(fast_model=load(program), full_every=4), {})]
    one, two, every = (md.run(atoms, steps=24, return_stats=True) for md in drivers)
    assert [isinstance(md.__dict__.get("_split_model"), CorrectionSplit) for md in drivers] == [True, False, False]
    assert one[1].full_evaluations == two[1].full_evaluations == 7
    for a, b, c, start in zip(one[0], two[0], every[0], atoms):
        np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, atol=1e-11)
        for name in a.log.dtype.names:
            np.testing.assert_allclose(a.log[name], b.log[name], rtol=1e-9, atol=1e-10, err_msg=name)
        last = start.copy()
        last.positions = a.atoms.positions
        np.testing.assert_allclose(a.log["energy"][-1], model.compute(last)["energy"], rtol=1e-12)
        np.testing.assert_allclose(a.atoms.positions, c.atoms.positions, atol=1e-4)
        assert 0 < a.log["fast_error"].max() < 0.5
        assert np.ptp(a.log["conserved"]) < 1e-4
    assert model.dispersion.model == config["model"]


@pytest.mark.parametrize("config", [dict(model="d4"), dict(model="d3", atm=True)], ids=["d4", "d3-atm"])
def test_committee_evaluates_a_shared_correction_once(program, config, monkeypatch):
    """Calls, MD and relaxations of members with the same correction against members that each evaluate it."""
    from support.helpers import make_model
    from turbomace import Committee, committee
    from turbomace.dispersion import _DispersionState
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, Relaxation

    other = Dispersion(method="pbe", cutoff=dict(CUTOFFS, disp2=7.0), **config)
    config = Dispersion(method="pbe", cutoff=CUTOFFS, **config)
    programs = program, export_model(make_model(seed=1, zs=(1, 8), r_max=3.7))
    models = [load(p, dispersion=config) for p in programs]
    atoms = [_periodic_water(), _periodic_water()]
    atoms[1].info["total_charge"] = 1.0
    atoms[1].rattle(0.02, seed=3)
    calls, add = [], _DispersionState.add_host
    monkeypatch.setattr(_DispersionState, "add_host", lambda self, *args: (calls.append(self), add(self, *args)))

    each = [[m.compute(x, node_energy=True) for m in models] for x in (atoms, atoms[1])]
    del calls[:]
    for x, members in zip((atoms, atoms[1]), each):
        got = Committee(models).compute(x, node_energy=True)
        for key in ("energy", "forces", "stress", "node_energy"):
            values = np.stack([m[key] for m in members])
            np.testing.assert_allclose(got[key + "_comm"], values, rtol=0, atol=1e-12)
            np.testing.assert_allclose(got[key + "_var"], values.var(0), rtol=0, atol=1e-12)
    assert [state is models[0]._dispersion_state for state in calls] == [True, True]
    got = Committee(models).compute(atoms, forces=False, stress=False)
    assert "forces" not in got
    np.testing.assert_allclose(got["energy"], np.mean([m["energy"] for m in each[0]], 0), rtol=0, atol=1e-12)
    assert Committee(models).compute([])["energy"].shape == (0,)
    del calls[:]
    Committee([models[0], load(programs[1], dispersion=other)]).compute(atoms)
    assert len(calls) == 2  # two corrections

    runs = []
    for shared in (True, False):
        if not shared:
            monkeypatch.setattr(committee, "_same_correction", lambda models: False)
        md, stats = MD(Committee(models), ensemble=NVE(), timestep=0.5, log_interval=4).run(atoms, steps=12, return_stats=True)
        relaxed = Relaxation(Committee(models), optimizer=FIRE()).run(atoms, fmax=1e-9, steps=6)
        runs.append((md, relaxed))
    for one, two in zip(*(md for md, _ in runs)):
        np.testing.assert_allclose(one.atoms.positions, two.atoms.positions, atol=1e-11)
        for name in one.log.dtype.names:
            np.testing.assert_allclose(one.log[name], two.log[name], rtol=1e-9, atol=1e-10, err_msg=name)
    for one, two in zip(*(relaxed for _, relaxed in runs)):
        np.testing.assert_allclose(one.atoms.positions, two.atoms.positions, atol=1e-10)
        np.testing.assert_allclose(one.atoms.cell.array, two.atoms.cell.array, atol=1e-10)
    assert all(m.dispersion is config and m._dispersion_state is not None for m in models)
