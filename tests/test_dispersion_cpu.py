"""Host (CPU, OpenMP float64) D3/D4 dispersion: pinned oracles, CUDA parity and CPU-model integration."""

import json
from pathlib import Path

import numpy as np
import pytest

from turbomace import Dispersion, _core, load

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

BOHR = 0.5291772105638411
HARTREE = 27.211386024367243
FIXTURES = Path(__file__).parent / "fixtures" / "dispersion"
CUTOFFS = {"cn": 6, "disp2": 8, "disp3": 6}


def _rows():
    rows = []
    for model, version in (("d3", "1.6.0"), ("d4", "4.2.0")):
        for path in sorted((FIXTURES / f"dft{model}-{version}").glob("*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if "name" not in row or row.get("known_issue"):
                    continue
                rows.append(pytest.param(model, row, id=f"{model}-{path.stem}-{row['name']}-{row['parameter_set']}"))
    return rows


def _config(model, row, skin=0.5):
    return Dispersion(model=model, parameters=row["parameters"],
                      cutoff={k: v * BOHR for k, v in row["cutoffs_bohr"].items()},
                      skin=skin, charge=row["charge"] if model == "d4" else None)


def _geometry(row):
    positions = np.array(row["positions_bohr"], dtype=np.float64) * BOHR
    cell = np.zeros((3, 3)) if row["cell_bohr"] is None else np.array(row["cell_bohr"]) * BOHR
    return positions, np.ascontiguousarray(cell), list(row["pbc"])


def _host_ptr(context, positions, cell, pbc, n, charges=False, initial=0.0, accumulate=False):
    out = {"energy": np.full(1, initial), "forces": np.full((n, 3), initial),
           "virial": np.full((3, 3), initial), "node_energy": np.full(n, initial)}
    if charges:
        out["charges"] = np.zeros(n)
    ptr = lambda key: out[key].ctypes.data if key in out else 0  # noqa: E731
    x = np.ascontiguousarray(positions, dtype=np.float64)
    context.compute_ptr(x.ctypes.data, cell, pbc, ptr("energy"), ptr("forces"), ptr("virial"),
                        ptr("node_energy"), ptr("charges"), 0, accumulate)
    out["energy"] = out["energy"][0]
    return out


@pytest.mark.parametrize("model,row", _rows())
def test_host_matches_pinned_dispersion_oracles(model, row):
    if model == "d4" and any(row["pbc"]) and not all(row["pbc"]):
        pytest.skip("D4 accepts only full or no periodicity")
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
    # The pointer path (gather, scatter, accumulate) agrees with evaluate.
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


@pytest.mark.parametrize("model,atm", [("d3", True), ("d4", True), ("d4", False)])
@pytest.mark.parametrize("periodic", [False, True])
def test_host_derivatives_by_finite_difference(model, atm, periodic):
    numbers, positions, cell = _crystal(5, n=10)
    config = Dispersion(model=model, method="pbe", atm=atm, cutoff=CUTOFFS, skin=0.0)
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
def test_host_skin_reuse_matches_forced_rebuild(model):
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


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_host_accumulate_and_index_scatter(model):
    numbers, positions, cell = _crystal(23, n=12)
    config = Dispersion(model=model, method="pbe", cutoff=CUTOFFS)
    order = np.random.default_rng(1).permutation(2 * len(numbers))[: len(numbers)].astype(np.int32)
    glob = np.zeros((2 * len(numbers), 3))
    glob[order] = positions
    direct = config.create_context(numbers, device="cpu").evaluate(positions, cell, [True] * 3, True, True, True)
    context = config.create_context(numbers, device="cpu", indices=order)
    n = 2 * len(numbers)
    out = _host_ptr(context, glob, cell, [True] * 3, n, initial=1.5, accumulate=True)
    np.testing.assert_allclose(out["energy"], direct["energy"] + 1.5, rtol=1e-14)
    np.testing.assert_allclose(out["forces"][order], direct["forces"] + 1.5, rtol=1e-14, atol=1e-14)
    others = np.setdiff1d(np.arange(n), order)
    assert np.all(out["forces"][others] == 1.5) and np.all(out["node_energy"][others] == 1.5)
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
    if model == "d4":
        with pytest.raises(ValueError, match="periodicity"):
            context.evaluate(positions, cell, [True, False, False], True, False, False)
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
config = Dispersion(model=sys.argv[2], method="pbe", atm=True, cutoff={"cn": 6, "disp2": 8, "disp3": 6})
out = config.create_context(data["numbers"], device="cpu").evaluate(
    data["positions"], data["cell"], [sys.argv[3] == "1"] * 3, True, True, True)
np.savez(sys.argv[4], **{k: np.asarray(out[k]) for k in ("energy", "forces", "virial", "node_energy")})
"""


@pytest.mark.parametrize("model", ["d3", "d4"])
@pytest.mark.parametrize("periodic", [False, True])
def test_host_threads_smaller_team_than_max_threads(model, periodic, tmp_path):
    """OpenMP teams smaller than omp_get_max_threads() (OMP_THREAD_LIMIT, OMP_DYNAMIC, nested
    regions) leave per-thread scatter buffers unused; the reductions must skip them."""
    import os
    import subprocess
    import sys
    numbers, positions, cell = _crystal(17, n=27, box=8.0)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    results = {}
    for name, env in (("serial", {"OMP_NUM_THREADS": "1"}),
                      ("limited", {"OMP_NUM_THREADS": "8", "OMP_THREAD_LIMIT": "2"})):
        out = tmp_path / f"{name}.npz"
        proc = subprocess.run([sys.executable, "-c", _TEAM_SCRIPT, str(geometry), model, str(int(periodic)), str(out)],
                              env={**os.environ, **env}, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, f"{name}: exit {proc.returncode}\n{proc.stderr[-2000:]}"
        results[name] = np.load(out)
    for key in ("energy", "forces", "virial", "node_energy"):
        np.testing.assert_allclose(results["limited"][key], results["serial"][key], rtol=1e-12, atol=1e-12,
                                   err_msg=key)


def test_host_d4_dense_eeq_limit_is_actionable(monkeypatch):
    numbers, positions, cell = _crystal(19, n=10)
    config = Dispersion(model="d4", method="pbe", cutoff=CUTOFFS)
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
@pytest.mark.parametrize("model,atm", [("d3", False), ("d3", True), ("d4", True)])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ewald", ["upstream", "converged"])
def test_host_matches_cuda_dispersion(model, atm, periodic, ewald):
    torch = pytest.importorskip("torch")
    if not (getattr(_core, "has_dispersion", False) and torch.cuda.is_available()):
        pytest.skip("needs the CUDA dispersion build and a device")
    if model == "d3" and ewald != "upstream":
        pytest.skip("ewald is a D4 option")
    numbers, positions, cell = _crystal(41, n=27, box=8.0)
    config = Dispersion(model=model, method="pbe", atm=atm, ewald=ewald,
                        cutoff={"cn": 9, "disp2": 14, "disp3": 9})
    pbc = [periodic] * 3
    host = config.create_context(numbers, device="cpu").evaluate(positions, cell, pbc, True, True, True)
    cuda = config.create_context(numbers, 0).evaluate(positions, cell, pbc, True, True, True)
    for key in ("energy", "forces", "virial", "node_energy") + (("charges",) if model == "d4" else ()):
        np.testing.assert_allclose(host[key], cuda[key], rtol=1e-10, atol=1e-11, err_msg=key)


# --------------------------------------------------------------------------- CPU models

def _periodic_water():
    from ase import Atoms
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=[12, 12, 12], pbc=True)


@pytest.fixture(scope="module")
def program():
    from helpers import make_model
    from turbomace.export.mace_export import export_model
    return export_model(make_model(hidden="4x0e+4x1o", max_ell=1, correlation=2))


def _independent(base, config, atoms):
    result = base.compute(atoms, node_energy=True)
    charge = None if config.model == "d3" else config.charges_from_atoms([atoms])[0]
    correction = config.create_context(atoms.numbers, device="cpu", charge=charge).evaluate(
        atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    vol = atoms.get_volume() if atoms.pbc.all() else None
    return {"energy": result["energy"] + correction["energy"],
            "forces": result["forces"] + correction["forces"],
            "stress": result["stress"] + (correction["virial"] / vol if vol else 0),
            "node_energy": result["node_energy"] + correction["node_energy"]}


def test_cpu_model_accepts_dispersion_and_metal_rejects_it(program, monkeypatch):
    from turbomace.model import TurboMACE
    config = Dispersion(method="pbe", cutoff=CUTOFFS)
    assert load(program, dispersion=config).dispersion is config
    with pytest.raises(ValueError, match="Metal backend"):
        TurboMACE(program, device="metal", precision="fp32", dispersion=config)
    monkeypatch.setattr(_core, "has_host_dispersion", False)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        TurboMACE(program, dispersion=config)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        config.create_context([1, 8], device="cpu")
    with pytest.raises(ValueError, match="device must be"):
        config.create_context([1, 8], device="gpu")


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_combined_outputs_equal_independent_correction(program, kind, precision):
    from turbomace.neighbors import build_graph
    from helpers import sample_structures

    atoms = sample_structures()[0].copy()
    atoms.pbc = False
    config = Dispersion(model=kind, method="pbe", cutoff=CUTOFFS)
    base = load(program, precision=precision)
    combined = load(program, precision=precision, dispersion=config)
    graph, cells, pbcs = build_graph([atoms], base.r_max, base.species_of)
    reference = base.compute_graph(graph, node_energy=True)
    correction = config.create_context(atoms.numbers, device="cpu").evaluate(
        atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    actual = combined.compute_graph(graph, node_energy=True, cells=cells, pbc=pbcs)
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


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_cpu_interleaved_batch_and_ase(program, kind):
    from turbomace import Graph, next_graph_version
    from turbomace.ase import TurboMACECalculator
    from turbomace.neighbors import build_graph

    config = Dispersion(model=kind, method="pbe", cutoff=CUTOFFS)
    combined = load(program, dispersion=config)
    reference_model = load(program, dispersion=config)
    base = load(program)
    first = _periodic_water()
    second = first.copy()
    second.positions[1, 0] += 0.05
    if kind == "d4":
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
    charges = None if kind == "d3" else [-1.0, 1.0]
    actual = combined.compute_graph(interleaved, node_energy=True, cells=cells, pbc=pbcs, total_charges=charges)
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
            if kind == "d4":
                atoms.info["total_charge"] = 1.0
            else:
                atoms.positions[1, 0] += 0.01
        expected = _independent(base, config, atoms)
        np.testing.assert_allclose(atoms.get_potential_energy(), expected["energy"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_forces(), expected["forces"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_stress(voigt=False), expected["stress"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_potential_energies(), expected["node_energy"], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_cpu_torchsim_includes_dispersion(program, kind):
    ts = pytest.importorskip("torch_sim")
    import torch
    from turbomace.torchsim import TorchSimModel

    config = Dispersion(model=kind, method="pbe", cutoff=CUTOFFS)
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


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_cpu_relax_and_md_run_with_dispersion(program, kind):
    from turbomace.md import NVE, md
    from turbomace.relax import relax

    config = Dispersion(model=kind, method="pbe", cutoff=CUTOFFS)
    model = load(program, dispersion=config)
    atoms = _periodic_water()
    relaxed = relax([atoms], model, steps=5)
    assert len(relaxed) == 1
    trajectory = md([atoms], model, ensemble=NVE(), steps=3, timestep=0.5)
    assert trajectory is not None
