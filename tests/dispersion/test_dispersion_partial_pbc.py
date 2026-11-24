"""D4 with partial periodicity (#428): slabs and wires.

The pair, three-body and coordination-number sums run only along the periodic directions; the charge model's
Ewald sum treats any periodic cell as periodic in all three (as dftd4/multicharge). dftd4 4.2.0 itself treats a
partially periodic cell as fully periodic in every sum, so its slab and wire rows are not a reference for short
vacuum. The checks instead:

* a nonpolar slab or wire (zero EEQ charges by symmetry) gives the same energy, forces and virial for any vacuum,
  and with vacuum longer than every cutoff the same as the fully periodic evaluation (and so as dftd4);
* a polar, rattled hBN slab with vacuum longer than every cutoff equals the fully periodic evaluation (the same
  EEQ, no images within reach), while at short vacuum the two differ by the images across the vacuum;
* forces are the derivative of the energy (central differences) for a rattled hBN slab and wire;
* CUDA matches the host (CUDA only).
"""

import json

import numpy as np
import pytest

from support.dispersion_helpers import FIXTURES, HARTREE, fixture_config, fixture_geometry

from turbomace import _core

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

FAR = 60.0  # A of vacuum: longer than every default cutoff (60 bohr = 31.75 A pair, ATM and CN shorter)


def _row(name, parameter_set):
    for line in (FIXTURES / "dftd4-4.2.0" / "partial_pbc.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("name") == name and row.get("parameter_set") == parameter_set:
            return row
    raise LookupError(name)


def _config(parameter_set="Q2"):  # Q2 has ATM (s9 = 1)
    row = _row("graphene_slab", parameter_set)
    return fixture_config("d4", dict(row, cutoffs_bohr={"cn": 30.0, "disp2": 60.0, "disp3": 40.0}))


def _evaluate(numbers, positions, cell, pbc, device="cpu", config=None):
    context = (config or _config()).create_context(list(numbers), device=device)
    return context.evaluate(np.ascontiguousarray(positions, dtype=np.float64), np.ascontiguousarray(cell),
                            [bool(p) for p in pbc], True, True, True)


def _with_vacuum(cell, axes, length):
    cell = np.array(cell, dtype=np.float64)
    for k in axes:
        cell[k] = cell[k] / np.linalg.norm(cell[k]) * length
    return cell


def _hbn(vacuum, reps=(3, 3), seed=4):
    from ase import Atoms

    a = 2.504
    unit = Atoms("BN", scaled_positions=[[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]],
                 cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, vacuum]], pbc=[True, True, False])
    at = unit.repeat((reps[0], reps[1], 1))
    at.rattle(0.05, seed=seed)
    return at


def _wire(vacuum, n=6, seed=5):
    from ase import Atoms

    d = 1.28
    at = Atoms("BN" * (n // 2), positions=[[0, 0, d * i] for i in range(n)],
               cell=[vacuum, vacuum, d * n], pbc=[False, False, True])
    at.positions += vacuum / 2 * np.array([1, 1, 0])
    at.rattle(0.04, seed=seed)
    return at


def _close(a, b, tol):
    for key in ("energy", "forces", "virial", "charges"):
        np.testing.assert_allclose(a[key], b[key], rtol=tol, atol=tol, err_msg=key)


@pytest.mark.parametrize("name,axes", [("graphene_slab", (2,)), ("graphene_slab_tilted_vacuum", (2,)),
                                       ("carbon_wire", (0, 1))])
def test_nonpolar_slab_and_wire_do_not_see_their_vacuum(name, axes):
    row = _row(name, "Q2")
    positions, cell, pbc = fixture_geometry(row)
    short = _evaluate(row["numbers"], positions, cell, pbc)
    long_cell = _with_vacuum(cell, axes, FAR)
    long = _evaluate(row["numbers"], positions, long_cell, pbc)
    assert np.abs(short["charges"]).max() < 1e-12  # by symmetry: the EEQ does not depend on the vacuum here
    for key in ("energy", "forces"):
        np.testing.assert_allclose(short[key], long[key], rtol=1e-12, atol=1e-12, err_msg=key)
    full = _evaluate(row["numbers"], positions, long_cell, [True, True, True])
    _close(long, full, 1e-12)  # beyond every cutoff: the fully periodic result, which dftd4 gives
    full_short = _evaluate(row["numbers"], positions, cell, [True, True, True])
    assert abs(full_short["energy"] - short["energy"]) > 1e-6  # the images across the short vacuum matter
    assert abs(full_short["energy"] - row["energy"] * HARTREE) < 2e-9  # ... and dftd4 includes them


def test_polar_slab_with_long_vacuum_is_the_periodic_result():
    at = _hbn(FAR)
    part = _evaluate(at.numbers, at.positions, at.cell.array, at.pbc)
    full = _evaluate(at.numbers, at.positions, at.cell.array, [True, True, True])
    assert np.abs(part["charges"]).max() > 1e-3  # B and N carry charge
    _close(part, full, 1e-10)
    near = _hbn(10.0)
    part, full = (_evaluate(near.numbers, near.positions, near.cell.array, p) for p in (near.pbc, [True] * 3))
    assert abs(part["energy"] - full["energy"]) > 1e-6


@pytest.mark.parametrize("make", [_hbn, _wire], ids=["slab", "wire"])
def test_forces_are_the_energy_derivative(make):
    at = make(14.0)
    res = _evaluate(at.numbers, at.positions, at.cell.array, at.pbc)
    np.testing.assert_allclose(res["node_energy"].sum(), res["energy"], rtol=0, atol=1e-10)
    h = 1e-4
    rng = np.random.default_rng(0)
    for i in rng.choice(len(at), size=4, replace=False):
        for k in range(3):
            e = []
            for sign in (1, -1):
                x = at.positions.copy()
                x[i, k] += sign * h
                e.append(_evaluate(at.numbers, x, at.cell.array, at.pbc)["energy"])
            assert abs(-(e[0] - e[1]) / (2 * h) - res["forces"][i, k]) < 2e-6, (i, k)


def test_singular_open_cell_vectors():
    """#490: D3 takes a slab or wire whose cell is zero along its open directions (ASE's ``[a, b, 0]``) and gives the
    result of any vacuum vector (its sums run along the periodic directions only). D4's charge model sums the images
    along all three cell vectors (as dftd4), so it needs a cell of non-zero volume and says so."""
    d3_row = next(json.loads(l) for l in (FIXTURES / "dftd3-1.6.0" / "partial_pbc.jsonl").read_text().splitlines()
                  if "parameters" in json.loads(l))
    d3 = fixture_config("d3", dict(d3_row, cutoffs_bohr={"cn": 30.0, "disp2": 60.0, "disp3": 40.0}))
    for make, axes in ((_hbn, (2,)), (_wire, (0, 1))):
        at = make(14.0)
        zero = at.cell.array.copy()
        zero[list(axes)] = 0.0
        a = _evaluate(at.numbers, at.positions, at.cell.array, at.pbc, config=d3)
        b = _evaluate(at.numbers, at.positions, zero, at.pbc, config=d3)
        for key in ("energy", "forces", "virial"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-12, err_msg=key)
        with pytest.raises(RuntimeError, match="needs a cell of non-zero volume"):
            _evaluate(at.numbers, at.positions, zero, at.pbc)


@pytest.mark.cuda
@pytest.mark.parametrize("make", [_hbn, _wire], ids=["slab", "wire"])
def test_cuda_matches_the_host(make):
    import torch

    if not (getattr(_core, "has_dispersion", False) and torch.cuda.is_available()):
        pytest.skip("needs native CUDA dispersion build and device")
    at = make(14.0)
    host = _evaluate(at.numbers, at.positions, at.cell.array, at.pbc)
    gpu = _evaluate(at.numbers, at.positions, at.cell.array, at.pbc, device=0)
    _close(host, gpu, 1e-9)
    np.testing.assert_allclose(host["node_energy"], gpu["node_energy"], rtol=1e-9, atol=1e-9)
