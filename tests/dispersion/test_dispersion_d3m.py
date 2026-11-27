"""D3 zero damping, D3M(0) and D3M(BJ) against pinned simple-dftd3 1.7.0 results (#550).

simple-dftd3 was used as a black-box oracle (its public interface only): ``tests/fixtures/dispersion/
simple-dftd3-1.7.0/damping.jsonl`` holds its energies, gradients, virials and per-atom energies (row sums of its
pairwise energies) of four geometries (an isolated molecule, the same compressed to 0.7 of its size, a triclinic
periodic cell with heavy and light elements, and a slab: periodic in two directions) for
every parameter set of the three dampings, with and without the three-body term; ``parameters.json`` the parameter
tables it returned. The D3M(0) convention (the damping argument ``r / (s_r,n R0) + beta R0``, beta dimensionless,
exponents ``alp`` and ``alp + 2``) was recovered from its dimer energies and is pinned by these rows.
"""

import json

import numpy as np
import pytest

from support.dispersion_helpers import BOHR, FIXTURES, HARTREE

from turbomace import Dispersion, _core
from turbomace import _dispersion_tables as tables

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

DIR = FIXTURES / "simple-dftd3-1.7.0"
ROWS = [json.loads(line) for line in (DIR / "damping.jsonl").read_text().splitlines()][1:]
FIELDS = {"zero": ("s6", "s8", "rs6", "rs8", "s9", "alp"), "zerom": ("s6", "s8", "rs6", "rs8", "s9", "alp", "bet"),
          "bjm": ("s6", "s8", "a1", "a2", "s9", "alp")}
NAME = {"bp": "bp86"}  # the oracle's name of the B-P86 parameters


def _run(config, row):
    positions = np.array(row["positions_bohr"]) * BOHR
    cell = np.zeros((3, 3)) if row["cell_bohr"] is None else np.array(row["cell_bohr"]) * BOHR
    ctx = config.create_context(row["numbers"], device="cpu")
    return ctx.evaluate(np.ascontiguousarray(positions), np.ascontiguousarray(cell), row["pbc"], True, True, True)


def _check(out, row):
    np.testing.assert_allclose(out["energy"], row["energy"] * HARTREE, rtol=2e-10, atol=2e-9)
    np.testing.assert_allclose(out["forces"], -np.array(row["gradient"]) * HARTREE / BOHR, rtol=2e-10, atol=2e-9)
    if row["virial"] is not None:
        np.testing.assert_allclose(out["virial"], np.array(row["virial"]) * HARTREE, rtol=2e-10, atol=2e-9)
    np.testing.assert_allclose(out["node_energy"], np.array(row["node_energy"]) * HARTREE, rtol=2e-10, atol=2e-9)


def _id(row):
    return f"{row['damping']}-{row['method']}-{row['geometry']}-s9={row['parameters']['s9']:g}"


@pytest.mark.parametrize("row", ROWS, ids=[_id(r) for r in ROWS])
def test_explicit_parameters_match_simple_dftd3(row):
    """The kernels: the oracle's own parameter values, entered explicitly."""
    params = {k: row["parameters"][k] for k in FIELDS[row["damping"]]}
    _check(_run(Dispersion(model="d3", damping=row["damping"], parameters=params), row), row)


@pytest.mark.parametrize("row", [r for r in ROWS if r["geometry"] == "molecule"],
                         ids=[_id(r) for r in ROWS if r["geometry"] == "molecule"])
def test_bundled_tables_match_simple_dftd3(row):
    """The tables: functional name and ``atm`` in place of the parameters."""
    config = Dispersion(model="d3", method=NAME.get(row["method"], row["method"]), damping=row["damping"],
                        atm=row["parameters"]["s9"] == 1.0)
    for key, value in row["parameters"].items():
        assert config.resolved_parameters[key] == pytest.approx(value, abs=0, rel=0), key
    _check(_run(config, row), row)


def test_bjm_is_the_bj_kernel_with_its_parameters():
    """A ``bjm`` run with the table is bitwise a ``bj`` run given the same parameters explicitly."""
    row = next(r for r in ROWS if r["damping"] == "bjm" and r["method"] == "b3lyp" and r["geometry"] == "crystal"
               and r["parameters"]["s9"] == 0.0)  # without ATM, whose sum reduces per thread (bits vary)
    fields = {k: row["parameters"][k] for k in FIELDS["bjm"]}
    table = _run(Dispersion(model="d3", method="b3lyp", damping="bjm", atm=False), row)
    plain = _run(Dispersion(model="d3", parameters=fields), row)
    for key in ("energy", "forces", "virial", "node_energy"):
        np.testing.assert_array_equal(table[key], plain[key])


def test_the_tables_are_those_of_the_oracle():
    oracle = json.loads((DIR / "parameters.json").read_text())
    for name, (s6, rs6, s8, bet) in tables.D3M_ZERO.items():
        p = oracle["zerom"][{"bp86": "bp"}.get(name, name)]
        assert (p["s6"], p["rs6"], p["s8"], p["bet"], p["rs8"], p["alp"]) == (s6, rs6, s8, bet, 1.0, 14.0)
    for name, (s6, s8, a1, a2) in tables.D3M_BJ.items():
        p = oracle["bjm"][{"bp86": "bp"}.get(name, name)]
        assert (p["s6"], p["s8"], p["a1"], p["a2"], p["alp"]) == (s6, s8, a1, a2, 14.0)
    for name, (rs6, s8) in tables.D3_ZERO.items():
        p = oracle["zero"][{"bp86": "bp"}.get(name, name)]
        assert (p["s6"], p["rs6"], p["s8"], p["rs8"], p["alp"]) == (1.0, rs6, s8, 1.0, 14.0)
    assert set(tables.D3M_ZERO) == set(tables.D3M_BJ) == {"b2plyp", "b3lyp", "b97d", "blyp", "bp86", "lcwpbe", "pbe",
                                                         "pbe0"}


def test_d3m_zero_with_vanishing_beta_is_the_zero_damping_and_rules():
    row = next(r for r in ROWS if r["damping"] == "zero" and r["method"] == "pbe" and r["geometry"] == "crystal"
               and r["parameters"]["s9"] == 0.0)
    params = {k: row["parameters"][k] for k in FIELDS["zero"]}
    modified = Dispersion(model="d3", damping="zerom", parameters=dict(params, bet=0.0))
    _check(_run(modified, row), row)
    assert modified.resolved_parameters["damping"] == 3.0 and modified.resolved_parameters["bet"] == 0.0
    assert Dispersion(model="d3", method="b97-d", damping="bjm").damping == "bjm"
    for bad in (dict(model="d3", method="tpss", damping="zerom"), dict(model="d3", method="pbe", damping="zerom",
                                                                      parameters=params),
                dict(model="d3", damping="zerom", parameters=params),
                dict(model="d3", damping="zerom", parameters=dict(params, bet=float("nan"))),
                dict(model="d4", method="pbe", damping="bjm")):
        with pytest.raises(ValueError):
            Dispersion(**bad)


def test_d3m_derivatives_by_finite_difference():
    """Forces and the strain derivative of D3M(0) are the derivatives of its energy."""
    row = next(r for r in ROWS if r["damping"] == "zerom" and r["method"] == "b3lyp" and r["geometry"] == "crystal"
               and r["parameters"]["s9"] == 1.0)
    config = Dispersion(model="d3", method="b3lyp", damping="zerom", atm=True)
    positions = np.array(row["positions_bohr"]) * BOHR
    cell = np.array(row["cell_bohr"]) * BOHR
    numbers = row["numbers"]
    ctx = config.create_context(numbers, device="cpu")

    def energy(x, c):
        return ctx.evaluate(np.ascontiguousarray(x), np.ascontiguousarray(c), [True] * 3, False, False, False)["energy"]

    base = ctx.evaluate(np.ascontiguousarray(positions), np.ascontiguousarray(cell), [True] * 3, True, True, False)
    h = 1e-5
    for atom, axis in ((0, 0), (4, 2), (7, 1)):
        plus, minus = positions.copy(), positions.copy()
        plus[atom, axis] += h
        minus[atom, axis] -= h
        assert -(energy(plus, cell) - energy(minus, cell)) / (2 * h) == pytest.approx(base["forces"][atom, axis],
                                                                                    rel=1e-6, abs=1e-8)
    strain = np.array([[0.3, 0.1, 0.0], [0.1, -0.2, 0.2], [0.0, 0.2, 0.5]])
    e = [energy(positions @ (np.eye(3) + s * strain).T, cell @ (np.eye(3) + s * strain).T) for s in (h, -h)]
    assert (e[0] - e[1]) / (2 * h) == pytest.approx(np.sum(base["virial"] * strain), rel=1e-6, abs=1e-8)
