"""DFT-D2 and the D3 zero damping on the host (#550).

No reference implementation was installed, so the checks are the papers' formulas written out in NumPy (D2), the zero
damping factors recovered from undamped runs of the same code (D3: the C6 of a geometry does not depend on the damping,
so two undamped runs give C6 and C6 * kappa and the damped energy follows from the formula), finite differences of the
energies for the forces and the strain derivative, and the unchanged D3(BJ) bits."""

import json
import itertools
import platform
from pathlib import Path

import numpy as np
import pytest

from support.dispersion_helpers import FIXTURES

from turbomace import Dispersion, _core

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

# DFT-D2 (Grimme 2006, Table 1): C6 (J nm^6 / mol) and R0 (Angstrom), the elements the tests use
D2_TABLE = {1: (0.14, 1.001), 6: (1.75, 1.452), 7: (1.23, 1.397), 8: (0.70, 1.342), 17: (5.07, 1.639)}
JMOL_PER_EV = 96485.33289


def _cell():
    return np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.4, 0.5, 7.2]])


def _atoms():
    numbers = [8, 1, 1, 6, 7, 17]
    positions = np.array([[0.2, 0.1, 0.0], [1.1, 0.3, 0.2], [-0.5, 0.9, 0.3], [3.0, 3.2, 3.1], [4.2, 3.0, 3.5],
                          [2.1, 5.1, 0.9]])
    return numbers, positions


def _evaluate(config, numbers, positions, cell, pbc=(True, True, True)):
    ctx = config.create_context(numbers, device="cpu")
    return ctx.evaluate(np.ascontiguousarray(positions), np.ascontiguousarray(cell), list(pbc), True, True, True)


def _images(cell, radius, pbc=(True, True, True)):
    lengths = np.linalg.norm(np.linalg.inv(cell).T, axis=1)  # reciprocal vector lengths (1 / plane spacing)
    n = np.where(np.array(pbc), np.ceil(radius * lengths).astype(int) + 1, 0)
    return np.array(list(itertools.product(*[range(-k, k + 1) for k in n])), dtype=float) @ cell


def _d2_reference(numbers, positions, cell, s6, radius, d=20.0, pbc=(True, True, True)):
    """Grimme 2006: E = -s6 sum_{i<j} C6_ij f(r) / r^6 over the pairs of the periodic system within ``radius``."""
    shifts = _images(cell, radius, pbc)
    energy = 0.0
    per_atom = np.zeros(len(numbers))
    forces = np.zeros_like(positions)
    for i, zi in enumerate(numbers):
        for j, zj in enumerate(numbers):
            c6 = np.sqrt(D2_TABLE[zi][0] * D2_TABLE[zj][0]) * 1e6 / JMOL_PER_EV  # eV Angstrom^6
            r0 = D2_TABLE[zi][1] + D2_TABLE[zj][1]
            vec = positions[j] + shifts - positions[i]
            r = np.linalg.norm(vec, axis=1)
            keep = (r > 1e-8) & (r <= radius)
            r, vec = r[keep], vec[keep]
            f = 1.0 / (1.0 + np.exp(-d * (r / r0 - 1.0)))
            term = -s6 * c6 * f / r ** 6
            energy += 0.5 * term.sum()
            per_atom[i] += 0.5 * term.sum()
            dterm = -s6 * c6 * (f * (1 - f) * d / r0 / r ** 6 - 6 * f / r ** 7)  # d(term)/dr
            forces[i] += (dterm[:, None] * vec / r[:, None]).sum(0)  # -dE/dx_i, both orderings counted once each
    return energy, per_atom, forces


def _strain_derivative(config, numbers, positions, cell, h=1e-5):
    out = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            e = []
            for sign in (1.0, -1.0):
                eps = np.zeros((3, 3))
                eps[a, b] = sign * h
                m = np.eye(3) + eps
                e.append(_evaluate(config, numbers, positions @ m, cell @ m)["energy"])
            out[a, b] = (e[0] - e[1]) / (2 * h)
    return out


def _force_fd(config, numbers, positions, cell, h=1e-5):
    out = np.zeros_like(positions)
    for i in range(len(numbers)):
        for k in range(3):
            e = []
            for sign in (1.0, -1.0):
                moved = positions.copy()
                moved[i, k] += sign * h
                e.append(_evaluate(config, numbers, moved, cell)["energy"])
            out[i, k] = -(e[0] - e[1]) / (2 * h)
    return out


CUT = {"cn": 8.0, "disp2": 12.0, "disp3": 8.0}


def test_d2_matches_the_paper_formula_in_a_periodic_cell():
    numbers, positions = _atoms()
    cell = _cell()
    config = Dispersion(model="d2", method="pbe", cutoff=CUT)
    assert config.damping == "d2" and config.resolved_parameters["s6"] == 0.75
    result = _evaluate(config, numbers, positions, cell)
    energy, per_atom, forces = _d2_reference(numbers, positions, cell, 0.75, CUT["disp2"])
    assert result["energy"] == pytest.approx(energy, rel=1e-9)
    np.testing.assert_allclose(result["node_energy"], per_atom, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(result["forces"], forces, rtol=1e-8, atol=1e-12)
    assert result["node_energy"].sum() == pytest.approx(result["energy"], rel=1e-12)


def test_d2_slab_matches_the_paper_formula():
    """A slab (periodic in x and y only): energy, per-atom energies and forces against the NumPy sum."""
    numbers, positions = _atoms()
    positions = positions.copy()
    positions[:, 2] = positions[:, 2] * 0.6 + 4.0
    cell = np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.0, 0.0, 30.0]])
    pbc = (True, True, False)
    config = Dispersion(model="d2", method="b3lyp", cutoff=CUT)
    result = _evaluate(config, numbers, positions, cell, pbc=pbc)
    energy, per_atom, forces = _d2_reference(numbers, positions, cell, 1.05, CUT["disp2"], pbc=pbc)
    assert result["energy"] == pytest.approx(energy, rel=1e-9)
    np.testing.assert_allclose(result["node_energy"], per_atom, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(result["forces"], forces, rtol=1e-8, atol=1e-12)


def test_d2_molecule_and_two_body_energy_by_hand():
    """Two atoms in vacuum: E = -s6 C6 f(r) / r^6 with the paper's C6 (J nm^6/mol, converted to eV Angstrom^6)."""
    r = 3.1
    config = Dispersion(model="d2", parameters={"s6": 1.05, "d": 20.0})
    result = _evaluate(config, [6, 8], np.array([[0, 0, 0], [r, 0, 0]], dtype=float), np.zeros((3, 3)),
                       pbc=(False, False, False))
    c6 = np.sqrt(1.75 * 0.70) * 1e6 / JMOL_PER_EV
    r0 = 1.452 + 1.342
    expected = -1.05 * c6 / (1 + np.exp(-20 * (r / r0 - 1))) / r ** 6
    assert result["energy"] == pytest.approx(expected, rel=1e-9)
    np.testing.assert_allclose(result["forces"][0], -result["forces"][1], atol=1e-14)
    assert result["forces"][0, 0] > 0  # attraction pulls the first atom towards +x


def test_d2_forces_and_strain_derivative_by_finite_differences():
    numbers, positions = _atoms()
    cell = _cell()
    config = Dispersion(model="d2", method="blyp", cutoff=CUT)
    result = _evaluate(config, numbers, positions, cell)
    np.testing.assert_allclose(result["forces"], _force_fd(config, numbers, positions, cell), atol=1e-8, rtol=1e-6)
    fd = _strain_derivative(config, numbers, positions, cell)
    bj = Dispersion(model="d3", method="pbe", cutoff=CUT)
    sign = np.sign(np.sum(_evaluate(bj, numbers, positions, cell)["virial"]
                          * _strain_derivative(bj, numbers, positions, cell)))
    np.testing.assert_allclose(sign * result["virial"], fd, atol=1e-7, rtol=1e-5)


def test_d2_has_no_coordination_number_dependence_and_rejects_heavy_elements():
    numbers, positions = _atoms()
    cell = _cell()
    config = Dispersion(model="d2", method="b3lyp", cutoff=CUT)
    pair = _evaluate(config, numbers[:2], positions[:2], np.zeros((3, 3)), pbc=(False,) * 3)
    far = _evaluate(config, numbers[:2] + [6], np.vstack([positions[:2], [[30.0, 0, 0]]]), np.zeros((3, 3)),
                    pbc=(False,) * 3)
    assert far["energy"] == pytest.approx(pair["energy"], rel=1e-6)  # a distant atom does not change the C6
    with pytest.raises(Exception, match="DFT-D2 supports the elements H to Xe"):
        Dispersion(model="d2", method="pbe").create_context([8, 55], device="cpu")


# ---------------------------------------------------------------------------------------------------------------
# D3 zero damping


def _undamped(numbers, positions, cell, pbc, s6, s8):
    """BJ with a1 = a2 = 0 is the undamped 1 / r^6 and 1 / r^8 sum, with the same C6 (and kappa) as any damping."""
    config = Dispersion(model="d3", parameters={"s6": s6, "s8": s8, "a1": 0.0, "a2": 0.0, "s9": 0.0, "alp": 14.0},
                        cutoff=CUT)
    return _evaluate(config, numbers, positions, cell, pbc)["energy"]


def _damping_factor(config, numbers, r, s6, s8):
    """The damped / undamped energy ratio of a dimer at distance r (Angstrom): the zero-damping factor f(r), since
    the damped and the undamped runs share the geometry and so the C6 (and kappa)."""
    pbc = (False, False, False)
    positions = np.array([[0, 0, 0], [r, 0, 0]], dtype=float)
    damped = _evaluate(config, numbers, positions, np.zeros((3, 3)), pbc)["energy"]
    return damped / _undamped(numbers, positions, np.zeros((3, 3)), pbc, s6, s8)


@pytest.mark.parametrize("term", ["s6", "s8"])
def test_zero_damping_factor_has_the_paper_form(term):
    """f = 1 / (1 + 6 (r / (s_r,n R0))^-alpha_n) with alpha_6 = alp = 14 and alpha_8 = alp + 2 = 16: the exponent
    of y^alpha = 6 / (1 / f - 1) in r, and the dependence on r and s_r,n through r / s_r,n only."""
    numbers = [1, 1]
    alp = 14.0
    s6, s8 = (1.0, 0.0) if term == "s6" else (0.0, 1.0)
    expected = alp if term == "s6" else alp + 2.0

    def config(rs):
        return Dispersion(model="d3", damping="zero", cutoff=CUT, parameters={
            "s6": s6, "s8": s8, "rs6": rs if term == "s6" else 1.0, "rs8": rs if term == "s8" else 1.0,
            "s9": 0.0, "alp": alp})

    f = {r: _damping_factor(config(1.2), numbers, r, s6, s8) for r in (1.2, 1.6, 2.0, 2.5)}
    assert all(0.0 < v < 1.0 for v in f.values())
    y_alpha = {r: 6.0 / (1.0 / v - 1.0) for r, v in f.items()}
    rs = sorted(y_alpha)
    slopes = [np.log(y_alpha[b] / y_alpha[a]) / np.log(b / a) for a, b in zip(rs[:-1], rs[1:])]
    np.testing.assert_allclose(slopes, expected, rtol=1e-8)
    # y depends on r / s_r,n: (r, s_r) and (1.5 r, 1.5 s_r) give the same factor
    assert _damping_factor(config(1.8), numbers, 2.4, s6, s8) == pytest.approx(
        _damping_factor(config(1.2), numbers, 1.6, s6, s8), rel=1e-9)

@pytest.mark.parametrize("atm", [False, True])
def test_zero_damping_forces_and_strain_derivative_by_finite_differences(atm):
    numbers, positions = _atoms()
    cell = _cell()
    config = Dispersion(model="d3", method="pbe", damping="zero", atm=atm, cutoff=CUT)
    assert config.damping == "zero" and config.resolved_parameters["rs6"] == 1.217
    assert config.resolved_parameters["s9"] == (1.0 if atm else 0.0)
    result = _evaluate(config, numbers, positions, cell)
    np.testing.assert_allclose(result["forces"], _force_fd(config, numbers, positions, cell), atol=1e-8, rtol=1e-6)
    bj = Dispersion(model="d3", method="pbe", cutoff=CUT)
    sign = np.sign(np.sum(_evaluate(bj, numbers, positions, cell)["virial"]
                          * _strain_derivative(bj, numbers, positions, cell)))
    np.testing.assert_allclose(sign * result["virial"], _strain_derivative(config, numbers, positions, cell),
                               atol=1e-7, rtol=1e-5)
    assert result["node_energy"].sum() == pytest.approx(result["energy"], rel=1e-10)


def test_zero_damping_limits_to_the_undamped_sum_and_differs_from_bj():
    numbers, positions = _atoms()
    cell = _cell()
    zero = Dispersion(model="d3", damping="zero", parameters={"s6": 1.0, "s8": 0.7, "rs6": 1e-6, "rs8": 1e-6,
                                                              "s9": 0.0, "alp": 14.0}, cutoff=CUT)
    undamped = _undamped(numbers, positions, cell, (True, True, True), 1.0, 0.7)
    assert _evaluate(zero, numbers, positions, cell)["energy"] == pytest.approx(undamped, rel=1e-9)
    bj = Dispersion(model="d3", method="pbe", cutoff=CUT)
    pbe = Dispersion(model="d3", method="pbe", damping="zero", cutoff=CUT)
    assert abs(_evaluate(bj, numbers, positions, cell)["energy"]
               - _evaluate(pbe, numbers, positions, cell)["energy"]) > 1e-4


# ---------------------------------------------------------------------------------------------------------------
# configuration and the unchanged D3(BJ)


def test_configuration_rules_and_tables():
    from turbomace import _dispersion_tables as tables

    assert tables.D3_ZERO["pbe"] == (1.217, 0.722) and tables.D2_S6["pbe"] == 0.75
    assert Dispersion(model="d3", method="B97-D", damping="zero").resolved_parameters["rs6"] == 0.892
    assert Dispersion(model="d2", method="B-P86").resolved_parameters["s6"] == 1.05
    assert Dispersion(model="d3", method="pbe").damping == "bj"
    assert "damping" not in Dispersion(model="d3", method="pbe").resolved_parameters  # BJ: native input unchanged
    assert Dispersion(model="d4", method="pbe").damping == "bj"
    for bad in (dict(model="d3", method="pbe", damping="nope"), dict(model="d4", method="pbe", damping="zerom"),
                dict(model="d3", method="tpss", damping="zerom"), dict(model="d3", method="tpss", damping="bjm"), dict(model="d4", method="pbe", damping="zero"),
                dict(model="d2", method="pbe", damping="zero"), dict(model="d2", method="pbe", atm=True),
                dict(model="d2", method="nope"), dict(model="d3", method="nope", damping="zero"),
                dict(model="d3", damping="zero", parameters={"s6": 1, "s8": 0, "a1": 0, "a2": 0, "s9": 0, "alp": 14}),
                dict(model="d2", parameters={"s6": 1.0}), dict(model="d2", parameters={"s6": 1.0, "d": -1.0}),
                dict(model="d3", damping="zero", parameters={"s6": 1, "s8": 0, "rs6": 0, "rs8": 1, "s9": 0,
                                                              "alp": 14}),
                dict(model="d2", method="pbe", charge=0.0)):
        with pytest.raises(ValueError):
            Dispersion(**bad)


def test_d3_bj_results_are_bit_identical_to_before_the_damping_options():
    """The BJ branch is the code of before #550: the stored results (hex floats of the pre-change build) are
    reproduced exactly on x86-64, where they were stored; elsewhere to 1e-14 (arm64 builds contract to FMA: 1 ulp on an
    M1 Max, #480). Rows with the three-body term are compared to 1e-12 only: its sum reduces per thread, so its bits
    depend on the thread count of the machine. Values that cancel to zero by symmetry are rounding noise, so 1e-15
    absolute is allowed too (the forces of the graphene slab, 1e-17 eV/A, differ by 6e-18 on an M1 Max)."""
    from support.dispersion_helpers import fixture_config, fixture_geometry

    stored = json.loads((FIXTURES / "bj_bits_cpu.json").read_text())
    rows = {}
    for stem in {key.split("/")[0] for key in stored}:
        for line in (FIXTURES / "dftd3-1.6.0" / f"{stem}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if "name" in row:
                rows[stem, row["name"], row["parameter_set"]] = row
    bits = platform.machine().lower() in ("x86_64", "amd64")
    exact = 0
    for key, expected in stored.items():
        row = rows[tuple(key.split("/"))]
        positions, cell, pbc = fixture_geometry(row)
        result = fixture_config("d3", row).create_context(row["numbers"], device="cpu").evaluate(
            positions, cell, pbc, True, True, True)
        for name in ("energy", "forces", "virial", "node_energy"):
            got = np.asarray(result[name], dtype=np.float64).ravel()
            want = np.array([float.fromhex(v) for v in expected[name]])
            if row["parameters"]["s9"] == 0 and bits:
                assert [float(v).hex() for v in got] == expected[name], (key, name)
            else:
                rtol = 1e-14 if row["parameters"]["s9"] == 0 else 1e-12
                np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-15, err_msg=f"{key} {name}")
        exact += row["parameters"]["s9"] == 0
    assert exact >= 2
