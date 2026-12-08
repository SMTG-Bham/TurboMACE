"""Alchemical mixing on the native CPU engine (#546) against the CPU reference (turbomace.reference.alchemical)."""

import os

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace import TurboMACE
from turbomace._testing import make_model
from turbomace.alchemical import Alchemical
from turbomace.export.mace_export import export_model
from turbomace.program import Program
from turbomace.reference import AlchemicalReference

# Native and reference agree to rounding (fp64, exact radial MLP): CONTRIBUTING section 3 asks for 1e-10 eV/atom,
# 1e-9 eV/A and 1e-10 eV/A^3; these bounds are tighter.
ATOL = {"energy": 1e-10, "forces": 1e-10, "stress": 1e-10, "dE_dlambda": 1e-10}


def _model(**options):
    return make_model(hidden="3x0e+3x1o", max_ell=1, correlation=2, r_max=3.1, radial_MLP=(4,),
                      mlp="3x0e", seed=21, **options)


@pytest.fixture(scope="module", autouse=True)
def fp64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


ATOMS = Atoms("HOHO", positions=[[0, 0, 0], [1.1, 0.1, 0], [2, 1, 0.2], [0.2, 1.7, 0.5]],
              cell=[[3.7, 0, 0], [0.3, 4.1, 0], [0.4, 0.1, 4.3]], pbc=True)


def _pair(program, atoms, **kwargs):
    kwargs = dict(reference_element="H", candidates=["H", "C"]) | kwargs
    native = Alchemical(TurboMACE(program, radial="exact"), atoms, **kwargs)
    return native, AlchemicalReference(program, atoms, **kwargs)


def _assert_match(native, reference, fractions):
    got, want = native.compute(fractions), reference.compute(fractions)
    for key, atol in ATOL.items():
        np.testing.assert_allclose(got[key], want[key], rtol=0, atol=atol, err_msg=key)
    return got


@pytest.fixture(scope="module")
def plain():
    return export_model(_model())


@pytest.mark.parametrize("fractions", [[1.0, 0.0], [0.0, 1.0], [0.35, 0.65],
                                       [[0.35, 0.65], [0.8, 0.2]], [[1, 0], [0, 1]], [[0.0, 1.0], [0.5, 0.5]]])
def test_native_matches_reference(plain, fractions):
    _assert_match(*_pair(plain, ATOMS), fractions)


@pytest.mark.parametrize("options", [
    dict(distance_transform="Agnesi"),
    dict(block="RealAgnosticDensityResidualInteractionBlock", first_block="RealAgnosticDensityInteractionBlock"),
    dict(block="RealAgnosticDensityResidualInteractionBlock", first_block="RealAgnosticResidualInteractionBlock",
         apply_cutoff=False),
    dict(block="RealAgnosticResidualNonLinearInteractionBlock", first_block="RealAgnosticDensityInteractionBlock",
         apply_cutoff=False),
    dict(block="RealAgnosticResidualNonLinearInteractionBlock",
         first_block="RealAgnosticResidualNonLinearInteractionBlock"),
], ids=["agnesi", "density", "density-nocut", "nonlinear-density", "nonlinear"])
def test_model_features_match_reference(options):
    model = _model(**options)
    with torch.no_grad():
        for interaction in model.interactions:
            if hasattr(interaction, "beta"):
                interaction.alpha.fill_(1.7)
                interaction.beta.fill_(0.45)
    native, reference = _pair(export_model(model), ATOMS)
    for fractions in ([0.2, 0.8], [[0.23, 0.77], [0.65, 0.35]]):
        _assert_match(native, reference, fractions)


ATTENTION = "RealAgnosticAttResidualInteractionBlock"


@pytest.mark.parametrize(("options", "fold"), [
    (dict(first_block=ATTENTION, block=ATTENTION), "1"),
    (dict(first_block=ATTENTION, block=ATTENTION), "0"),
    (dict(first_block=ATTENTION), "1"),
    (dict(block=ATTENTION, apply_cutoff=False), "1"),
    (dict(first_block=ATTENTION, block=ATTENTION, pair_repulsion=True), "1"),
], ids=["both", "both-unfolded", "first", "second-nocut", "both-zbl"])
def test_attention_matches_reference(monkeypatch, options, fold):
    # Attention message weights come from an edge network (edge_mlp, or the first layer folded into the radial op);
    # the engine weights the edge through its harmonics, the reference after the network: the same product.
    monkeypatch.setenv("TM_ATT_PAIR", fold)
    program = export_model(_model(**options))
    native, reference = _pair(program, ATOMS)
    for fractions in ([1.0, 0.0], [0.0, 1.0], [0.2, 0.8], [[1, 0], [0, 1]]):
        _assert_match(native, reference, fractions)
    h = 1e-5
    fractions = np.array([[0.23, 0.77], [0.65, 0.35]])
    got = _assert_match(native, reference, fractions)
    for site in range(2):
        delta = np.zeros_like(fractions)
        delta[site] = [-h, h]
        fd = (native.compute(fractions + delta)["energy"] - native.compute(fractions - delta)["energy"]) / (2 * h)
        np.testing.assert_allclose(fd, np.diff(got["dE_dlambda"][site])[0], rtol=1e-7, atol=1e-9)
    energies = []
    for sign in (1, -1):  # a force on the ordinary atom between two mixed sites
        moved = ATOMS.copy()
        moved.positions[1, 2] += sign * h
        energies.append(Alchemical(native.model, moved, reference_element="H", candidates=["H", "C"])
                        .compute(fractions)["energy"])
    np.testing.assert_allclose((energies[0] - energies[1]) / (2 * h), -got["forces"][1, 2], rtol=1e-7, atol=1e-9)
    # the default (spline) radial functions: the reference to spline accuracy
    spline = Alchemical(TurboMACE(program), ATOMS, reference_element="H", candidates=["H", "C"]).compute(fractions)
    want = reference.compute(fractions)
    for key, atol in (("energy", 1e-6), ("forces", 1e-5), ("stress", 1e-6), ("dE_dlambda", 1e-6)):
        np.testing.assert_allclose(spline[key], want[key], rtol=0, atol=atol, err_msg=key)


@pytest.mark.parametrize("fractions", [[0.35, 0.65], [[0.35, 0.65], [0.8, 0.2]]])
def test_zbl_matches_reference(fractions):
    atoms = Atoms("HOH", positions=[[0, 0, 0], [.65, .05, 0], [.39, .52, .15]], cell=[4, 4, 4], pbc=True)
    _assert_match(*_pair(export_model(_model(pair_repulsion=True)), atoms), fractions)


def test_finite_differences(plain):
    native, _ = _pair(plain, ATOMS)
    fractions = np.array([[0.35, 0.65], [0.8, 0.2]])
    result = native.compute(fractions)
    h = 1e-5
    for site in range(2):
        delta = np.zeros_like(fractions)
        delta[site] = [-h, h]
        fd = (native.compute(fractions + delta)["energy"] - native.compute(fractions - delta)["energy"]) / (2 * h)
        np.testing.assert_allclose(fd, np.diff(result["dE_dlambda"][site])[0], rtol=1e-7, atol=1e-9)
    model = native.model
    for atom in (0, 1):  # a mixed site and an ordinary atom with mixed neighbours
        energies = []
        for sign in (1, -1):
            moved = ATOMS.copy()
            moved.positions[atom, 1] += sign * h
            energies.append(Alchemical(model, moved, reference_element="H", candidates=["H", "C"])
                            .compute(fractions)["energy"])
        np.testing.assert_allclose((energies[0] - energies[1]) / (2 * h), -result["forces"][atom, 1],
                                   rtol=1e-7, atol=1e-9)
    energies = []
    for sign in (1, -1):
        moved = ATOMS.copy()
        deformation = np.eye(3)
        deformation[0, 1] = deformation[1, 0] = sign * h / 2
        moved.set_cell(ATOMS.cell.array @ deformation, scale_atoms=True)
        energies.append(Alchemical(model, moved, reference_element="H", candidates=["H", "C"])
                        .compute(fractions)["energy"])
    np.testing.assert_allclose((energies[0] - energies[1]) / (2 * h), result["stress"][0, 1] * ATOMS.get_volume(),
                               rtol=1e-7, atol=1e-9)


def test_spline_radial(plain):
    # The default (spline) radial functions: the reference to spline accuracy, and its own derivatives consistent.
    kwargs = dict(reference_element="H", candidates=["H", "C"])
    native = Alchemical(TurboMACE(plain), ATOMS, **kwargs)
    fractions = np.array([[0.35, 0.65], [0.8, 0.2]])
    result = native.compute(fractions)
    want = AlchemicalReference(plain, ATOMS, **kwargs).compute(fractions)
    for key, atol in (("energy", 1e-6), ("forces", 1e-5), ("stress", 1e-6), ("dE_dlambda", 1e-6)):
        np.testing.assert_allclose(result[key], want[key], rtol=0, atol=atol, err_msg=key)
    h = 1e-5
    delta = np.array([[-h, h], [0, 0]])
    fd = (native.compute(fractions + delta)["energy"] - native.compute(fractions - delta)["energy"]) / (2 * h)
    np.testing.assert_allclose(fd, np.diff(result["dE_dlambda"][0])[0], rtol=1e-7, atol=1e-9)
    energies = []
    for sign in (1, -1):
        moved = ATOMS.copy()
        moved.positions[1, 0] += sign * h
        energies.append(Alchemical(native.model, moved, **kwargs).compute(fractions)["energy"])
    np.testing.assert_allclose((energies[0] - energies[1]) / (2 * h), -result["forces"][1, 0], rtol=1e-6, atol=1e-8)


def test_updates_reuse_graph_and_leave_the_model_unchanged(plain, monkeypatch):
    model = TurboMACE(plain, radial="exact")
    other = Atoms("HOOH", positions=[[0, 0, 0], [0.9, 0.1, 0], [1.4, 1.2, 0.3], [2.2, 1.4, 0.1]],
                  cell=[4.1, 3.9, 4.0], pbc=True)
    before = model.compute([other])
    native = Alchemical(model, ATOMS, reference_element="H", candidates=["H", "C"])

    def reject_rebuild(*args, **kwargs):
        pytest.fail("fraction update rebuilt the graph")

    monkeypatch.setattr("turbomace.reference.alchemical.build_graph", reject_rebuild)
    first = native.compute([0.3, 0.7])
    monkeypatch.setattr(native, "_state_graph", reject_rebuild)
    versions = {id(graph): arrays["version"] for graph, arrays in native._arrays.values()}
    second = native.compute([0.6, 0.4])
    assert first["energy"] != second["energy"]
    assert {id(graph): arrays["version"] for graph, arrays in native._arrays.values()} == versions
    assert not model.engine.alchemical
    after = model.compute([other])  # the weights are cleared: ordinary calls give the same bits as before
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(np.asarray(after[key]), np.asarray(before[key]), err_msg=key)


def test_isolated_and_all_mixed(plain):
    atom = Atoms("H")
    native, reference = _pair(plain, atom)
    _assert_match(native, reference, [0.3, 0.7])
    molecule = Atoms("H3", positions=[[0, 0, 0], [0.8, 0.1, 0], [0.2, 1.1, 0]])
    native, reference = _pair(plain, molecule)
    for fractions in ([0.4, 0.6], [[0.4, 0.6], [1, 0], [0.5, 0.5]]):
        _assert_match(native, reference, fractions)


def test_refusals(plain):
    with pytest.raises(NotImplementedError, match="float64"):
        Alchemical(TurboMACE(plain, precision="fp32"), ATOMS, reference_element="H", candidates=["H", "C"])
    native = Alchemical(TurboMACE(plain, radial="exact"), ATOMS, reference_element="H", candidates=["H", "C"])
    for fractions in ([1], [0.1, 0.6], [[0.3, 0.7]]):
        with pytest.raises(ValueError, match="fractions"):
            native.compute(fractions)
    engine = native.model.engine
    with pytest.raises(ValueError, match="finite"):
        engine.set_alchemical_weights(np.array([np.nan]), np.zeros(0))
    native.compute([0.5, 0.5])  # clears the weights when it returns
    (_, arrays), = native._arrays.values()
    with pytest.raises(RuntimeError, match="no alchemical edge gradient"):
        engine.alchemical_edge_grad(np.zeros(len(arrays["sender"])))
    with pytest.raises(ValueError, match="one node weight per atom"):
        engine.set_alchemical_weights(np.ones(2), np.ones(3))
        try:
            engine.compute(arrays["positions"], arrays["species"], arrays["system"], arrays["sender"],
                           arrays["receiver"], arrays["shifts"], 1, arrays["version"], True, True, np.zeros(1),
                           None, None, None)
        finally:
            engine.set_alchemical_weights(np.zeros(0), np.zeros(0))


@pytest.mark.slow
@pytest.mark.skipif(not (os.environ.get("TM_OMAT_TMACE") or os.environ.get("TM_OMAT_MODEL")),
                    reason="set TM_OMAT_TMACE (or TM_OMAT_MODEL) to MACE-OMAT-0 medium")
def test_trained_omat_srtio3_native():
    from bench.suite import perovskite

    exported = os.environ.get("TM_OMAT_TMACE")
    if exported:
        program = Program.load(exported)
    else:
        model = torch.load(os.environ["TM_OMAT_MODEL"], map_location="cpu", weights_only=False).double().eval()
        program = export_model(model)
    atoms = perovskite(1, seed=0, rattle=0.02)
    native, reference = _pair(program, atoms, reference_element="Sr", candidates=["Sr", "Ba"])
    for fractions in ([1.0, 0.0], [0.0, 1.0], [0.65, 0.35]):
        got = _assert_match(native, reference, fractions)
    h = 1e-5
    delta = np.array([-h, h])
    fractions = np.array([0.65, 0.35])
    fd = (native.compute(fractions + delta)["energy"] - native.compute(fractions - delta)["energy"]) / (2 * h)
    np.testing.assert_allclose(np.diff(got["dE_dlambda"])[0], fd, rtol=1e-7, atol=1e-8)
