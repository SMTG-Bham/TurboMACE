"""Alchemical MACE (Nam et al. equations 4–7), tested through the public mace-torch modules."""

import os
from contextlib import ExitStack
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch
from ase import Atoms

from support.helpers import mace_batch, mace_oracle
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
from turbomace.program import Op, Program
from turbomace.reference import AlchemicalReference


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


@pytest.fixture(scope="module")
def case():
    # The cell includes ordinary--ordinary, mixed--mixed and mixed--ordinary edges and periodic images.
    atoms = Atoms("HOHO", positions=[[0, 0, 0], [1.1, 0.1, 0], [2, 1, 0.2], [0.2, 1.7, 0.5]],
                  cell=[[3.7, 0, 0], [0.3, 4.1, 0], [0.4, 0.1, 4.3]], pbc=True)
    model = _model()
    program = export_model(model)
    return atoms, model, program, AlchemicalReference(program, atoms, reference_element="H", candidates=["H", "C"])


def _oracle(model, atoms, fractions, reference_z=1, candidates=(1, 6)):
    # mace-torch builds its own neighbour list on individually expanded atoms; remove cross-state edges (Eq. 4).
    mixed_sites = np.flatnonzero(atoms.numbers == reference_z).tolist()
    independent = np.ndim(fractions) == 2
    states = (list(product(candidates, repeat=len(mixed_sites))) if independent
              else [(z,) * len(mixed_sites) for z in candidates])
    nodes = []
    for atom, z in enumerate(atoms.numbers):
        if z == reference_z:
            site = mixed_sites.index(atom)
            nodes.extend((atom, state, assignment[site]) for state, assignment in enumerate(states, start=1))
        else:
            nodes.append((atom, 0, z))
    parent, state, numbers = map(list, zip(*nodes))
    expanded = Atoms(numbers=numbers, positions=atoms.positions[parent], cell=atoms.cell, pbc=True)
    data = mace_batch(model, [expanded]).to_dict()
    state = torch.tensor(state)
    alpha, beta = state[data["edge_index"][1]], state[data["edge_index"][0]]
    keep = (alpha == 0) | (beta == 0) | (alpha == beta)
    data["edge_index"] = data["edge_index"][:, keep]
    data["unit_shifts"] = data["unit_shifts"][keep]

    positions = torch.tensor(atoms.positions, requires_grad=True)
    strain = torch.zeros(3, 3, requires_grad=True)
    deformation = torch.eye(3) + (strain + strain.T) / 2
    data["positions"] = (positions @ deformation)[parent]
    data["cell"] = torch.tensor(atoms.cell.array) @ deformation
    data["shifts"] = data["unit_shifts"] @ data["cell"]
    fractions = torch.tensor(fractions, requires_grad=True)
    joint_weights = fractions
    if independent:
        joint_weights = fractions[0]
        for row in fractions[1:]:
            joint_weights = torch.outer(joint_weights, row).flatten()
    weights = torch.cat((torch.ones(1), joint_weights))
    # The public cutoff argument multiplies the message and the learned density after their edge networks.
    edge_weights = torch.where(alpha[keep] == 0, weights[beta[keep]], 1.0)

    def weight_edges(module, args, kwargs):
        cutoff = kwargs["cutoff"]
        kwargs["cutoff"] = edge_weights[:, None] if cutoff is None else cutoff * edge_weights[:, None]
        return args, kwargs

    with ExitStack() as stack:
        for block in model.interactions:
            stack.enter_context(block.register_forward_pre_hook(weight_edges, with_kwargs=True))
        output = model(data, compute_force=False, compute_stress=False)
    energy = output["node_energy"] @ weights[state]
    grad_pos, grad_strain, grad_lambda = torch.autograd.grad(energy, (positions, strain, fractions))
    return {"energy": energy.item(), "forces": -grad_pos.numpy(), "stress": grad_strain.numpy() / atoms.get_volume(),
            "dE_dlambda": grad_lambda.numpy()}


def test_endpoints_match_pure_mace_and_updates_reuse_graph(case, monkeypatch):
    atoms, model, _, prepared = case

    def reject_rebuild(*args, **kwargs):
        pytest.fail("fraction update rebuilt the physical graph")

    monkeypatch.setattr("turbomace.reference.alchemical.build_graph", reject_rebuild)
    for fractions, element in (([1.0, 0.0], 1), ([0.0, 1.0], 6)):
        pure = atoms.copy()
        pure.numbers[atoms.numbers == 1] = element
        oracle = mace_oracle(model, [pure])
        result = prepared.compute(fractions)
        for key in ("energy", "forces", "stress"):
            expected = oracle[key] if key == "forces" else oracle[key][0]
            np.testing.assert_allclose(result[key], expected, rtol=1e-10, atol=1e-10)


def test_interior_matches_mace_and_finite_differences(case):
    atoms, model, program, prepared = case
    fractions = np.array([0.35, 0.65])
    result = prepared.compute(fractions)
    for key, expected in _oracle(model, atoms, fractions).items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-9, atol=1e-10)

    h = 1e-5
    delta = h * np.array([-1, 1])
    fd = (prepared.compute(fractions + delta)["energy"] - prepared.compute(fractions - delta)["energy"]) / (2 * h)
    np.testing.assert_allclose(fd, np.diff(result["dE_dlambda"])[0], rtol=1e-6, atol=1e-8)
    for observable in ("force", "stress"):
        energies = []
        for sign in (1, -1):
            moved = atoms.copy()
            if observable == "force":
                moved.positions[0, 1] += sign * h
            else:
                deformation = np.eye(3)
                deformation[0, 1] = deformation[1, 0] = sign * h / 2
                moved.set_cell(atoms.cell.array @ deformation, scale_atoms=True)
            trial = AlchemicalReference(program, moved, reference_element="H", candidates=["H", "C"])
            energies.append(trial.compute(fractions)["energy"])
        dE = (energies[0] - energies[1]) / (2 * h)
        expected = -result["forces"][0, 1] if observable == "force" else result["stress"][0, 1] * atoms.get_volume()
        np.testing.assert_allclose(dE, expected, rtol=1e-6, atol=1e-8)


def test_independent_site_fractions_match_mace_and_reuse_graph(case, monkeypatch):
    atoms, model, program, _ = case
    scan = AlchemicalReference(program, atoms, reference_element="H", candidates=["H", "C"])

    def reject_rebuild(*args, **kwargs):
        pytest.fail("fraction update rebuilt the graph")

    monkeypatch.setattr("turbomace.reference.alchemical.build_graph", reject_rebuild)
    fractions = np.array([[0.35, 0.65], [0.8, 0.2]])
    result = scan.compute(fractions)
    for key, expected in _oracle(model, atoms, fractions).items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-9, atol=1e-10)
    monkeypatch.setattr(scan, "_state_graph", reject_rebuild)
    for first in (0, 1):
        for second in (0, 1):
            pure = atoms.copy()
            pure.numbers[atoms.numbers == 1] = np.array([1, 6])[[first, second]]
            expected = mace_oracle(model, [pure])
            endpoint = scan.compute(np.eye(2)[[first, second]])
            for key in ("energy", "forces", "stress"):
                pure_value = expected[key] if key == "forces" else expected[key][0]
                np.testing.assert_allclose(endpoint[key], pure_value, rtol=1e-10, atol=1e-10)
    for site in range(2):
        h = 1e-5
        delta = np.zeros_like(fractions)
        delta[site] = [-h, h]
        fd = (scan.compute(fractions + delta)["energy"] - scan.compute(fractions - delta)["energy"]) / (2 * h)
        np.testing.assert_allclose(fd, np.diff(result["dE_dlambda"][site])[0], rtol=1e-6, atol=1e-8)


def test_independent_site_state_limit(case):
    atoms, _, program, _ = case
    scan = AlchemicalReference(program, atoms, reference_element="H", candidates=["H", "C"], max_joint_states=3)
    with pytest.raises(ValueError, match="exceeding max_joint_states=3"):
        scan.compute([[0.5, 0.5], [0.5, 0.5]])
    assert np.isfinite(scan.compute([0.5, 0.5])["energy"])


def test_isolated_site_without_cell(case):
    _, _, program, _ = case
    atom = Atoms("H")
    with torch.inference_mode():
        prepared = AlchemicalReference(program, atom, reference_element=1, candidates=[1, 6])
        pure = [prepared.compute(fractions)["energy"] for fractions in ([1.0, 0.0], [0.0, 1.0])]
        result = prepared.compute([0.3, 0.7])
        per_site = prepared.compute([[0.3, 0.7]])
    for key in ("energy", "forces", "stress"):
        np.testing.assert_allclose(per_site[key], result[key])
    np.testing.assert_allclose(per_site["dE_dlambda"], result["dE_dlambda"][None, :])
    np.testing.assert_allclose(result["energy"], np.dot([0.3, 0.7], pure))
    np.testing.assert_allclose(result["dE_dlambda"], pure)
    np.testing.assert_array_equal(result["forces"], np.zeros((1, 3)))
    np.testing.assert_array_equal(result["stress"], np.zeros((3, 3)))


def test_all_sites_mixed_in_a_molecule(case):
    _, model, program, _ = case
    molecule = Atoms("H3", positions=[[0, 0, 0], [0.8, 0.1, 0], [0.2, 1.1, 0]])
    fractions = [0.4, 0.6]
    result = AlchemicalReference(program, molecule, reference_element="H", candidates=["H", "C"]).compute(fractions)
    # Without ordinary atoms, the compositional states are two disjoint pure MACE graphs.
    endpoints = []
    for z in (1, 6):
        pure = molecule.copy()
        pure.numbers[:] = z
        endpoints.append(mace_oracle(model, [pure]))
    energies = [x["energy"][0] for x in endpoints]
    np.testing.assert_allclose(result["dE_dlambda"], energies, atol=1e-10)
    np.testing.assert_allclose(result["energy"], np.dot(fractions, energies), atol=1e-10)
    np.testing.assert_allclose(result["forces"], sum(w * x["forces"] for w, x in zip(fractions, endpoints)), atol=1e-10)


def test_agnesi_interior_matches_mace(case):
    atoms, _, _, _ = case
    model = _model(distance_transform="Agnesi")
    scan = AlchemicalReference(export_model(model), atoms, reference_element="H", candidates=["H", "C"])
    fractions = [0.2, 0.8]
    result = scan.compute(fractions)
    for key, expected in _oracle(model, atoms, fractions).items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(("first_block", "block", "apply_cutoff"), [
    ("RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock", True),
    ("RealAgnosticResidualInteractionBlock", "RealAgnosticDensityResidualInteractionBlock", False),
    ("RealAgnosticDensityInteractionBlock", "RealAgnosticResidualNonLinearInteractionBlock", False),
    ("RealAgnosticResidualNonLinearInteractionBlock", "RealAgnosticResidualNonLinearInteractionBlock", True),
])
def test_density_normalisation_matches_mace(case, first_block, block, apply_cutoff):
    atoms, _, _, _ = case
    model = _model(block=block, first_block=first_block, apply_cutoff=apply_cutoff)
    with torch.no_grad():
        for interaction in model.interactions:
            if hasattr(interaction, "beta"):
                interaction.alpha.fill_(1.7)
                interaction.beta.fill_(0.45)
    scan = AlchemicalReference(export_model(model), atoms, reference_element="H", candidates=["H", "C"])
    fractions = np.array([[0.23, 0.77], [0.65, 0.35]])
    result = scan.compute(fractions)
    for key, expected in _oracle(model, atoms, fractions).items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-9, atol=1e-10)
    h = 1e-5
    delta = np.array([[-h, h], [0, 0]])
    fd = (scan.compute(fractions + delta)["energy"] - scan.compute(fractions - delta)["energy"]) / (2 * h)
    np.testing.assert_allclose(fd, np.diff(result["dE_dlambda"][0])[0], rtol=1e-6, atol=1e-8)

    pure = atoms.copy()
    pure.numbers[atoms.numbers == 1] = [6, 1]
    expected = mace_oracle(model, [pure])
    endpoint = scan.compute([[0, 1], [1, 0]])
    for key in ("energy", "forces", "stress"):
        pure_value = expected[key] if key == "forces" else expected[key][0]
        np.testing.assert_allclose(endpoint[key], pure_value, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("shared", [False, True])
def test_zbl_pairs_match_weighted_pure_mace_contributions(case, shared):
    # The two mixed sites interact with one another and with the ordinary oxygen inside the ZBL cutoff.
    atoms = Atoms("HOH", positions=[[0, 0, 0], [.65, .05, 0], [.39, .52, .15]], cell=[4, 4, 4], pbc=True)
    model = _model(pair_repulsion=True)
    assignments = [(0, 0), (1, 1)] if shared else [(0, 0), (0, 1), (1, 0), (1, 1)]
    pure = []
    for first, second in assignments:
        structure = atoms.copy()
        structure.numbers[[0, 2]] = np.array([1, 6])[[first, second]]
        pure.append(structure)
    scan = AlchemicalReference(export_model(model), atoms, reference_element="H", candidates=["H", "C"])
    with_pair = [mace_oracle(model, [at]) for at in pure]
    # Switch off just the additive pair term on the very same model and compare the physical differences.
    del model.pair_repulsion
    without_pair = [mace_oracle(model, [at]) for at in pure]
    fractions = torch.tensor([.35, .65] if shared else [[.35, .65], [.8, .2]], requires_grad=True)
    weights = fractions if shared else torch.outer(fractions[0], fractions[1]).flatten()
    result = scan.compute(fractions.detach().numpy())
    neural = _oracle(model, atoms, fractions.detach().numpy())
    for key in ("energy", "forces", "stress"):
        delta = np.stack([a[key] - b[key] for a, b in zip(with_pair, without_pair)])
        if key != "forces":
            delta = delta[:, 0]
        expected = np.tensordot(weights.detach().numpy(), delta, axes=1)
        np.testing.assert_allclose(result[key] - neural[key], expected, rtol=1e-9, atol=1e-10)
        if key == "energy":
            assert expected > 0.1
            gradient, = torch.autograd.grad(weights @ torch.as_tensor(delta), fractions)
            np.testing.assert_allclose(result["dE_dlambda"] - neural["dE_dlambda"], gradient.numpy(), atol=1e-10)


def test_refuses_unsupported_programs_and_bad_fractions(case):
    atoms, _, program, prepared = case
    for fractions in ([1], [np.nan, 0.5], [0.1, 0.6], [-0.1, 1.1], [[0.3, 0.7]],
                      [[0.5, 0.4], [0.6, 0.5]], [[0.5, 0.5], [1.1, -0.1]]):
        with pytest.raises(ValueError, match="fractions"):
            prepared.compute(fractions)
    for z, candidates in (("H", ["C", "C"]), ("C", ["H", "C"]), ("H", ["H", "Sr"])):
        with pytest.raises(ValueError):
            AlchemicalReference(program, atoms, reference_element=z, candidates=candidates)
    for key, value in (("num_interactions", 3), ("model_class", "MACELES"), ("program_heads", ["a", "b"])):
        with pytest.raises(ValueError, match="two-interaction"):
            AlchemicalReference(replace(program, meta=dict(program.meta, **{key: value})), atoms,
                                reference_element="H", candidates=["H", "C"])
    for name in ("edge_sum", "node_div", "edge_mlp"):
        with pytest.raises(ValueError, match=name):
            AlchemicalReference(replace(program, ops=program.ops + [Op(name, [], "x")]), atoms,
                                reference_element="H", candidates=["H", "C"])


ATTENTION = "RealAgnosticAttResidualInteractionBlock"
# Attention blocks: in both layers (the first folded to an element-pair radial, or as its own edge network with
# TM_ATT_PAIR=0), and in the second layer only, where the edge network reads features of mixed neighbourhoods.
ATTENTION_CASES = {
    "both": (dict(first_block=ATTENTION, block=ATTENTION), "1"),
    "both-unfolded": (dict(first_block=ATTENTION, block=ATTENTION), "0"),
    "first": (dict(first_block=ATTENTION), "1"),
    "second-nocut": (dict(block=ATTENTION, apply_cutoff=False), "1"),
}


@pytest.mark.parametrize("name", ATTENTION_CASES)
def test_attention_matches_weighted_mace(case, monkeypatch, name):
    # The edge weight multiplies the attention block's message weights after its edge network, where mace-torch
    # applies its cutoff (the oracle's hook); the network reads the sender and receiver features unweighted.
    atoms, _, _, _ = case
    options, fold = ATTENTION_CASES[name]
    monkeypatch.setenv("TM_ATT_PAIR", fold)
    model = _model(**options)
    program = export_model(model)
    assert any(op.op == "edge_mlp" for op in program.ops) == (fold == "0" or "block" in options)
    scan = AlchemicalReference(program, atoms, reference_element="H", candidates=["H", "C"])
    for fractions in (np.array([0.35, 0.65]), np.array([[0.23, 0.77], [0.65, 0.35]])):
        result = scan.compute(fractions)
        for key, expected in _oracle(model, atoms, fractions).items():
            np.testing.assert_allclose(result[key], expected, rtol=1e-9, atol=1e-10, err_msg=key)
        h = 1e-5
        delta = np.zeros_like(fractions)
        delta[..., :] = [-h, h]
        if fractions.ndim == 2:
            delta[1] = 0
        fd = (scan.compute(fractions + delta)["energy"] - scan.compute(fractions - delta)["energy"]) / (2 * h)
        projected = np.diff(result["dE_dlambda"] if fractions.ndim == 1 else result["dE_dlambda"][0])[0]
        np.testing.assert_allclose(fd, projected, rtol=1e-6, atol=1e-8)
    for first in (0, 1):
        for second in (0, 1):
            pure = atoms.copy()
            pure.numbers[atoms.numbers == 1] = np.array([1, 6])[[first, second]]
            expected = mace_oracle(model, [pure])
            endpoint = scan.compute(np.eye(2)[[first, second]])
            if first == second:
                shared = scan.compute(np.eye(2)[first])
                for key in ("energy", "forces", "stress"):
                    np.testing.assert_allclose(shared[key], endpoint[key], rtol=1e-12, atol=1e-12)
            for key in ("energy", "forces", "stress"):
                pure_value = expected[key] if key == "forces" else expected[key][0]
                np.testing.assert_allclose(endpoint[key], pure_value, rtol=1e-10, atol=1e-10, err_msg=key)


def test_refuses_unpaired_nonlinear_messages(case, monkeypatch):
    # A pair-conditioned message without a density is accepted only as a folded attention block (one table at both
    # ends of the edge); a NonLinear-like message with distinct source and target tables is still refused.
    atoms, _, _, _ = case
    monkeypatch.setenv("TM_ATT_PAIR", "1")
    program = export_model(_model(first_block=ATTENTION))
    radial, = (op for op in program.ops if op.op == "radial")
    g = next(g for g, group in enumerate(radial.attrs["groups"]) if group.get("pair_inputs"))
    tensors = dict(program.tensors)
    tensors[radial.params[f"g{g}_tgt"]] = tensors[radial.params[f"g{g}_tgt"]] + 0.25
    with pytest.raises(ValueError, match="pair-conditioned"):
        AlchemicalReference(replace(program, tensors=tensors), atoms, reference_element="H", candidates=["H", "C"])


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("TM_OMAT_MODEL"), reason="set TM_OMAT_MODEL to mace-omat-0-medium.model")
def test_trained_omat_srtio3(monkeypatch):
    from bench.suite import _file_hash, perovskite

    path = os.environ["TM_OMAT_MODEL"]
    assert _file_hash(path) == "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a", (
        "expected the released MACE-OMAT-0 medium checkpoint"
    )
    model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
    atoms = perovskite(1, seed=0, rattle=0.02)  # avoid symmetry-enforced zeros in forces and shear stress
    exported = os.environ.get("TM_OMAT_TMACE")
    program = Program.load(exported) if exported else export_model(model)
    scan = AlchemicalReference(program, atoms, reference_element="Sr", candidates=["Sr", "Ba"])
    pure = [atoms, atoms.copy()]
    pure[1].numbers[0] = 56
    with_pair = [mace_oracle(model, [at]) for at in pure]
    for fractions, expected in zip(np.eye(2), with_pair):
        endpoint = scan.compute(fractions)
        for key in ("energy", "forces", "stress"):
            target = expected[key] if key == "forces" else expected[key][0]
            np.testing.assert_allclose(endpoint[key], target, rtol=0, atol=1e-10)

    fractions = np.array([0.65, 0.35])
    interior = scan.compute(fractions)
    # Short-range pair repulsion is additive across the two pure assignments (one mixed site).
    monkeypatch.delattr(model, "pair_repulsion")
    without_pair = [mace_oracle(model, [at]) for at in pure]
    neural = _oracle(model, atoms, fractions, reference_z=38, candidates=(38, 56))
    for key in ("energy", "forces", "stress"):
        pair = np.stack([a[key] - b[key] for a, b in zip(with_pair, without_pair)])
        if key != "forces":
            pair = pair[:, 0]
        target = neural[key] + np.tensordot(fractions, pair, axes=1)
        np.testing.assert_allclose(interior[key], target, rtol=0, atol=1e-10)
        if key == "energy":
            projected = np.diff(neural["dE_dlambda"] + pair)[0]
            np.testing.assert_allclose(np.diff(interior["dE_dlambda"])[0], projected, rtol=0, atol=1e-10)

    h = 1e-5
    delta = np.array([-h, h])
    fd = (scan.compute(fractions + delta)["energy"] - scan.compute(fractions - delta)["energy"]) / (2 * h)
    np.testing.assert_allclose(np.diff(interior["dE_dlambda"])[0], fd, rtol=1e-7, atol=1e-8)
