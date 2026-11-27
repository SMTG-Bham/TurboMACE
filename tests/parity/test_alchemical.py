"""Alchemical MACE (Nam et al. equations 4–7), tested through the public mace-torch modules."""

from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pytest
import torch
from ase import Atoms

from support.helpers import mace_batch, mace_oracle
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
from turbomace.program import Op
from turbomace.reference import AlchemicalReference


def _model(distance_transform="None"):
    return make_model(hidden="3x0e+3x1o", max_ell=1, correlation=2, r_max=3.1, radial_MLP=(4,),
                      mlp="3x0e", seed=21, distance_transform=distance_transform)


@pytest.fixture(scope="module")
def case():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        # The cell includes ordinary--ordinary, mixed--mixed and mixed--ordinary edges and periodic images.
        atoms = Atoms("HOHO", positions=[[0, 0, 0], [1.1, 0.1, 0], [2, 1, 0.2], [0.2, 1.7, 0.5]],
                      cell=[[3.7, 0, 0], [0.3, 4.1, 0], [0.4, 0.1, 4.3]], pbc=True)
        model = _model()
        program = export_model(model)
        yield atoms, model, program, AlchemicalReference(program, atoms, reference_element="H", candidates=["H", "C"])
    finally:
        torch.set_default_dtype(old)


def _oracle(model, atoms, fractions):
    # mace-torch builds its own neighbour list on individually expanded atoms; remove cross-state edges (Eq. 4).
    nodes = [(i, state, z) for i, original in enumerate(atoms.numbers)
             for state, z in ([(1, 1), (2, 6)] if original == 1 else [(0, original)])]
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
    weights = torch.cat((torch.ones(1), fractions))
    # Apply Eq. 6 on the unpooled two-body messages of the actual mace-torch interactions.
    edge_weights = torch.where(alpha[keep] == 0, weights[beta[keep]], 1.0)
    with ExitStack() as stack:
        for block in model.interactions:
            stack.enter_context(block.conv_tp.register_forward_hook(lambda mod, args, out: out * edge_weights[:, None]))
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


def test_isolated_site_without_cell(case):
    _, _, program, _ = case
    atom = Atoms("H")
    with torch.inference_mode():
        prepared = AlchemicalReference(program, atom, reference_element=1, candidates=[1, 6])
        pure = [prepared.compute(fractions)["energy"] for fractions in ([1.0, 0.0], [0.0, 1.0])]
        result = prepared.compute([0.3, 0.7])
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


def test_refuses_unsupported_programs_and_bad_fractions(case):
    atoms, _, program, prepared = case
    for fractions in ([1], [np.nan, 0.5], [0.1, 0.6], [-0.1, 1.1], [[0.3, 0.7]]):
        with pytest.raises(ValueError, match="fractions"):
            prepared.compute(fractions)
    for z, candidates in (("H", ["C", "C"]), ("C", ["H", "C"]), ("H", ["H", "Sr"])):
        with pytest.raises(ValueError):
            AlchemicalReference(program, atoms, reference_element=z, candidates=candidates)
    for key, value in (("num_interactions", 3), ("model_class", "MACELES"), ("program_heads", ["a", "b"])):
        with pytest.raises(ValueError, match="two-interaction"):
            AlchemicalReference(replace(program, meta=dict(program.meta, **{key: value})), atoms,
                                reference_element="H", candidates=["H", "C"])
    for name in ("edge_sum", "zbl", "edge_mlp"):
        with pytest.raises(ValueError, match=name):
            AlchemicalReference(replace(program, ops=program.ops + [Op(name, [], "x")]), atoms,
                                reference_element="H", candidates=["H", "C"])
