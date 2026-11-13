"""First-order resident ROCm VJP qualification; no CPU emulation of hardware."""
from functools import lru_cache
from copy import deepcopy

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.hip


@pytest.fixture(scope="module")
def hip_native():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("resident autograd requires ROCm PyTorch and an AMD GPU")
    import turbomace._hip as native
    assert native.has_resident and native.has_caller_streams
    return native


@lru_cache(None)
def fixture():
    from support.helpers import make_model, sample_structures, mace_oracle
    from turbomace.export.mace_export import export_model
    oracle_model = make_model()
    atoms = sample_structures()
    oracle = mace_oracle(oracle_model, atoms)
    weights = np.array([2.0, -0.5, 1.25])
    coordinates = [(0, 0), (len(atoms[0]), 1), (len(atoms[0])+len(atoms[1]), 2)]
    # Independent fp64 public MACE energies avoid interpreting fp32 energy
    # quantization as a derivative. Same fixed topology, away from cutoffs.
    finite = []
    for atom, axis in coordinates:
        system = int(oracle["batch"][atom])
        local = atom-sum(len(a) for a in atoms[:system])
        values = []
        for sign in (1, -1):
            changed = [a.copy() for a in atoms]
            changed[system].positions[local, axis] += sign*1e-5
            values.append(np.dot(weights, mace_oracle(oracle_model, changed)["energy"]))
        finite.append((values[0]-values[1])/2e-5)
    return export_model(oracle_model), oracle, weights, coordinates, np.array(finite)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_weighted_resident_vjp_finite_difference_and_stream_lifetime(hip_native, precision, radial):
    from turbomace import load
    from turbomace.torch_op import energy
    program, oracle, weight_h, coordinates, finite = fixture()
    model = load(deepcopy(program), device="hip", precision=precision, radial=radial)
    sender, receiver = oracle["edge_index"]
    system = oracle["batch"].astype(np.int32)
    shifts = np.einsum("ei,eij->ej", oracle["unit_shifts"], oracle["cell"][system[receiver]])
    device = "cuda:0"
    tensors = [torch.as_tensor(a, device=device).contiguous() for a in
               (oracle["positions"], oracle["species"].astype(np.int32), system,
                sender.astype(np.int32), receiver.astype(np.int32), shifts)]
    positions = tensors[0].detach().requires_grad_(True)
    weights = torch.tensor(weight_h, device=device)
    args = (*tensors[1:], int(oracle["n_systems"]))
    forward, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    forward.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(forward):
        direct = model.compute_torch(positions.detach(), *args, version=501, virial=False)
        expected = -direct["forces"]*weights[tensors[2].long(), None]
        values = energy(model, positions, *args, version=501)
        loss = (values*weights).sum()
    consumer.wait_stream(forward)
    with torch.cuda.stream(consumer):
        # Another evaluation/release must not overwrite forces saved by autograd.
        changed = positions.detach().clone()
        changed[0, 0] += 0.05  # nonrigid change: translating every atom would preserve forces
        other = model.compute_torch(changed, *args, version=501, virial=False)
        model.engine.release_workspace()
        del direct
        gradient, = torch.autograd.grad(loss, positions)
    consumer.wait_stream(forward)  # ordinary Torch backward follows its forward stream
    consumer.synchronize()
    assert torch.isfinite(values).all() and torch.isfinite(gradient).all() and torch.isfinite(other["forces"]).all()
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    assert not torch.equal(gradient, -other["forces"]*weights[tensors[2].long(), None])
    sampled = gradient.detach().cpu().numpy()[tuple(np.array(coordinates).T)]
    oracle_gradient = -oracle["forces"]*weight_h[system, None]
    # Existing absolute exact-force gate and existing synthetic fp32/spline
    # force allowances, scaled only by the specified incoming energy weights.
    tolerance = 1e-9 if precision == "fp64" and radial == "exact" else (6e-7 if precision == "fp64" else 5e-6)
    scale = max(1.0, float(np.max(np.abs(oracle["forces"]))))
    assert np.max(np.abs(sampled-finite)) <= np.max(np.abs(weight_h))*scale*tolerance
    np.testing.assert_allclose(finite, oracle_gradient[tuple(np.array(coordinates).T)], rtol=0, atol=2e-9)
    with pytest.raises(RuntimeError, match="only first-order"):
        torch.autograd.grad(energy(model, positions, *args, version=502).sum(), positions, create_graph=True)
