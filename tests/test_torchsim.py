import numpy as np
import pytest
import torch

torch_sim = pytest.importorskip("torch_sim")

from helpers import make_model, sample_structures  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.torchsim import TorchSimModel  # noqa: E402


@pytest.fixture(scope="module")
def models():
    model = make_model(zs=(1, 6, 8, 12, 14, 26))  # elements used by torch-sim's validator
    return model, load(export_model(model), radial="exact")


def test_validate_model_outputs(models):
    from torch_sim.models.interface import validate_model_outputs

    _, tm = models
    validate_model_outputs(TorchSimModel(tm), torch.device("cpu"), torch.float64)


@pytest.mark.parametrize("zbl", [False, True])
def test_matches_mace_torchsim_with_skin(models, zbl):
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model, tm = models
    if zbl:
        model = make_model(zs=(1, 6, 8, 12, 14, 26), pair_repulsion=True,
                           distance_transform="Agnesi", r_max=3.0)
        tm = load(export_model(model), radial="exact")
    atoms = sample_structures(zs=(1, 6, 8))[:2]
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    ours = TorchSimModel(tm, skin=0.6)
    ref = MaceTorchSimModel(model, device=torch.device("cpu"), dtype=torch.float64)
    rng = np.random.default_rng(0)
    rebuilds = 0
    for step in range(6):
        a, b = ours(state), ref(state)
        for k in ("energy", "forces", "stress"):
            assert torch.allclose(a[k], b[k], atol=1e-9, rtol=0), (step, k)
        v_before = ours._cache["version"]
        state.positions = state.positions + 0.03 * torch.from_numpy(rng.normal(size=(state.n_atoms, 3)))
        state.cell = state.cell * (1 + 0.002)
        ours(state)
        rebuilds += ours._cache["version"] != v_before
    assert rebuilds < 6  # the skin was actually reused
