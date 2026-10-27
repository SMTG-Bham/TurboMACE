import numpy as np
import torch

from helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.torch_op import energy


def test_energy_op_gradcheck():
    tm = load(export_model(make_model()), radial="exact")
    g, _, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    args = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    assert torch.autograd.gradcheck(lambda p: energy(tm, p, *args), (pos,), eps=1e-6, atol=1e-6)
