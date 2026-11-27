"""Energy, force and configurational-pressure parity across live torch-sim cell and batch changes (#492).

Set TM_TORCHSIM_QUAL_STEPS to extend the CUDA runs on qualification hardware.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms

ts = pytest.importorskip("torch_sim")

from support.devices import skip_unless_cuda
from turbomace import load
from turbomace.torchsim import TorchSimModel


class CheckedSkin(TorchSimModel):
    def __init__(self, model, fresh):
        super().__init__(model, skin=0.5)
        self.fresh = fresh
        self.batch_sizes = set()
        self.rebuilds = self.strained_reuses = 0
        self.previous_cell = None

    def forward(self, state, **kwargs):
        previous_version = self._cache["version"] if self._cache else None
        actual = super().forward(state, **kwargs)
        expected = self.fresh(state, **kwargs)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-8, atol=1e-9)
        pressure = -actual["stress"].diagonal(dim1=-2, dim2=-1).mean(-1)
        reference_pressure = -expected["stress"].diagonal(dim1=-2, dim2=-1).mean(-1)
        torch.testing.assert_close(pressure, reference_pressure, rtol=1e-8, atol=1e-9)

        self.batch_sizes.add(tuple(state.n_atoms_per_system.tolist()))
        if previous_version != self._cache["version"]:
            self.rebuilds += 1
        elif not torch.equal(state.row_vector_cell, self.previous_cell):
            self.strained_reuses += 1
        self.previous_cell = state.row_vector_cell.clone()
        return actual


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("workflow", ["npt", "cell-filter"])
@pytest.mark.filterwarnings("ignore:Optimize has reached max steps:UserWarning")
def test_autobatched_changing_cells_match_fresh_graphs(device, workflow):
    if device == "cuda":
        skip_unless_cuda()
    steps = int(os.environ.get("TM_TORCHSIM_QUAL_STEPS", "6")) if device == "cuda" else 6
    checkpoint = Path(__file__).resolve().parents[2] / "python/turbomace_doctor/data/doctor.tmace"
    cached = load(checkpoint, device=device, precision="fp64", radial="exact")
    fresh = TorchSimModel(load(checkpoint, device=device, precision="fp64", radial="exact"), skin=0)
    model = CheckedSkin(cached, fresh)

    a = Atoms("HO", positions=[[1, 1, 1], [2.1, 1.2, 1.1]], cell=[6, 6, 6], pbc=True)
    b = a.copy()
    b.set_cell([6.004, 6, 6], scale_atoms=True)
    c = Atoms("HCO", positions=[[1, 1, 1], [2, 2, 1.1], [3.2, 2, 2]], cell=[7, 6, 7], pbc=True)
    inputs = [a, b, c]
    # The two similar 2-atom systems can reuse one list under a slight strain; the 3-atom system forces a rebuild.
    budget = dict(memory_scales_with="n_atoms", max_memory_scaler=3)
    if workflow == "npt":
        batches = ts.BinningAutoBatcher(model, **budget)
        final = ts.integrate(inputs, model, integrator=ts.Integrator.npt_isotropic_crescale, n_steps=steps,
                             temperature=100., timestep=.0005, autobatcher=batches, init_kwargs={"seed": 157},
                             external_pressure=0.0)
    else:
        batches = ts.InFlightAutoBatcher(model, **budget)
        final = ts.optimize(inputs, model, optimizer=ts.Optimizer.fire, init_kwargs={"cell_filter": ts.CellFilter.frechet},
                            max_steps=steps, steps_between_swaps=1, autobatcher=batches,
                            convergence_fn=ts.generate_force_convergence_fn(0., include_cell_forces=True))
    assert model.batch_sizes == {(2,), (3,)}
    assert model.rebuilds > 1 and model.strained_reuses > 0
    cells = final.row_vector_cell.detach().cpu().numpy()
    initial = np.stack([atoms.cell.array for atoms in inputs])
    assert np.all(np.abs(cells - initial).max(axis=(1, 2)) > 1e-10)
