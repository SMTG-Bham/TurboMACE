"""Energy, force and configurational-pressure parity across live torch-sim cell and batch changes.

Set TM_TORCHSIM_QUAL_STEPS to extend the GPU runs on qualification hardware.
"""

import inspect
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


def _integrate_crescale(inputs, model, seed, **kwargs):
    if hasattr(ts.Integrator, "npt_crescale_isotropic"):
        state = ts.initialize_state(inputs, model.device, model.dtype)
        state.rng = seed
        return ts.integrate(state, model, integrator=ts.Integrator.npt_crescale_isotropic, **kwargs)
    return ts.integrate(inputs, model, integrator=ts.Integrator.npt_isotropic_crescale,
                        init_kwargs={"seed": seed}, **kwargs)


def _cell_filter():
    options = {"cell_filter": ts.CellFilter.frechet}
    return {"init_kwargs": options} if "init_kwargs" in inspect.signature(ts.optimize).parameters else options


def _check_device(device, monkeypatch):
    if device == "cuda":
        skip_unless_cuda()
    if device == "hip":
        if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            pytest.skip("requires ROCm PyTorch and an AMD GPU")
        monkeypatch.setenv("TM_HIP_TORCHSIM", "1")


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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda),
                                    pytest.param("hip", marks=pytest.mark.hip)])
@pytest.mark.parametrize("workflow", ["npt", "cell-filter"])
@pytest.mark.filterwarnings("ignore:Optimize has reached max steps:UserWarning")
def test_autobatched_changing_cells_match_fresh_graphs(device, workflow, monkeypatch):
    _check_device(device, monkeypatch)
    steps = int(os.environ.get("TM_TORCHSIM_QUAL_STEPS", "6")) if device != "cpu" else 6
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
        final = _integrate_crescale(inputs, model, seed=157, n_steps=steps,
                             temperature=100., timestep=.0005, autobatcher=batches,
                             external_pressure=0.0)
    else:
        batches = ts.InFlightAutoBatcher(model, **budget)
        final = ts.optimize(inputs, model, optimizer=ts.Optimizer.fire, **_cell_filter(),
                            max_steps=steps, steps_between_swaps=1, autobatcher=batches,
                            convergence_fn=ts.generate_force_convergence_fn(0., include_cell_forces=True))
    assert model.batch_sizes == {(2,), (3,)}
    assert model.rebuilds > 1 and model.strained_reuses > 0
    cells = final.row_vector_cell.detach().cpu().numpy()
    initial = np.stack([atoms.cell.array for atoms in inputs])
    assert np.all(np.abs(cells - initial).max(axis=(1, 2)) > 1e-10)


def _water(n_molecules, seed, density=0.95):
    """``n`` randomly oriented waters on a cubic grid of a periodic box at ``density`` g/cm^3."""
    from ase.build import molecule
    from scipy.spatial.transform import Rotation

    side = int(np.ceil(n_molecules ** (1 / 3)))
    a = (n_molecules * 18.015 / (0.6022 * density)) ** (1 / 3)
    rng = np.random.default_rng(seed)
    w = molecule("H2O")
    w.positions -= w.get_center_of_mass()
    pos, sym = [], []
    for i in range(n_molecules):
        idx = np.array(np.unravel_index(i, (side,) * 3))
        pos.append(w.positions @ Rotation.random(random_state=rng).as_matrix().T + (idx + 0.5) * a / side)
        sym += w.get_chemical_symbols()
    return Atoms(sym, positions=np.concatenate(pos), cell=np.eye(3) * a, pbc=True)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=pytest.mark.cuda),
                                    pytest.param("hip", marks=pytest.mark.hip)])
@pytest.mark.skipif(not os.environ.get("TM_TORCHSIM_QUAL_MODEL"),
                    reason="set TM_TORCHSIM_QUAL_MODEL to a trained water .tmace (e.g. MACE-OFF23 small)")
@pytest.mark.parametrize("workflow", ["npt", "cell-filter"])
@pytest.mark.filterwarnings("ignore:Optimize has reached max steps:UserWarning")
def test_trained_water_autobatched_runs_match_fresh_graphs(device, workflow, monkeypatch):
    """The same check as above with a trained model on liquid-density water boxes: three boxes of 27, 27
    (strained) and 64 molecules, a memory budget that fits one large or two small boxes, so the autobatchers
    regroup them, and every call's energy, forces, stress and pressure against a separately loaded zero-skin
    model. ``TM_TORCHSIM_QUAL_STEPS`` sets the length (default 200)."""
    _check_device(device, monkeypatch)
    steps = int(os.environ.get("TM_TORCHSIM_QUAL_STEPS", "200"))
    path = os.environ["TM_TORCHSIM_QUAL_MODEL"]
    cached = load(path, device=device, precision="fp64", radial="exact")
    fresh = TorchSimModel(load(path, device=device, precision="fp64", radial="exact"), skin=0)
    model = CheckedSkin(cached, fresh)
    a = _water(27, seed=1)
    b = a.copy()
    b.set_cell(a.cell.array * [1.003, 1.0, 1.0], scale_atoms=True)
    c = _water(64, seed=2)
    inputs = [a, b, c]
    budget = dict(memory_scales_with="n_atoms", max_memory_scaler=len(c))
    if workflow == "npt":
        batches = ts.BinningAutoBatcher(model, **budget)
        final = _integrate_crescale(inputs, model, seed=492, n_steps=steps,
                             temperature=300., timestep=.0005, autobatcher=batches,
                             external_pressure=0.0)
    else:
        batches = ts.InFlightAutoBatcher(model, **budget)
        final = ts.optimize(inputs, model, optimizer=ts.Optimizer.fire, **_cell_filter(),
                            max_steps=steps, steps_between_swaps=1, autobatcher=batches,
                            convergence_fn=ts.generate_force_convergence_fn(0., include_cell_forces=True))
    assert {(81,), (192,)} <= model.batch_sizes or {(81, 81), (192,)} <= model.batch_sizes, model.batch_sizes
    assert model.rebuilds > 1 and model.strained_reuses > 0, (model.rebuilds, model.strained_reuses)
    cells = final.row_vector_cell.detach().cpu().numpy()
    initial = np.stack([atoms.cell.array for atoms in inputs])
    assert np.all(np.abs(cells - initial).max(axis=(1, 2)) > 1e-10)
