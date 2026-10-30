"""Large per-atom reference energies must not cost a float32 engine its energy resolution.

Foundation models carry atomic reference energies of hundreds to thousands of eV per atom. The engines now keep them
(and the output shift) out of the float32 node energy and add them in float64, so the energy error is that of the
interaction part, whatever the offset."""

import numpy as np
import pytest
import torch

from helpers import make_model, mace_oracle, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model

OFFSET = -3000.0  # eV per atom: the float32 spacing near 3000 is 2.4e-4 eV, 3 orders above the interaction error


@pytest.fixture(scope="module")
def case():
    model = make_model()
    with torch.no_grad():
        model.atomic_energies_fn.atomic_energies += OFFSET
    return export_model(model), mace_oracle(model, sample_structures())


def _configs():
    out = [("cpu", "fp64", 1e-8), ("cpu", "fp32", 2e-6)]
    try:
        import turbomace._core as core

        if core.has_metal and core.metal_devices():
            out.append(("metal", "fp32", 2e-6))
    except Exception:
        pass
    return out


@pytest.mark.parametrize("device,precision,tol", _configs())
def test_energy_per_atom_error_is_independent_of_the_offset(case, device, precision, tol):
    prog, o = case
    n = np.bincount(o["batch"])
    out = load(prog, device=device, precision=precision).compute(sample_structures(), node_energy=True)
    assert np.abs((out["energy"] - o["energy"]) / n).max() < tol
    sizes = np.cumsum([0] + list(n))
    sums = [out["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, out["energy"], atol=1e-9 * abs(OFFSET) * n.max())  # per-atom energies keep it


def test_forces_and_stress_do_not_depend_on_the_offset(case):
    prog, o = case
    base = load(export_model(make_model()), precision="fp32").compute(sample_structures())
    out = load(prog, precision="fp32").compute(sample_structures())
    np.testing.assert_allclose(out["forces"], base["forces"], atol=2e-4)
    np.testing.assert_allclose(out["stress"], base["stress"], atol=2e-5)


@pytest.mark.metal
def test_metal_zero_copy_energy_keeps_the_offset(case):
    import turbomace._core as core

    if not (core.has_metal and core.metal_devices() and torch.backends.mps.is_available()):
        pytest.skip("needs a Metal device and torch MPS")
    prog, o = case
    tm = load(prog, device="metal", precision="fp32")
    snd, rcv = o["edge_index"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], o["cell"][o["batch"][snd]])
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(device="mps", dtype=dt)  # noqa: E731
    res = tm.compute_torch(t(o["positions"], torch.float32), t(o["species"], torch.int32), t(o["batch"], torch.int32),
                           t(snd, torch.int32), t(rcv, torch.int32), t(shifts, torch.float32), o["n_systems"],
                           node_energy=True)
    n = np.bincount(o["batch"])
    e = res["energy"].cpu().double().numpy()
    # the float32 output itself has a resolution of ~2.4e-4 eV near |E| ~ 3000 * N: compare to that, not to 1e-6
    assert np.abs(e - o["energy"]).max() < 3 * np.spacing(np.float32(np.abs(o["energy"]).max()))
    ne = res["node_energy"].cpu().double().numpy()
    assert np.abs(ne.sum() - o["energy"].sum()) < 1e-3 * len(ne)
