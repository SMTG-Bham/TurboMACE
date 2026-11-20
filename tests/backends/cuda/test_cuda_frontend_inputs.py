"""CUDA runs of the #355 frontend fixes: charge/spin through every driver (defect 1) and torch-sim's external field
(defect 4).

The CPU tests (``tests/interfaces/test_embedding_frontends.py``, ``tests/interfaces/test_torchsim.py``) cover the
same contracts on the host; these repeat them with the model and the drivers' state on the GPU, where MD,
relaxation and PIMD build engine-owned graphs and ``torch_op`` takes device tensors. Each frontend must match
``compute(atoms)`` on the same CUDA model, and the requested inputs must matter (the neutral singlet, or the zero
field, is clearly different).
"""

import numpy as np
import pytest
import torch

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export import export_model
from turbomace.md import MD, NVE
from turbomace.neighbors import build_graph
from turbomace.pimd import pimd
from turbomace.relax import NoCell, Relaxation
from turbomace.torch_op import energy

pytestmark = pytest.mark.cuda

# Same engine and inputs, different graph builds (host lists for compute, engine-owned graphs for the drivers):
# summation order differs, so fp64 agrees to rounding and fp32 to its own precision. The charge/spin effect itself
# is ~0.1-1 eV.
TOL = {"fp64": (1e-9, 1e-8), "fp32": (2e-5, 5e-4)}  # energy per atom (eV), force component (eV/A)
CHARGE_SPIN = [(1.0, 3.0), (-2.0, 2.0), (3.0, 1.0), (0.0, 4.0)]


@pytest.fixture(scope="module")
def exported():
    return export_model(make_model(embedding=True))


@pytest.fixture(scope="module", params=[("fp64", "exact"), ("fp32", "exact"), ("fp32", "spline")],
                ids=lambda p: "-".join(p))
def cuda_model(cuda_device, exported, request):
    precision, radial = request.param
    return load(exported, device="cuda", precision=precision, radial=radial)


def _tol(model):
    return TOL[model.precision]


def _neutral(a):
    b = a.copy()
    b.info.update(total_charge=0.0, total_spin=1.0)
    return b


def _check(model, atoms, energy_, forces):
    e_tol, f_tol = _tol(model)
    ref = model.compute(atoms)
    assert abs(energy_ - ref["energy"]) <= e_tol * len(atoms)
    np.testing.assert_allclose(forces, ref["forces"], atol=f_tol, rtol=0)
    assert abs(model.compute(_neutral(atoms))["energy"] - ref["energy"]) > 1e-3


def _charged():
    base = sample_structures()
    out = []
    for i, (q, s) in enumerate(CHARGE_SPIN):
        a = base[i % len(base)].copy()
        a.info.update(total_charge=q, total_spin=s)
        out.append(a)
    return out


def test_cuda_compute_matches_cpu_with_charge_and_spin(cuda_device, exported):
    cpu = load(exported, radial="exact")
    gpu = load(exported, device="cuda", radial="exact")
    for a in _charged():
        r_cpu, r_gpu = cpu.compute(a), gpu.compute(a)
        assert abs(r_gpu["energy"] - r_cpu["energy"]) <= 1e-9 * len(a)
        np.testing.assert_allclose(r_gpu["forces"], r_cpu["forces"], atol=1e-8, rtol=0)


def test_cuda_issue_reproduction_every_frontend(cuda_model):
    a = sample_structures()[2]
    a.info.update(total_charge=1.0, total_spin=3.0)
    md = MD(cuda_model, ensemble=NVE()).run(a, steps=0, temperature=0)
    rx = Relaxation(cuda_model, cell=NoCell()).run(a, steps=1, fmax=1e6)
    for res in (md, rx):
        assert not res.failed
        _check(cuda_model, a, res.energy, res.atoms.get_forces())
    pi = pimd(a, cuda_model, beads=1, steps=0, init="classical")
    e_tol, _ = _tol(cuda_model)
    assert abs(float(np.asarray(pi.log["potential"])[0]) - cuda_model.compute(a)["energy"]) <= e_tol * len(a)


def test_cuda_md_batches_and_relaxation_refills_keep_features(cuda_model):
    structures = _charged()
    results, stats = MD(cuda_model, ensemble=NVE(), max_systems=2).run(structures, steps=0, temperature=0,
                                                                       return_stats=True)
    assert stats.batches == 2
    for a, res in zip(structures, results):
        assert not res.failed
        _check(cuda_model, a, res.energy, res.atoms.get_forces())
    results, stats = Relaxation(cuda_model, cell=NoCell(), max_systems=2, refill="eager").run(
        structures, steps=3, fmax=1e6, return_stats=True)
    assert stats.refills >= 1
    for a, res in zip(structures, results):
        assert not res.failed
        final = res.atoms.copy()
        final.info.update(total_charge=a.info["total_charge"], total_spin=a.info["total_spin"])
        _check(cuda_model, final, res.energy, res.atoms.get_forces())


@pytest.mark.parametrize("max_atoms", [None, 16])
def test_cuda_pimd_bead_expansion_keeps_each_walkers_features(cuda_model, max_atoms):
    structures = [a for a in _charged() if a.pbc.all() or not a.pbc.any()]
    res = pimd(structures, cuda_model, beads=3, steps=0, init="classical", max_atoms=max_atoms)
    results = res if isinstance(res, list) else [res]
    assert len(results) == len(structures) > 1
    e_tol, _ = _tol(cuda_model)
    for a, r in zip(structures, results):
        assert abs(float(np.asarray(r.log["potential"])[0]) - cuda_model.compute(a)["energy"]) <= e_tol * len(a)


@pytest.mark.parametrize("how", ["features", "metadata"])
def test_cuda_torch_op_energy_takes_charge_and_spin(cuda_model, how):
    a = sample_structures()[2]
    a.info.update(total_charge=1.0, total_spin=3.0)
    ref = cuda_model.compute(a)
    g, _, _ = build_graph([a], cuda_model.r_max, cuda_model.species_of)
    dev = torch.device(cuda_model.device)
    t = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    args = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    if how == "features":
        kw = {"features": {"total_charge": np.array([1.0]), "total_spin": np.array([3.0])}}
    else:
        kw = {"total_charges": torch.tensor([1.0], dtype=torch.float64, device=dev), "total_spins": [3.0]}
    e = energy(cuda_model, pos, *args, **kw)
    (grad,) = torch.autograd.grad(e.sum(), pos)
    e_tol, f_tol = _tol(cuda_model)
    assert abs(float(e[0]) - ref["energy"]) <= e_tol * len(a)
    np.testing.assert_allclose(-grad.cpu().numpy(), ref["forces"], atol=f_tol, rtol=0)


@pytest.fixture(scope="module")
def cuda_polar_model(cuda_device):
    from turbomace._testing import make_polar_model

    try:
        torch.set_default_dtype(torch.float64)
        program = export_model(make_polar_model(num_interactions=1, recursion_steps=1))
    except ImportError as exc:  # graph_longrange / PolarMACE are optional
        pytest.skip(f"polar model unavailable ({exc})")
    return load(program, device="cuda", radial="exact")


def test_cuda_torchsim_polar_external_field_matches_direct_evaluation(cuda_polar_model):
    torch_sim = pytest.importorskip("torch_sim")
    from ase import Atoms

    from turbomace.torchsim import TorchSimModel

    def water(field):
        a = Atoms("OH2", positions=[[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]], cell=[12] * 3, pbc=False)
        a.info.update(total_charge=0., total_spin=1., external_field=list(field))
        return a

    fields = [[.1, .05, 0.], [0., 0., .2]]
    atoms = [water(f) for f in fields]
    direct = [cuda_polar_model.compute(a) for a in atoms]
    zero = cuda_polar_model.compute(water([0., 0., 0.]))
    assert abs(direct[0]["energy"] - zero["energy"]) > 1e-4  # the field matters for this case
    dev = torch.device(cuda_polar_model.device)
    state = torch_sim.io.atoms_to_state(atoms, device=dev, dtype=torch.float64)
    state.spin = torch.ones(len(atoms), dtype=torch.float64, device=dev)
    state.external_field = torch.as_tensor(fields, dtype=torch.float64, device=dev)
    out = TorchSimModel(cuda_polar_model)(state)
    np.testing.assert_allclose(out["energy"].cpu().numpy(), [d["energy"] for d in direct], rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["forces"].cpu().numpy(), np.concatenate([d["forces"] for d in direct]),
                               rtol=0, atol=1e-8)
