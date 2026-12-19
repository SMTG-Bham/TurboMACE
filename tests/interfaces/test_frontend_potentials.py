"""One rule for which potentials each front end accepts.

A path or a loaded TurboMACE model works everywhere. Front ends that run other potentials (the drivers, path-integral
runs, swap Monte Carlo) take any object with the methods they call; the others (ASE calculator, torch-sim model, i-PI
client) take TurboMACE models only. Anything else raises ``TypeError`` naming the front end, never
``FileNotFoundError`` with the object's repr.

A composite (``SumModel``) seen by the MD and relaxation drivers equals the separate evaluations of its terms at each
final geometry, on the CPU and on CUDA.
"""

import numpy as np
import pytest
from ase import Atoms

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.composition import SumModel
from turbomace.electrostatics import Electrostatics
from turbomace.export.mace_export import export_model
from turbomace.model import as_model, resolve_potential
from turbomace.multi_gpu import MultiGPU

KINDS = ("SumModel", "Electrostatics", "MultiGPU", "object")


@pytest.fixture(scope="module")
def tm():
    return load(export_model(make_model()))


def potential(kind, tm):
    if kind == "SumModel":
        return SumModel(tm, tm)
    if kind == "Electrostatics":
        return Electrostatics("dsf", cutoff=6.0, alpha=0.2)
    if kind == "MultiGPU":
        return object.__new__(MultiGPU)  # a splitter without models: only its type matters here
    return object()


@pytest.mark.parametrize("kind", KINDS)
def test_as_model_rejects_objects_with_a_type_error(tm, kind):
    with pytest.raises(TypeError, match="as_model takes a loaded TurboMACE model or the path of a .tmace file"):
        as_model(potential(kind, tm))


@pytest.mark.parametrize("kind", KINDS)
def test_ase_calculator_takes_turbomace_models_only(tm, kind):
    from turbomace.ase import TurboMACECalculator

    with pytest.raises(TypeError, match="TurboMACECalculator takes .*, not a ") as err:
        TurboMACECalculator(potential(kind, tm))
    if kind != "object":
        assert "MD" in str(err.value) and "Relaxation" in str(err.value)  # says where it runs instead


@pytest.mark.parametrize("kind", KINDS)
def test_torchsim_model_takes_turbomace_models_only(tm, kind):
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    with pytest.raises(TypeError, match="TorchSimModel takes"):
        TorchSimModel(potential(kind, tm))


@pytest.mark.parametrize("kind", KINDS)
def test_ipi_client_takes_turbomace_models_only(tm, kind):
    """Rejected before any socket is opened."""
    from turbomace.ipi import serve

    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    with pytest.raises(TypeError, match="turbomace.ipi.serve takes"):
        serve(potential(kind, tm), atoms, unixsocket="tm-test-not-opened")


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "MultiGPU"])
def test_pimd_needs_the_engine_interface(tm, kind):
    """Path-integral runs call the engine itself, which an Electrostatics term does not have. (A MultiGPU pool is
    accepted: pimd hands it to MultiGPU.pimd, which runs the walkers on its devices.)"""
    from turbomace.pimd import pimd

    with pytest.raises(TypeError, match="pimd takes .*'compute_torch' and 'engine'"):
        pimd(Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]), potential(kind, tm), beads=2, steps=1)


def test_drivers_and_swap_take_composites_and_reject_other_objects(tm):
    from turbomace.md import MD, NVE
    from turbomace.md.swap import SwapMonteCarlo
    from turbomace.relax import Relaxation

    atoms = sample_structures()[0]
    summed = MD(SumModel(tm, tm), ensemble=NVE()).run(atoms.copy(), steps=1, temperature=0)
    single = MD(tm, ensemble=NVE()).run(atoms.copy(), steps=1, temperature=0)
    # the initial energies (the doubled forces then take the trajectories apart)
    assert summed.log["energy"][0] == pytest.approx(2 * single.log["energy"][0], rel=1e-10, abs=1e-10)
    assert SwapMonteCarlo(SumModel(tm, tm)).model is not None
    with pytest.raises(TypeError, match="MD takes .*'compute_torch' or '_batched_evaluator'"):
        MD(object(), ensemble=NVE()).run(atoms.copy(), steps=1, temperature=0)
    with pytest.raises(TypeError, match="Relaxation takes"):
        Relaxation(object()).run(atoms.copy(), steps=1)
    with pytest.raises(TypeError, match="SwapMonteCarlo takes .*'compute'"):
        SwapMonteCarlo(object())


def test_paths_and_models_resolve_everywhere(tm, tmp_path):
    path = tmp_path / "m.tmace"
    tm.program.save(str(path))
    for p in (str(path), path):  # str and os.PathLike
        assert resolve_potential(p, "test").r_max == tm.r_max
    assert resolve_potential(tm, "test") is tm
    duck = SumModel(tm, tm)
    assert resolve_potential(duck, "test", needs=("compute",)) is duck


def _check_sum_in_drivers(device, program):
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, ExpCell, Relaxation

    first, second = (load(program, device=device, radial=radial) for radial in ("exact", "spline"))
    model = SumModel(first, second, first)
    structures = sample_structures()[:2]
    got = model.compute(iter(structures), node_energy=True)
    a, b = (term.compute(structures, node_energy=True) for term in (first, second))
    for key in ("energy", "forces", "stress", "node_energy"):
        np.testing.assert_allclose(got[key], 2*a[key] + b[key], atol=1e-10)
    for run in (MD(model, ensemble=NVE(), timestep=0.2, skin=0.4).run(structures, steps=12),
                Relaxation(model, optimizer=FIRE(), cell=ExpCell()).run(structures, steps=3, fmax=1e-12)):
        for result in run:
            assert not result.failed
            ref = model.compute(result.atoms)
            np.testing.assert_allclose(result.energy, ref["energy"], atol=1e-8)
            np.testing.assert_allclose(result.atoms.get_forces(), ref["forces"], atol=1e-8)
    with pytest.raises(NotImplementedError, match="domains="):
        MD(model, domains="auto")
    from turbomace.domain_decomposition import DomainSystem
    with pytest.raises(NotImplementedError, match="domain decomposition"):
        DomainSystem(model, None, None)


def test_sum_cpu(variant_cases):
    _check_sum_in_drivers("cpu", variant_cases()[0][0])


@pytest.mark.cuda
def test_sum_cuda(variant_cases, cuda_device):
    _check_sum_in_drivers("cuda:0", variant_cases()[0][0])
