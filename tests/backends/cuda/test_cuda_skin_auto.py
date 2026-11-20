"""``skin="auto"`` on a CUDA model (#118): small runs take a 1.0 A skin, and the result is that of the same skin given
as a number."""

import numpy as np
import pytest
from ase.build import bulk

import turbomace._core as core

HAS_GPU = False
try:
    import torch

    HAS_GPU = bool(core.has_cuda and torch.cuda.is_available())
except ImportError:  # pragma: no cover
    pass

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not HAS_GPU, reason="needs a CUDA build and device")]


@pytest.fixture(scope="module")
def model():
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(seed=3)), device="cuda", precision="fp32")


def _cell():
    a = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    a.set_atomic_numbers(np.random.default_rng(0).choice([1, 6, 8], size=len(a)))
    a.rattle(0.05, seed=1)
    return a


def test_md_and_relax_take_the_small_call_skin(model):
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    runs = {}
    for skin in ("auto", 1.0, 0.5):
        res, stats = MD._run_with_options([_cell()], model, steps=20, temperature=300.0, skin=skin, seed=4,
                                          return_stats=True)
        runs[skin] = (res[0], stats)
    assert runs["auto"][1].skin == 1.0 and runs[0.5][1].skin == 0.5
    # "auto" is the 1.0 A run, bit for bit
    np.testing.assert_array_equal(runs["auto"][0].atoms.positions, runs[1.0][0].atoms.positions)
    assert runs["auto"][0].energy == runs[1.0][0].energy
    # and the 0.5 A run differs only by the order of the sums
    np.testing.assert_allclose(runs["auto"][0].atoms.positions, runs[0.5][0].atoms.positions, atol=1e-3)
    _, stats = Relaxation._run_with_options([_cell()], model, steps=5, return_stats=True)
    assert stats.skin == 1.0
    _, stats = Relaxation._run_with_options([_cell()], model, steps=5, skin=0.25, return_stats=True)
    assert stats.skin == 0.25


def test_ase_calculator_takes_the_small_call_skin(model):
    from turbomace.ase import TurboMACECalculator

    auto, wide, narrow = (TurboMACECalculator(model), TurboMACECalculator(model, skin=1.0),
                          TurboMACECalculator(model, skin=0.5))
    atoms = _cell()
    for calc in (auto, wide, narrow):
        calc.calculate(atoms, ["energy", "forces"])
    assert auto.neighbors.skin == 1.0 and narrow.neighbors.skin == 0.5
    assert auto.results["energy"] == wide.results["energy"]
    np.testing.assert_array_equal(auto.results["forces"], wide.results["forces"])
    np.testing.assert_allclose(auto.results["forces"], narrow.results["forces"], atol=1e-4)
