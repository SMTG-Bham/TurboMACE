"""CUDA regression checks prompted by the fixes in Symmetrix-XL 0.2.0 (#557): determinism of density-normalised
models with and without tiling, skin pairs past the cutoff, frames without edges in fp32, and a cell change inside
the neighbour-reuse window."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda


def _model(name, precision, **kw):
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision, **kw)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_density_model_is_deterministic_with_and_without_tiles(precision):
    """Density-normalised blocks (MPA-0/OMAT-0 style): forces, virial and per-atom energies are the same bits run to
    run, untiled and tiled, and tiled agree with untiled to rounding."""
    skip_unless_cuda()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    tm = _model("density", precision)
    g, _, _ = build_graph(sample_structures() * 4, tm.r_max, tm.species_of)
    tol = 1e-11 if precision == "fp64" else 2e-5
    ref = None
    for rows in (0, 9, 40):
        tm.engine.tile_rows = rows
        runs = [tm.compute_graph(g, node_energy=True) for _ in range(4)]
        for r in runs[1:]:
            for k in ("energy", "forces", "dE_dstrain", "node_energy"):
                assert np.array_equal(r[k], runs[0][k]), (rows, k)
        if ref is None:
            ref = runs[0]
        for k in ("energy", "forces", "dE_dstrain", "node_energy"):
            scale = max(1.0, float(np.abs(ref[k]).max()))
            np.testing.assert_allclose(runs[0][k], ref[k], rtol=0, atol=tol * scale, err_msg=f"{rows} {k}")


@pytest.mark.parametrize("name", ["nonlinear", "att", "density"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_skin_pairs_past_the_cutoff_contribute_nothing(name, precision):
    """A list that also holds the pairs between ``r_max`` and ``r_max + skin`` (as the Verlet lists of the drivers,
    torch-sim and LAMMPS keep them) gives the results of the list cut at ``r_max``."""
    skip_unless_cuda()
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

    tm = _model(name, precision)
    ats = sample_structures()
    cut, _, _ = build_graph(ats, tm.r_max, tm.species_of)
    skin, _, _ = build_graph(ats, tm.r_max + 1.0, tm.species_of)
    assert len(skin.sender) > len(cut.sender)
    a, b = tm.compute_graph(cut), tm.compute_graph(skin)
    tol = 1e-11 if precision == "fp64" else 2e-5
    for k in ("energy", "forces", "dE_dstrain"):
        scale = max(1.0, float(np.abs(a[k]).max()))
        np.testing.assert_allclose(b[k], a[k], rtol=0, atol=tol * scale, err_msg=k)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["spline", "exact"])
def test_frames_without_edges(precision, radial):
    """An all-isolated frame and a single atom, alone and beside a structure with edges: the sum of the atoms' E0,
    zero forces and stress, as on the CPU."""
    skip_unless_cuda()
    from support.helpers import sample_structures

    tm = _model("residual", precision, radial=radial)
    far = Atoms("HCO", positions=[[0, 0, 0], [10, 0, 0], [0, 10, 0]], cell=np.eye(3) * 40, pbc=True)
    single = Atoms("C", positions=[[1, 2, 3]])
    e0 = {z: float(tm.compute(Atoms(numbers=[z]))["energy"]) for z in (1, 6, 8)}
    for batch in ([far], [far, sample_structures()[0], single]):
        res = tm.compute(batch)
        assert res["energy"][0] == pytest.approx(e0[1] + e0[6] + e0[8], abs=1e-6)
        assert not res["forces"][:3].any() and not res["stress"][0].any()
    alone = tm.compute(single)
    assert float(alone["energy"]) == pytest.approx(e0[6], abs=1e-12) and not alone["forces"].any()


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cell_change_inside_the_reuse_window(precision):
    """The ASE calculator's CUDA skin path (device lists) keeps its list while atoms move within the skin; a cell
    change inside that window (a barostat or a variable-cell relaxation step) gives the result of a fresh
    calculator, whether the list is reused or rebuilt."""
    skip_unless_cuda()
    from turbomace.ase import TurboMACECalculator

    tm = _model("residual", precision)
    at = bulk("C", "diamond", a=3.6) * (3, 3, 3)
    at.numbers[::5] = 8
    at.rattle(0.03, seed=3)
    calc = TurboMACECalculator(tm, skin=1.0)
    at.calc = calc
    at.get_potential_energy()
    tol = 1e-9 if precision == "fp64" else 5e-5
    for strain in (1.002, 0.997, 1.03):
        at.set_cell(at.cell.array * strain, scale_atoms=True)
        e, f, s = at.get_potential_energy(), at.get_forces(), at.get_stress()
        fresh = at.copy()
        fresh.calc = TurboMACECalculator(tm, skin=0)
        assert abs(e - fresh.get_potential_energy()) < tol * len(at)
        np.testing.assert_allclose(f, fresh.get_forces(), rtol=0, atol=tol * 10)
        np.testing.assert_allclose(s, fresh.get_stress(), rtol=0, atol=tol)
