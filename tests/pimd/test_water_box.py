"""Seeded oxygen placement must finish before the water examples can start MD."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.pimd import _common


def test_preserve_unblocked_water_start():
    # Last oxygen of the previous rejection sampler with seed 0 and four waters.
    box = _common._place_water(4, seed=0, attempts=1)
    np.testing.assert_allclose(box.positions[-3], [3.4909215297721876, 3.8887689510266856, 3.9382523701390233],
                               atol=1.e-13, rtol=0.)
    assert box.get_chemical_symbols() == ["O", "H", "H"] * 4


def test_rare_but_possible_third_site_keeps_original_draw():
    # Seed 0 has a valid third site after 1,222,275 rejections.
    box = _common._place_water(3, seed=0, attempts=1)
    np.testing.assert_allclose(box.positions[-3], [0.610757103696857, 2.5356906588189263, 0.1821546700518466],
                               atol=1.e-13, rtol=0.)


def test_impossible_third_site_restarts_deterministically():
    # At seed 52 the first two oxygen sites put the entire torus within 2.583 Å
    # of either site. No third oxygen can pass the 2.6 Å exclusion (#1173).
    box = _common._place_water(3, seed=52)
    np.testing.assert_array_equal(box.positions, _common._place_water(3, seed=52).positions)
    np.testing.assert_allclose(box.cell.lengths(), 4.477172108869916)
    assert box.pbc.all() and len(box) == 9
    assert np.min(box[::3].get_all_distances(mic=True)[np.triu_indices(3, 1)]) >= 2.6


def test_exhausted_packing_reports_parameters():
    with pytest.raises(RuntimeError, match="3 waters.*seed 52"):
        _common._place_water(3, seed=52, attempts=1)
    with pytest.raises(ValueError, match="positive"):
        _common._place_water(0, seed=1)


@pytest.mark.parametrize("failed,steps", [(True, 8), (False, 7), (False, 8)])
def test_water_box_requires_finished_equilibration(monkeypatch, failed, steps):
    result = SimpleNamespace(failed=failed, steps=steps, atoms=object())
    md = SimpleNamespace(run=lambda *a, **kw: [result])
    monkeypatch.setattr("turbomace.md.MD", lambda *a, **kw: md)
    if failed or steps != 8:
        with pytest.raises(RuntimeError, match="equilibration.*seed 3"):
            _common.water_box(None, 4, seed=3, equilibration=8)
    else:
        assert _common.water_box(None, 4, seed=3, equilibration=8) is result.atoms
