"""Gaudi host shift cache, including image shifts of mixed-system batches (#190)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from turbomace.gaudi import GaudiModel


@pytest.mark.parametrize("inference", [False, True])
def test_image_cache_tracks_entire_cell_lookup(inference):
    captured = []
    model = SimpleNamespace(dispersion=None, _shift_cache=None,
                            _compute_arrays=lambda *args: captured.append(args[5]) or {})
    with torch.inference_mode(inference):
        pos = torch.zeros(4, 3)
        sp = torch.zeros(4, dtype=torch.int32)
        systems = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        snd, rcv = torch.tensor([0]), torch.tensor([1])
        images = torch.tensor([[0, 0, 1]], dtype=torch.int32)
        cells = torch.stack((torch.eye(3), 2 * torch.eye(3)))

        def check(z):
            GaudiModel.compute_torch(model, pos, sp, systems, snd, rcv, images, 2, cells=cells)
            np.testing.assert_array_equal(captured[-1], [[0., 0., z]])

        check(1.)
        check(1.)
        assert captured[0] is captured[1]
        snd[0], rcv[0] = 2, 3
        check(2.)
        systems[:] = torch.tensor([1, 1, 0, 0])
        check(1.)
        cells[0, 2, 2] = 3.
        check(3.)
        images[0, 2] = -1
        check(-3.)
        np.testing.assert_array_equal(captured[0], [[0., 0., 1.]])


def test_mutable_cartesian_shifts_have_no_version():
    captured = []
    model = SimpleNamespace(dispersion=None, _shift_cache=None,
                            _compute_arrays=lambda *args: captured.append(args[5]) or {})
    shifts = np.zeros((1, 3))
    for z in (1., 1., 2.):
        shifts[0, 2] = z
        GaudiModel.compute_torch(model, np.zeros((2, 3)), [0, 0], [0, 0], [0], [1], shifts, 1)
        np.testing.assert_array_equal(captured[-1], [[0., 0., z]])
    assert captured[0] is captured[1]
    np.testing.assert_array_equal(captured[0], [[0., 0., 1.]])
