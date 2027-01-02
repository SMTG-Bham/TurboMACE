"""The lifetime of a long-range domain reduction ends when its halo is cleared."""
import gc
import weakref

import numpy as np
import pytest

from support.devices import skip_unless_metal
from support.synthetic_polar import make_synthetic_polar_program, synthetic_polar_structures
from turbomace import load


class _Rank:
    """Like DomainSystem, the owner of the bound callback also holds the model."""

    def __init__(self, model):
        self.model = model
        self.calls = 0

    def reduce(self, ptr, count):
        self.calls += 1  # one rank, no ghosts


@pytest.mark.parametrize("device,precision", [
    ("cpu", "fp64"), ("cpu", "fp32"), pytest.param("metal", "fp32", marks=pytest.mark.metal),
])
def test_clear_halo_drops_long_range_callback(device, precision):
    if device == "metal":
        skip_unless_metal()
    model = load(make_synthetic_polar_program(), device=device, radial="exact", precision=precision)
    crystal = synthetic_polar_structures()[-1]
    crystal.info["external_field"] = [0., 0., 0.]
    rows = np.empty(0, dtype=np.int32)
    engine = model.engine

    def install():
        engine.set_halo([0, 0], rows, [0, 0], rows, 0, lambda *args: None)

    for _ in range(2):
        rank = _Rank(model)
        owner = weakref.ref(rank)
        install()
        try:
            engine.set_halo_allreduce(rank.reduce, True)
            model.compute([crystal])
            assert rank.calls > 0
        finally:
            engine.clear_halo()
        del rank
        gc.collect()
        assert owner() is None

        # A later communicator must supply its own reduction, even on a cached graph.
        install()
        try:
            with pytest.raises((ValueError, RuntimeError), match="set_halo_allreduce"):
                model.compute([crystal])
        finally:
            engine.clear_halo()
