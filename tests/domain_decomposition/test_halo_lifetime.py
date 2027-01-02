"""The lifetime of a long-range domain reduction ends when its halo is cleared."""
import gc
import weakref

import numpy as np
import pytest

from support.synthetic_polar import make_synthetic_polar_program, synthetic_polar_structures
from turbomace import load


class _Rank:
    """Like DomainSystem, the owner of the bound callback also holds the model."""

    def __init__(self, model, fail):
        self.model = model
        self.fail = fail
        self.calls = 0

    def reduce(self, ptr, count):
        self.calls += 1  # one rank, no ghosts
        if self.fail:
            raise RuntimeError("failed reduction")


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_clear_halo_drops_long_range_callback(precision):
    model = load(make_synthetic_polar_program(), device="cpu", radial="exact", precision=precision)
    crystal = synthetic_polar_structures()[-1]
    crystal.info["external_field"] = [0., 0., 0.]
    rows = np.empty(0, dtype=np.int32)
    engine = model.engine

    def install():
        engine.set_halo([0, 0], rows, [0, 0], rows, 0, lambda *args: None)

    for fail in (False, True, False):
        rank = _Rank(model, fail)
        owner = weakref.ref(rank)
        install()
        try:
            engine.set_halo_allreduce(rank.reduce, True)
            if fail:
                with pytest.raises(RuntimeError, match="failed reduction"):
                    model.compute([crystal])
            else:
                model.compute([crystal])
            assert rank.calls > 0
        finally:
            engine.clear_halo()
        del rank
        gc.collect()
        assert owner() is None

        # A later communicator must supply its own reduction.
        install()
        try:
            with pytest.raises((ValueError, RuntimeError), match="set_halo_allreduce"):
                model.compute([crystal])
        finally:
            engine.clear_halo()
