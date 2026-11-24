"""The boilerplate shared by the toy potentials that stand in for a TurboMACE model in the driver tests."""

from types import SimpleNamespace

import numpy as np


class StubModel:
    """Duck-typed TurboMACE stand-in on the CPU in fp64: a no-op ``engine.set_present_elements`` and the atomic numbers
    as species. Subclasses give ``r_max`` and ``compute_torch`` (the signature and outputs of
    :meth:`turbomace.model.TurboMACE.compute_torch`) and call ``super().__init__()``."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"

    def __init__(self):
        self.engine = SimpleNamespace(set_present_elements=lambda els: None)

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)
