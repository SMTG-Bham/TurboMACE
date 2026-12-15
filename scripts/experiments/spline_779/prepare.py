"""Profile startup separately from throughput, without a dump of the coefficient arrays."""

import argparse
import os

import numpy as np
from cases import make
import turbomace as tm
from turbomace.neighbors import build_graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    assert os.getenv("TM_PROFILE") == os.getenv("TM_TEST_PACK_INSPECT") == "1"
    assert not os.getenv("TM_TEST_PACK_DUMP")
    for name in args.cases:
        print("PROFILE", name, flush=True)
        a = make(name)
        model = tm.load(args.model, precision="fp32", device="cuda")
        graph, *_ = build_graph([a], model.r_max + .015, model.species_of)
        dg = model.device_graph(graph, repeated=False)
        for x in a.positions + np.random.default_rng(83).uniform(-.003, .003, (62, len(a), 3)):
            dg.positions = x
            result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
            assert np.isfinite(result["forces"]).all()
        del model, dg
