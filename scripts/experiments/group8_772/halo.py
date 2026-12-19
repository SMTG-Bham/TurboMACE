"""One domain with explicit periodic images and device-copy halo exchange.

Include the repository's tests directory in PYTHONPATH for the halo fixtures.
"""

import argparse
import json
import os
import resource
import time

import numpy as np
from ase.build import bulk

from backends.cuda.test_cuda_halo import _run
from support.halo_helpers import _graphs
import turbomace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--calls", type=int, default=40)
    args = parser.parse_args()
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(0.02, seed=0)
    model = turbomace.load(args.model, device="cuda", precision="fp32")
    whole, dom = _graphs(atoms, model.r_max, model.species_of)
    ref, _ = _run(model, whole, turbomace.next_graph_version())
    n = len(atoms)
    for rows in (0, 128):
        model.engine.tile_rows = rows
        samples = []
        for i in range(30 + args.calls):
            start = time.perf_counter_ns()
            out, calls = _run(model, dom, turbomace.next_graph_version(), halo=True)
            samples.append((time.perf_counter_ns() - start) / 1e6)
            assert {kind for kind, width in calls} == {0, 1}
            if i == 0:
                first = out
            else:
                for key in out:
                    np.testing.assert_array_equal(out[key], first[key])
        mem = model.engine.memory_report()
        assert not mem.get("group8_records")
        force = first["forces"][:n].copy()
        np.add.at(force, dom["owner"], first["forces"][n:])
        own = dict(energy=first["node_energy"][:n].sum(), forces=force,
                   node_energy=first["node_energy"][:n], dE_dstrain=first["dE_dstrain"])
        errors = {}
        for key, result in own.items():
            scale = max(1., np.abs(ref[key]).max())
            errors[key] = float(np.abs(result - ref[key]).max())
            assert errors[key] <= 2e-5 * scale, (key, errors[key])
        ms = float(np.median(samples[30:]))
        print(json.dumps(dict(model=os.path.basename(args.model), owned=n, total=dom["N"],
                              tile_rows=rows, edges=len(dom["sender"]), ms=ms, atom_steps_s=round(1000*n/ms),
                              device_bytes=mem["device_used"], peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              errors=errors)), flush=True)


if __name__ == "__main__":
    main()
