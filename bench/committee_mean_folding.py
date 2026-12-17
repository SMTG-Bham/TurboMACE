"""Time the compiled OMAT committee mean with CPU linear folding enabled and disabled."""
import argparse
import os
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", metavar="MODEL.tmace")
args = parser.parse_args()

import numpy as np
from ase.build import bulk
from turbomace import Program, load
from turbomace.committee import mean_program
from turbomace.neighbors import build_graph

base = Program.load(args.model)
energy = next(op for op in base.ops if op.op == "energy")
readout = next(op for op in base.ops if op.output in energy.inputs and op.op == "linear")
name = readout.params["w0"]
programs = [Program(dict(base.meta), base.ops, {**base.tensors, name: base.tensors[name] * scale})
            for scale in (0.93, 1.02, 1.11)]
merged = mean_program(programs)
atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
atoms.rattle(0.04, seed=791)
for fold in ("0", "1"):
    os.environ["TM_LIN_FOLD"] = fold
    members = [load(p, device="cpu", precision="fp64") for p in programs]
    mean = load(merged, device="cpu", precision="fp64")
    graph, cells, pbc = build_graph([atoms], mean.r_max, mean.species_of)

    def evaluate(model):
        return model.compute_graph(graph, cells=cells, pbc=pbc, forces=True, virial=True, node_energy=True)

    def sequential():
        outs = [evaluate(model) for model in members]
        return {k: np.mean([o[k] for o in outs], axis=0) for k in ("energy", "forces", "dE_dstrain", "node_energy")}

    runs = [sequential, lambda: evaluate(mean)]
    ref, actual = [f() for f in runs]
    for key in ref:
        np.testing.assert_allclose(ref[key], actual[key], rtol=0, atol=1e-10)
    times = [[], []]
    for i in range(10):
        for idx in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = perf_counter()
            runs[idx]()
            times[idx].append(perf_counter() - start)
    seq, one = np.median(times, axis=1)
    print(f"fold={fold} sequential_ms={1000*seq:.3f} merged_ms={1000*one:.3f} speedup={seq/one:.2f}", flush=True)
