"""Cross-check the compressed case with an uninstrumented engine and automatic settings."""

import argparse
import json
import os

import numpy as np

from cases import make
import turbomace as tm
from turbomace.neighbors import build_graph


def calculate(model, atoms):
    g, *_ = build_graph([atoms], model.r_max + .015, model.species_of)
    out = model.compute_graph(model.device_graph(g), forces=True, virial=True, node_energy=True)
    assert all(np.isfinite(v).all() for v in out.values())
    return [v.copy() for v in (out["energy"] / len(atoms), out["node_energy"],
                               out["forces"], out["dE_dstrain"] / atoms.get_volume())]


def check(path):
    ref = tm.load(path, device="cuda", precision="fp64", radial="exact")
    trial = tm.load(path, device="cuda", precision="mixed")
    for compressed in (False, True):
        for contact in (False, True):
            a = make("compressed" if compressed else "si4")
            if contact:
                delta = a.positions[1] - a.positions[0]
                a.positions[1] = a.positions[0] + delta * (1.30 / np.linalg.norm(delta))
            reference = calculate(ref, a)
            candidate = calculate(trial, a)
            max_abs = [float(np.max(np.abs(u-v))) for u, v in zip(candidate, reference)]
            rel = [float(np.linalg.norm(u-v) / np.linalg.norm(v)) for u, v in zip(candidate[2:], reference[2:])]
            print(json.dumps(dict(compressed=compressed, contact=contact, max_abs=max_abs, rel=rel,
                                  h16=os.getenv("TM_MX_H16"), tensor=os.getenv("TM_LIN_TC"))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    check(cli.parse_args().model)
