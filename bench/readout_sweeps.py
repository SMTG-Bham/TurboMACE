"""Readout force features by weight sweeps against coordinate sweeps (#804).

``python -m bench.readout_sweeps MODEL.tmace DATA_DIR [--device cuda] [--dtype float64 float32]``

``turbomace.readout_fit.readout_features`` with ``orientation="weights"`` (one double-backward pass per readout
weight, 144 for MACE-OMAT-0) and ``"coordinates"`` (one per atom coordinate, seeded in every structure of a batch at
once: 3 n). Cases: the first 192 frames of rMD17 split 01 ethanol (9 atoms), malonaldehyde (9) and uracil (12) in
batches of 32 and 8 (``DATA_DIR`` as for ``bench.readout_ridge``), and 16 rattled 135-atom SrTiO3 supercells with
stress (411 coordinate sweeps against 144: the weight orientation's case). Reports the median wall time of
``--repeats`` runs after a warm-up, the CUDA peak, the largest difference between the two orientations' designs, and
which one ``"auto"`` takes. On CUDA it also reports the peak of ``forces=False`` (energies and ``phi`` from one
backward pass, no derivative graph kept), so the difference is what keeping the graph for ``J`` costs. ``--cases``
loads only the molecules it selects.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _cases(data, batch_sizes, wanted=lambda name: True):
    from ase import Atoms

    out = []
    for mol in ("ethanol", "malonaldehyde", "uracil"):
        if not any(wanted(f"{mol}, batch {b}") for b in batch_sizes):
            continue
        d = np.load(os.path.join(data, f"rmd17_{mol}_train_01.npz"))
        frames = [Atoms(numbers=d["nuclear_charges"], positions=d["coords"][i]) for i in range(192)]
        for b in batch_sizes:
            out.append((f"{mol}, batch {b}", frames, dict(batch_size=b)))
    a = 3.905
    sto = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                cell=[a, a, a], pbc=True) * (3, 3, 3)
    cells = []
    for k in range(16):
        c = sto.copy()
        c.rattle(0.05, seed=k)
        cells.append(c)
    out.append(("SrTiO3 135 atoms, stress, batch 8", cells, dict(batch_size=8, stress=True)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", nargs="+", default=["float64"])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 8])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cases", nargs="+", help="substrings selecting cases")
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch

    from turbomace.program import Program
    from turbomace.readout_fit import readout_features

    program = Program.load(a.model)
    cuda = a.device.startswith("cuda")
    rows = []
    for dt in a.dtype:
        dtype = getattr(torch, dt)
        wanted = (lambda name: not a.cases or any(s in name for s in a.cases))  # noqa: E731
        for name, structures, kw in _cases(a.data, a.batch_sizes, wanted):
            if not wanted(name):
                continue
            res = {}
            phi_peak = None
            if cuda:  # energies and phi only: no derivative graph is kept
                readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                 forces=False, batch_size=kw["batch_size"])  # warm-up
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                readout_features(program, structures, dtype=dtype, device=a.device, forces=False,
                                 batch_size=kw["batch_size"])
                torch.cuda.synchronize()
                phi_peak = torch.cuda.max_memory_allocated() / 2 ** 20
            for way in ("weights", "coordinates"):
                readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                 orientation=way, **kw)  # warm-up
                times = []
                for _ in range(a.repeats):
                    if cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    f = readout_features(program, structures, dtype=dtype, device=a.device, orientation=way, **kw)
                    if cuda:
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                peak = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None
                res[way] = (float(np.median(times)), peak, f)
            fw, fc = res["weights"][2], res["coordinates"][2]
            diff = float(np.abs(fw.jac - fc.jac).max())
            rel = float(np.linalg.norm(fw.jac - fc.jac) / np.linalg.norm(fw.jac))
            auto = readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                    forces=True, **kw).orientation
            n_max = max(len(s) for s in structures)
            row = dict(case=name, dtype=dt, frames=len(structures), atoms=n_max, weights_s=res["weights"][0],
                       coordinates_s=res["coordinates"][0], weights_peak_mib=res["weights"][1],
                       coordinates_peak_mib=res["coordinates"][1], phi_peak_mib=phi_peak,
                       sweeps_weights=fw.phi.shape[1],
                       sweeps_coordinates=3 * n_max + (6 if kw.get("stress") else 0), max_abs_diff=diff,
                       rel_frobenius_diff=rel, auto=max(auto, key=auto.get))
            rows.append(row)
            pk = (f", peak {row['weights_peak_mib']:.0f} / {row['coordinates_peak_mib']:.0f} MiB (phi only "
                  f"{phi_peak:.0f})" if cuda else "")
            print(f"{dt} {name}: weights {row['weights_s']:.2f} s ({row['sweeps_weights']} sweeps), coordinates "
                  f"{row['coordinates_s']:.2f} s ({row['sweeps_coordinates']}), x{row['weights_s'] / row['coordinates_s']:.2f}"
                  f"{pk}, max diff {diff:.1e} (rel {rel:.1e}), auto {row['auto']}", flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, torch=torch.__version__, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
