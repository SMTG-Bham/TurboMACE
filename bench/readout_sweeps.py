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
loads only the molecules it selects. Use ``--mixed`` to interleave all three, ``--frames`` to cap the rows of
each case, and ``--seed-block`` to vary the number of directions per pass. ``--timed`` evaluates the cost model
including its probes. On CUDA, ``--capture`` records derivative blocks anew for each batch.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _cases(data, batch_sizes, wanted=lambda name: True, mixed=False):
    from ase import Atoms

    out, parts = [], []
    combine = mixed and any(wanted(f"mixed, batch {b}") for b in batch_sizes)
    for mol in ("ethanol", "malonaldehyde", "uracil"):
        if not combine and not any(wanted(f"{mol}, batch {b}") for b in batch_sizes):
            continue
        d = np.load(os.path.join(data, f"rmd17_{mol}_train_01.npz"))
        frames = [Atoms(numbers=d["nuclear_charges"], positions=d["coords"][i]) for i in range(192)]
        parts.append(frames)
        for b in batch_sizes:
            out.append((f"{mol}, batch {b}", frames, dict(batch_size=b)))
    if combine:
        frames = [frame for triple in zip(*parts) for frame in triple][:192]
        for b in batch_sizes:
            out.append((f"mixed, batch {b}", frames, dict(batch_size=b)))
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
    p.add_argument("--mixed", action="store_true", help="also time mixed-size molecular batches")
    p.add_argument("--seed-block", type=int, default=1)
    p.add_argument("--frames", type=int, help="at most this many structures per case")
    p.add_argument("--capture", action="store_true", help="record each batch's derivative block on CUDA")
    p.add_argument("--timed", action="store_true", help="also measure pilot selection and report estimates")
    p.add_argument("--cases", nargs="+", help="substrings selecting cases")
    p.add_argument("--json")
    a = p.parse_args(argv)
    if min(a.repeats, a.seed_block, *a.batch_sizes) < 1 or (a.frames is not None and a.frames < 1):
        p.error("counts must be positive")
    if a.capture and not a.device.startswith("cuda"):
        p.error("--capture requires CUDA")
    import torch

    from bench.suite import _peak_rss_bytes
    from turbomace.program import Program
    from turbomace.readout_fit import readout_features

    program = Program.load(a.model)
    cuda = a.device.startswith("cuda")
    rows = []
    for dt in a.dtype:
        dtype = getattr(torch, dt)
        wanted = (lambda name: not a.cases or any(s in name for s in a.cases))  # noqa: E731
        for name, structures, kw in _cases(a.data, a.batch_sizes, wanted, mixed=a.mixed):
            if not wanted(name):
                continue
            structures = structures[:a.frames]
            kw.update(seed_block=a.seed_block, capture=a.capture)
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
            for way in (("weights", "coordinates", "timed") if a.timed else ("weights", "coordinates")):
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
            rel = float(np.linalg.norm(fw.jac - fc.jac) / max(np.linalg.norm(fw.jac), np.finfo(float).tiny))
            auto = readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                    forces=True, **kw).orientation
            n_max = max(len(s) for s in structures)
            row = dict(case=name, dtype=dt, frames=len(structures), atoms=n_max, weights_s=res["weights"][0],
                       coordinates_s=res["coordinates"][0], weights_peak_mib=res["weights"][1],
                       coordinates_peak_mib=res["coordinates"][1], phi_peak_mib=phi_peak,
                       sweeps_weights=fw.phi.shape[1],
                       sweeps_coordinates=3 * n_max + (6 if kw.get("stress") else 0), max_abs_diff=diff,
                       rel_frobenius_diff=rel, auto=max(auto, key=auto.get))
            row.update(seed_block=a.seed_block, capture=a.capture, frames_per_batch=kw["batch_size"],
                       process_peak_rss_bytes=_peak_rss_bytes(),
                       stress_max_abs_diff=None if fw.sjac is None else float(np.abs(fw.sjac - fc.sjac).max()),
                       weights_record_s=fw.record_seconds, coordinates_record_s=fc.record_seconds)
            if a.timed:
                seconds, peak, ft = res["timed"]
                row.update(timed_s=seconds, timed_peak_mib=peak, timed_record_s=ft.record_seconds,
                           timed_pilots=ft.sweep_timings, timed_directions=ft.orientation,
                           timed_jac_max_abs_diff=float(np.abs(ft.jac - fw.jac).max()),
                           timed_stress_max_abs_diff=None if fw.sjac is None else float(np.abs(ft.sjac - fw.sjac).max()))
            rows.append(row)
            pk = (f", peak {row['weights_peak_mib']:.0f} / {row['coordinates_peak_mib']:.0f} MiB (phi only "
                  f"{phi_peak:.0f})" if cuda else "")
            print(f"{dt} {name}: weights {row['weights_s']:.2f} s ({row['sweeps_weights']} sweeps), coordinates "
                  f"{row['coordinates_s']:.2f} s ({row['sweeps_coordinates']}), x{row['weights_s'] / row['coordinates_s']:.2f}"
                  f"{pk}, max diff {diff:.1e} (rel {rel:.1e}), auto {row['auto']}", flush=True)
            if a.timed:
                print(f"timed {seconds:.3f} s, directions {ft.orientation}, recording {ft.record_seconds:.3f} s",
                      flush=True)
    if not rows:
        p.error("no matching cases")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, torch=torch.__version__, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
