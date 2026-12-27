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
        with np.load(os.path.join(data, f"rmd17_{mol}_train_01.npz")) as d:
            numbers, xyz = d["nuclear_charges"], d["coords"][:192]
        frames = [Atoms(numbers=numbers, positions=x) for x in xyz]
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


def _compare(reference, trial, stress):
    """Check every timed design against the first weight sweep, including captured replays."""
    result = {}
    for name in ("phi", "jac", "sjac") if stress else ("phi", "jac"):
        x, y = getattr(reference, name), getattr(trial, name)
        if x is None or y is None or x.shape != y.shape or not y.size or not np.isfinite(y).all():
            raise RuntimeError(f"missing, invalid or non-finite {name} in readout sweep")
        delta = y - x
        result[f"{name}_max_abs"] = float(np.abs(delta).max())
        if name == "jac":
            scale = max(np.linalg.norm(x), np.finfo(float).tiny)
            result["jac_rel_frobenius"] = float(np.linalg.norm(delta) / scale)
    return result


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
            res, samples = {}, {}
            reference = None
            phi_peak = None
            if cuda:  # energies and phi only: no derivative graph is kept
                readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                 forces=False, batch_size=kw["batch_size"])  # warm-up
                torch.cuda.synchronize(a.device)
                torch.cuda.reset_peak_memory_stats(a.device)
                readout_features(program, structures, dtype=dtype, device=a.device, forces=False,
                                 batch_size=kw["batch_size"])
                torch.cuda.synchronize(a.device)
                phi_peak = torch.cuda.max_memory_allocated(a.device) / 2 ** 20
            for way in (("weights", "coordinates", "timed") if a.timed else ("weights", "coordinates")):
                readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                 orientation=way, **kw)  # warm-up
                samples[way] = []
                for _ in range(a.repeats):
                    if cuda:
                        torch.cuda.synchronize(a.device)
                        torch.cuda.reset_peak_memory_stats(a.device)
                    t0 = time.perf_counter()
                    f = readout_features(program, structures, dtype=dtype, device=a.device, orientation=way, **kw)
                    if cuda:
                        torch.cuda.synchronize(a.device)
                    elapsed = time.perf_counter() - t0
                    peak = torch.cuda.max_memory_allocated(a.device) / 2 ** 20 if cuda else None
                    if reference is None:
                        reference = f
                    samples[way].append(dict(seconds=elapsed, peak_mib=peak, record_s=f.record_seconds,
                                             directions=f.orientation, pilots=f.sweep_timings,
                                             **_compare(reference, f, kw.get("stress", False))))
                peak = max(s["peak_mib"] for s in samples[way]) if cuda else None
                res[way] = (float(np.median([s["seconds"] for s in samples[way]])), peak, f)

            def worst(way, metric):
                return max(s[metric] for s in samples[way])

            def recording(way):
                return float(np.median([s["record_s"] for s in samples[way]]))

            fw = res["weights"][2]
            diff = worst("coordinates", "jac_max_abs")
            rel = worst("coordinates", "jac_rel_frobenius")
            auto = readout_features(program, structures[:kw["batch_size"]], dtype=dtype, device=a.device,
                                    forces=True, **kw).orientation
            n_max = max(len(s) for s in structures)
            row = dict(case=name, dtype=dt, frames=len(structures), atoms=n_max, weights_s=res["weights"][0],
                       coordinates_s=res["coordinates"][0], weights_peak_mib=res["weights"][1],
                       coordinates_peak_mib=res["coordinates"][1], phi_peak_mib=phi_peak,
                       sweeps_weights=fw.phi.shape[1],
                       sweeps_coordinates=3 * n_max + (6 if kw.get("stress") else 0), max_abs_diff=diff,
                       rel_frobenius_diff=rel, auto=max(auto, key=auto.get))
            row.update(seed_block=a.seed_block, capture=a.capture, frames_per_batch=kw["batch_size"], samples=samples,
                       process_peak_rss_bytes=_peak_rss_bytes(),
                       stress_max_abs_diff=None if fw.sjac is None else worst("coordinates", "sjac_max_abs"),
                       weights_record_s=recording("weights"), coordinates_record_s=recording("coordinates"))
            if a.timed:
                seconds, peak, ft = res["timed"]
                row.update(timed_s=seconds, timed_peak_mib=peak, timed_record_s=recording("timed"),
                           timed_pilots=ft.sweep_timings, timed_directions=ft.orientation,
                           timed_jac_max_abs_diff=worst("timed", "jac_max_abs"),
                           timed_stress_max_abs_diff=None if fw.sjac is None else worst("timed", "sjac_max_abs"))
            rows.append(row)
            pk = (f", peak {row['weights_peak_mib']:.0f} / {row['coordinates_peak_mib']:.0f} MiB (phi only "
                  f"{phi_peak:.0f})" if cuda else "")
            print(f"{dt} {name}: weights {row['weights_s']:.2f} s ({row['sweeps_weights']} sweeps), coordinates "
                  f"{row['coordinates_s']:.2f} s ({row['sweeps_coordinates']}), x{row['weights_s'] / row['coordinates_s']:.2f}"
                  f"{pk}, max diff {diff:.1e} (rel {rel:.1e}), auto {row['auto']}", flush=True)
            if a.timed:
                print(f"timed {seconds:.3f} s, directions {ft.orientation}, recording {recording('timed'):.3f} s",
                      flush=True)
    if not rows:
        p.error("no matching cases")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, torch=torch.__version__, rows=rows), fh, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
