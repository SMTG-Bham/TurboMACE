"""Force-training step with the projected symmetric contraction against the reference one (#799).

``python -m bench.training_symcon MODEL.tmace DATA_DIR [--device cuda] [--dtype float32 float64]``

#799's cases: ethanol (first frame of rMD17 train split 01, ``DATA_DIR`` as for ``bench.readout_ridge``), eight
ethanol frames, cubic SrTiO3 2x2x2 (40 atoms) and 3x3x3 (135 atoms), rattled 0.02 Angstrom (seed 0). A step clears
the gradients, evaluates energies and forces with ``create_graph=True``, back-propagates energy plus force MSE against
seeded Gaussian residuals (0.03 eV, 0.1 eV/Angstrom) and steps fused Adam at 1e-6. Reports the median step time
(rounds alternate the two contractions), the peak memory above the pre-step allocation on CUDA, and the largest
force difference between the two.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _cases(data):
    from ase import Atoms

    d = np.load(os.path.join(data, "rmd17_ethanol_train_01.npz"))
    eth = [Atoms(numbers=d["nuclear_charges"], positions=d["coords"][i]) for i in range(8)]
    a = 3.905
    sto = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                cell=[a, a, a], pbc=True)
    s40, s135 = sto * (2, 2, 2), sto * (3, 3, 3)
    s40.rattle(0.02, seed=0)
    s135.rattle(0.02, seed=0)
    return [("ethanol", eth[:1]), ("ethanol x8", eth), ("SrTiO3 40", [s40]), ("SrTiO3 135", [s135])]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", nargs="+", default=["float32"])
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--threads", type=int)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch

    from turbomace import load
    from turbomace.neighbors import build_graph
    from turbomace.program import Program
    from turbomace.training import TrainableProgram

    if a.threads:
        torch.set_num_threads(a.threads)
    cuda = a.device.startswith("cuda")
    program = Program.load(a.model)
    tm = load(program, radial="exact")
    rows = []
    for dt in a.dtype:
        dtype = getattr(torch, dt)
        for name, structures in _cases(a.data):
            if a.cases and name not in a.cases:
                continue
            g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
            t = lambda x, d=dtype: torch.as_tensor(np.asarray(x), dtype=d, device=a.device)  # noqa: E731
            args = (t(g.positions), t(g.species, torch.long), t(g.system, torch.long), t(g.sender, torch.long),
                    t(g.receiver, torch.long), t(g.shifts), len(structures))
            gen = torch.Generator().manual_seed(724)
            nets, opts = {}, {}
            for way in ("reference", "projected"):
                nets[way] = TrainableProgram(program, contraction=way).to(device=a.device, dtype=dtype)
                opts[way] = torch.optim.Adam(nets[way].weights.values(), lr=1e-6, fused=cuda)
            e0, f0 = (x.detach() for x in nets["reference"].energy_forces(*args, create_graph=False))
            e_ref = e0 + (0.03 * torch.randn(e0.shape, generator=gen, dtype=torch.float64)).to(e0)
            f_ref = f0 + (0.1 * torch.randn(f0.shape, generator=gen, dtype=torch.float64)).to(f0)

            def step(way):
                net, opt = nets[way], opts[way]
                opt.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                e, f = net.energy_forces(*args)
                loss = ((e - e_ref) ** 2).mean() + ((f - f_ref) ** 2).mean()
                loss.backward()
                opt.step()
                if cuda:
                    torch.cuda.synchronize()
                dt_ = time.perf_counter() - t0
                peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if cuda else None
                return dt_, peak, f.detach()

            times = {"reference": [], "projected": []}
            peaks = {"reference": 0.0, "projected": 0.0}
            for r in range(a.warmup + a.rounds):
                order = ("reference", "projected") if r % 2 == 0 else ("projected", "reference")
                for way in order:
                    dt_, peak, f = step(way)
                    if r >= a.warmup:
                        times[way].append(dt_)
                        if peak is not None:
                            peaks[way] = max(peaks[way], peak)
            fr = nets["reference"].energy_forces(*args, create_graph=False)[1]
            fp = nets["projected"].energy_forces(*args, create_graph=False)[1]
            row = dict(case=name, dtype=dt, atoms=int(len(g.positions)),
                       reference_ms=float(np.median(times["reference"]) * 1e3),
                       projected_ms=float(np.median(times["projected"]) * 1e3),
                       reference_peak_mib=peaks["reference"] if cuda else None,
                       projected_peak_mib=peaks["projected"] if cuda else None,
                       force_diff=float((fr - fp).abs().max()))
            rows.append(row)
            pk = (f", peak {row['reference_peak_mib']:.0f} -> {row['projected_peak_mib']:.0f} MiB" if cuda else "")
            print(f"{dt} {name}: {row['reference_ms']:.2f} -> {row['projected_ms']:.2f} ms{pk}, "
                  f"force diff {row['force_diff']:.1e}", flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, torch=torch.__version__, threads=a.threads, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
