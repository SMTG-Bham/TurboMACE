"""Force training with only the data's element rows trainable (``elements=``) against the dense module (#801).

``TrainableProgram(program, elements=[...])`` keeps only the rows of the listed elements of the element-indexed
weights (embedding, element linears, symmetric-contraction weights, pair embeddings, ``e0``) as parameters and runs
a compact program on renumbered species. This counts, for MACE-OMAT-0 medium (89 elements) and the cases of #801,
the trainable parameters, the bytes of the parameters, of the executor's cached constants (a converted copy of every
program tensor on the device), of the gradients and of Adam's state after a step, and times a training step
(energies and forces with ``create_graph=True``, energy + force MSE against seeded targets, ``backward()``, a fused
Adam step at lr 1e-6 where available): the median of ``--repeats`` steps after ``--warmup``, the two modules
alternating. On CUDA the peak allocated memory of a step above its start is given too. After the timed steps the two
exported programs are compared.

* ``ethanol``: ``ase.build.molecule("CH3CH2OH")`` in a 12 A box, not periodic (H, C, O);
* ``srtio3-5`` and ``srtio3-135``: cubic perovskite SrTiO3 at 3.905 A, once and three times per axis (O, Ti, Sr).

    python -m bench.training_compact ~/models/omat-0-medium.tmace --device cpu --threads 4 --dtype float32
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np


def structures():
    from ase.build import molecule

    eth = molecule("CH3CH2OH")
    eth.center(vacuum=6.0)
    sto = _perovskite()
    return {"ethanol": eth, "srtio3-5": sto, "srtio3-135": sto.repeat(3)}


def _perovskite():
    from ase import Atoms

    a = 3.905
    return Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                 cell=[a, a, a], pbc=True)


def arguments(program, atoms, device, dtype):
    import torch

    from turbomace import load
    from turbomace.neighbors import build_graph

    tm = load(program, radial="exact")
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
    return (t(g.positions, dtype), t(g.species), t(g.system), t(g.sender), t(g.receiver), t(g.shifts, dtype),
            g.n_systems)


def nbytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="a .tmace file (#801 used MACE-OMAT-0 medium)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--cases", nargs="+", default=["ethanol", "srtio3-5", "srtio3-135"])
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    import torch

    from turbomace.program import Program
    from turbomace.training import TrainableProgram

    if args.threads:
        torch.set_num_threads(args.threads)
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    cuda = device.type == "cuda"
    program = Program.load(args.model)
    rows = []
    for case in args.cases:
        atoms = structures()[case]
        a = arguments(program, atoms, device, dtype)
        gen = torch.Generator().manual_seed(0)
        nets, opts, info = {}, {}, {}
        for mode in ("dense", "compact"):
            kw = dict(elements=sorted(set(atoms.numbers.tolist()))) if mode == "compact" else {}
            net = TrainableProgram(program, **kw).to(device, dtype)
            params = [p for p in net.parameters() if p.requires_grad]
            try:  # fused where this torch has it for the device
                opt = torch.optim.Adam(params, lr=1e-6, fused=True)
            except (RuntimeError, TypeError):
                opt = torch.optim.Adam(params, lr=1e-6)
            nets[mode], opts[mode] = net, opt
            info[mode] = dict(parameters=sum(p.numel() for p in params), parameter_bytes=nbytes(params))
        e, f = (x.detach() for x in nets["dense"].energy_forces(*a, create_graph=False))
        targets = (e + 0.03 * torch.randn(e.shape, generator=gen, dtype=torch.float64).to(device, dtype),
                   f + 0.1 * torch.randn(f.shape, generator=gen, dtype=torch.float64).to(device, dtype))

        def step(mode):
            net, opt = nets[mode], opts[mode]
            opt.zero_grad(set_to_none=True)
            e, f = net.energy_forces(*a)
            ((e - targets[0]).square().mean() + (f - targets[1]).square().mean()).backward()
            opt.step()

        times = {m: [] for m in nets}
        peak = {}
        for r in range(args.warmup + args.repeats):
            for mode in (("dense", "compact") if r % 2 == 0 else ("compact", "dense")):
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = torch.cuda.memory_allocated()
                t0 = time.perf_counter()
                step(mode)
                if cuda:
                    torch.cuda.synchronize()
                    peak[mode] = max(peak.get(mode, 0), torch.cuda.max_memory_allocated() - start)
                if r >= args.warmup:
                    times[mode].append(time.perf_counter() - t0)
        for mode in nets:
            params = [p for p in nets[mode].parameters() if p.requires_grad]
            state = [v for s in opts[mode].state.values() for v in s.values() if torch.is_tensor(v)]
            consts = {id(t): t for pair in nets[mode]._consts.values() for d in pair for t in d.values()}
            info[mode].update(constant_bytes=nbytes(consts.values()),
                              gradient_bytes=nbytes(p.grad for p in params if p.grad is not None),
                              adam_state_bytes=nbytes(state), ms=1e3 * statistics.median(times[mode]),
                              peak_step_mib=peak.get(mode, 0) / 2**20 if cuda else None)
        dense, compact = nets["dense"].to_program(), nets["compact"].to_program()
        difference = max(float(np.abs(compact.tensors[k] - dense.tensors[k]).max()) for k in dense.tensors
                         if np.asarray(dense.tensors[k]).dtype.kind == "f")
        row = dict(case=case, atoms=len(atoms), device=str(device), dtype=args.dtype, torch=torch.__version__,
                   elements=sorted(set(atoms.numbers.tolist())), steps=args.warmup + args.repeats,
                   export_difference=difference, **{f"{m}_{k}": v for m in info for k, v in info[m].items()})
        rows.append(row)
        print(f"{device} {args.dtype} {case:11s} params {row['dense_parameters']:,} -> {row['compact_parameters']:,}; "
              f"Adam state {row['dense_adam_state_bytes']:,} -> {row['compact_adam_state_bytes']:,} B; constants "
              f"{row['dense_constant_bytes']:,} -> {row['compact_constant_bytes']:,} B; step {row['dense_ms']:.2f} -> {row['compact_ms']:.2f} ms"
              + (f"; peak {row['dense_peak_step_mib']:.0f} -> {row['compact_peak_step_mib']:.0f} MiB" if cuda else "")
              + f"; exports differ by {difference:.1e}", flush=True)
    meta = dict(model=args.model, host=platform.node(), threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name() if cuda else platform.processor())
    if args.output:
        with open(args.output, "w") as fh:
            json.dump(dict(meta=meta, rows=rows), fh, indent=1)
    return rows


if __name__ == "__main__":
    main()
