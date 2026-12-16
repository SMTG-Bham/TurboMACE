"""The projected symmetric contraction at higher correlation orders and angular momenta (#799).

``python -m bench.training_symcon_orders [--device cuda] [--channels 128] [--orders 1 2 3 4] [--json OUT]``

Synthetic MACE models (``turbomace._testing.make_model``: H, C and O, two interactions, ``max_ell`` 3, randomised
weights) are exported for each correlation order and each hidden irreps in ``--hidden``. For every model it reports:

- **Plan storage:** per symmetric-contraction block, the monomial count, ``O K`` (output components times weight
  rows), the sparse coupling count of the reference path, the dense plan ``U`` (``n_mono x O K``) and its fill, the
  plan bytes on the device in fp32 (``turbomace.reference.projected.symcon_plan_bytes``) and the time to build them.
- **Per-atom intermediates:** the elements per atom of the tensors each path forms per block and keeps for the
  backward pass: ``couplings x C`` for the reference (the expanded ``u W mv`` terms) and ``C x O K`` for the
  projected one (``mv^T U``), with ``C`` channels. Both also form the ``n_mono x C`` monomials.
- **Measured:** a force-training step (energies and forces with ``create_graph=True``, energy plus force MSE,
  backward, Adam) on eight ethanol molecules 8 Angstrom apart (72 atoms, open boundaries), in fp32: the median
  time over ``--rounds`` (the two paths alternate) and on CUDA the peak memory above the pre-step allocation, and
  the largest force difference between the paths.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn's packaged constants on PyTorch >= 2.6


def _ethanols(n=8, spacing=8.0):
    from ase.build import molecule

    out = None
    for i in range(n):
        m = molecule("CH3CH2OH")
        m.translate([spacing * (i % 2), spacing * ((i // 2) % 2), spacing * (i // 4)])
        m.rattle(0.05, seed=i)
        out = m if out is None else out + m
    return out


def _plan_stats(program):
    from turbomace.reference.projected import _plan

    rows = []
    for index, op in enumerate(program.ops):
        if op.op != "symcon":
            continue
        for b, block in enumerate(op.attrs["blocks"]):
            mono = np.asarray(program.tensors[op.params[f"mono{b}"]])
            uidx = np.asarray(program.tensors[op.params[f"uidx{b}"]])
            K = np.asarray(program.tensors[op.params[f"w{b}"]]).shape[1]
            t0 = time.perf_counter()
            U = _plan(program, op, b)
            t_plan = time.perf_counter() - t0
            rows.append(dict(op=index, block=b, L=int(block["L"]), n_mono=int(mono.shape[0]), OK=int(U.shape[1]),
                             K=int(K), couplings=int(uidx.shape[0]), plan_entries=int(U.size),
                             plan_fill=float(np.count_nonzero(U) / U.size), plan_seconds=t_plan))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--hidden", nargs="+", default=["0e", "0e+1o", "0e+1o+2e"],
                   help="hidden irreps without multiplicities; every irrep gets --channels")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch

    from turbomace import load
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph
    from turbomace.reference.projected import symcon_plan_bytes
    from turbomace.training import TrainableProgram

    cuda = a.device.startswith("cuda")
    dtype = torch.float32
    atoms = _ethanols()
    rows = []
    for hidden in a.hidden:
        irreps = "+".join(f"{a.channels}x{ir}" for ir in hidden.split("+"))
        for nu in a.orders:
            t0 = time.perf_counter()
            model = make_model(hidden=irreps, correlation=nu, max_ell=3, zs=(1, 6, 8), mlp="16x0e")
            program = export_model(model)
            t_build = time.perf_counter() - t0
            blocks = _plan_stats(program)
            C = a.channels
            per_atom_ref = sum(b["couplings"] * C for b in blocks)
            per_atom_proj = sum(C * b["OK"] for b in blocks)
            per_atom_mono = sum(b["n_mono"] * C for b in blocks)
            plan_mib = symcon_plan_bytes(program, dtype) / 2 ** 20
            tm = load(program, radial="exact")
            g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
            t = lambda x, d=dtype: torch.as_tensor(np.asarray(x), dtype=d, device=a.device)  # noqa: E731
            args = (t(g.positions), t(g.species, torch.long), t(g.system, torch.long), t(g.sender, torch.long),
                    t(g.receiver, torch.long), t(g.shifts), 1)
            gen = torch.Generator().manual_seed(799)
            nets, opts = {}, {}
            for way in ("reference", "projected"):
                nets[way] = TrainableProgram(program, contraction=way).to(device=a.device, dtype=dtype)
                opts[way] = torch.optim.Adam(nets[way].weights.values(), lr=1e-6)
            e0, f0 = (x.detach() for x in nets["reference"].energy_forces(*args, create_graph=False))
            e_ref = e0 + (0.03 * torch.randn(e0.shape, generator=gen)).to(e0)
            f_ref = f0 + (0.1 * torch.randn(f0.shape, generator=gen)).to(f0)

            def step(way):
                net, opt = nets[way], opts[way]
                opt.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                e, f = net.energy_forces(*args)
                (((e - e_ref) ** 2).mean() + ((f - f_ref) ** 2).mean()).backward()
                opt.step()
                if cuda:
                    torch.cuda.synchronize()
                return time.perf_counter() - t0, ((torch.cuda.max_memory_allocated() - base) / 2 ** 20
                                                  if cuda else None)

            times = {"reference": [], "projected": []}
            peaks = {"reference": 0.0, "projected": 0.0}
            for r in range(a.warmup + a.rounds):
                for way in (("reference", "projected") if r % 2 == 0 else ("projected", "reference")):
                    dt_, peak = step(way)
                    if r >= a.warmup:
                        times[way].append(dt_)
                        peaks[way] = max(peaks[way], peak or 0.0)
            fr = nets["reference"].energy_forces(*args, create_graph=False)[1]
            fp = nets["projected"].energy_forces(*args, create_graph=False)[1]
            row = dict(hidden=irreps, correlation=nu, build_seconds=t_build, blocks=blocks, plan_mib_fp32=plan_mib,
                       per_atom_reference=per_atom_ref, per_atom_projected=per_atom_proj,
                       per_atom_monomials=per_atom_mono, atoms=len(atoms),
                       reference_ms=float(np.median(times["reference"]) * 1e3),
                       projected_ms=float(np.median(times["projected"]) * 1e3),
                       reference_peak_mib=peaks["reference"] if cuda else None,
                       projected_peak_mib=peaks["projected"] if cuda else None,
                       force_diff=float((fr - fp).abs().max()), force_scale=float(fr.abs().max()))
            rows.append(row)
            pk = (f", peak {row['reference_peak_mib']:.0f} -> {row['projected_peak_mib']:.0f} MiB" if cuda else "")
            print(f"{irreps} nu={nu}: mono {sum(b['n_mono'] for b in blocks)}, couplings "
                  f"{sum(b['couplings'] for b in blocks)}, plan {plan_mib:.2f} MiB "
                  f"(fill {min(b['plan_fill'] for b in blocks):.3f}-{max(b['plan_fill'] for b in blocks):.3f}, "
                  f"{sum(b['plan_seconds'] for b in blocks) * 1e3:.0f} ms), per atom ref {per_atom_ref} vs proj "
                  f"{per_atom_proj} (mono {per_atom_mono}); step {row['reference_ms']:.1f} -> "
                  f"{row['projected_ms']:.1f} ms{pk}; force diff {row['force_diff']:.1e} of "
                  f"{row['force_scale']:.1e} (build {t_build:.0f} s)", flush=True)
            del nets, opts
            if cuda:
                torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, torch=torch.__version__, channels=a.channels, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
