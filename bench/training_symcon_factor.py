"""The symmetric contraction's fixed map factorised exactly, against the dense projected and the sparse reference
contraction (#799, box 3).

``python -m bench.training_symcon_factor MODEL.tmace [--device cuda] [--sizes 3 6 8] [--orders 1 2 3 4] [--json OUT]``

The projected contraction multiplies the monomials by a dense fixed map ``U`` (``n_mono x O K``) per block. Its
rank ``r`` can be well below ``min(n_mono, O K)``, so ``U = A B`` with ``A`` (``n_mono x r``) and ``B`` (``r x O K``)
from an SVD that keeps every singular value above ``1e-12`` of the largest (nothing nonzero discarded), and
``(mv^T A) B`` replaces ``mv^T U``: ``r (n_mono + O K)`` instead of ``n_mono O K`` multiply-adds per atom and
channel, with one more ``[atoms, channels, r]`` intermediate kept for the backward pass.

- **Ranks:** for every block of MODEL (MACE-OMAT-0 medium in the baseline) and of synthetic models (H, C, O; two
  interactions; ``max_ell`` 3; hidden ``0e+1o+2e`` with ``--channels``) at each correlation order in ``--orders``:
  ``n_mono``, ``O K``, the rank, the multiply-adds of both forms, and the time to build the dense plan and to factorise
  it (the construction cost, once per program, device and dtype).
- **Steps:** cubic SrTiO3 n x n x n (rattled 0.02 Angstrom) with MODEL and the exact radial MLP, and eight ethanols
  with the synthetic models, in fp32. A step clears the gradients, evaluates energies and forces with
  ``create_graph=True`` (forward), backpropagates energy plus force MSE (double backward) and steps fused Adam
  (optimiser), each phase timed apart with a synchronisation between them. The three contractions: ``reference``
  (sparse couplings, reference convolution), ``projected`` (dense ``U``, projected convolution, the default) and
  ``factorised`` (``A B``, projected convolution; this module's executor, not a library option). Medians over
  ``--rounds`` after ``--warmup`` (the order rotates every round), the peak allocation above the pre-step
  allocation, and the largest force difference from the projected path.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn's packaged constants on PyTorch >= 2.6

RTOL = 1e-12


def _factors(U):
    """``A`` (``n_mono x r``) and ``B`` (``r x O K``) with ``A B = U`` to rounding: every singular value above
    ``RTOL`` of the largest is kept."""
    u, s, vt = np.linalg.svd(U, full_matrices=False)
    r = int(np.sum(s > s[0] * RTOL)) if s.size and s[0] > 0 else 0
    return u[:, :r] * s[:r], vt[:r]


def _executor():
    import torch

    from turbomace.reference.projected import ProjectedExecutor, _plan, _symcon_key

    class FactorisedExecutor(ProjectedExecutor):
        """The projected executor with ``mv^T U`` evaluated as ``(mv^T A) B``."""

        def op_symcon(self, op, V, species, **kw):
            x = torch.cat(V[op.inputs[0]], dim=1)  # [N, n_comp, C]
            sp = torch.zeros_like(species) if op.attrs["agnostic"] else species
            N, C = x.shape[0], x.shape[2]
            outs = []
            for b, blk in enumerate(op.attrs["blocks"]):
                mono = self.T[op.params[f"mono{b}"]].long()
                W = self.t(op.params[f"w{b}"])  # [n_el, K, C]
                K, O = W.shape[1], 2 * blk["L"] + 1
                key = _symcon_key(op, b, K, self.dtype)
                made = {}

                def part(i, b=b):
                    if "ab" not in made:
                        made["ab"] = _factors(_plan(self.p, op, b))
                    return made["ab"][i]

                A = self._cached("__factor_A/" + key, lambda: part(0))
                B = self._cached("__factor_B/" + key, lambda: part(1))
                mv = torch.ones(N, mono.shape[0], C, dtype=x.dtype, device=self.dev)
                for d in range(mono.shape[1]):
                    comp = mono[:, d]
                    f = torch.where((comp >= 0)[None, :, None], x[:, comp.clamp(min=0), :],
                                    torch.ones((), dtype=x.dtype, device=self.dev))
                    mv = mv * f
                P = torch.matmul(torch.matmul(mv.transpose(1, 2), A), B).reshape(N, C, O, K)
                outs.append(torch.einsum("ncok,nkc->noc", P, W[sp]))
            return outs

    return FactorisedExecutor


@contextlib.contextmanager
def _factorised(cls):
    """TrainableProgram(contraction="projected") evaluates with ``cls`` inside the block."""
    import turbomace.reference.projected as projected

    real = projected.ProjectedExecutor
    projected.ProjectedExecutor = cls
    try:
        yield
    finally:
        projected.ProjectedExecutor = real


def _ranks(program, label):
    from turbomace.reference.projected import _plan

    rows = []
    for index, op in enumerate(program.ops):
        if op.op != "symcon":
            continue
        for b, block in enumerate(op.attrs["blocks"]):
            t0 = time.perf_counter()
            U = _plan(program, op, b)
            t1 = time.perf_counter()
            A, B = _factors(U)
            t2 = time.perf_counter()
            m, ok = U.shape
            r = A.shape[1]
            rows.append(dict(model=label, op=index, block=b, L=int(block["L"]), n_mono=int(m), OK=int(ok), rank=int(r),
                             dense_madds=int(m * ok), factorised_madds=int(r * (m + ok)),
                             reconstruction=float(np.abs(A @ B - U).max() / np.abs(U).max()),
                             plan_ms=(t1 - t0) * 1e3, factorise_ms=(t2 - t1) * 1e3))
            print(rows[-1], flush=True)
    return rows


def _steps(program, atoms, label, a, Factorised):
    import torch

    from turbomace import load
    from turbomace.neighbors import build_graph
    from turbomace.training import TrainableProgram

    cuda = a.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    dtype = torch.float32
    tm = load(program, radial="exact")
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
    t = lambda x, d=dtype: torch.as_tensor(np.asarray(x), dtype=d, device=a.device)  # noqa: E731
    args = (t(g.positions), t(g.species, torch.long), t(g.system, torch.long), t(g.sender, torch.long),
            t(g.receiver, torch.long), t(g.shifts), 1)
    ways = ("reference", "projected", "factorised")
    nets = {w: TrainableProgram(program, contraction="reference" if w == "reference" else "projected")
            .to(device=a.device, dtype=dtype) for w in ways}
    opts = {w: torch.optim.Adam(nets[w].weights.values(), lr=1e-6, fused=cuda) for w in ways}
    ctx = {w: ((lambda: _factorised(Factorised)) if w == "factorised" else contextlib.nullcontext) for w in ways}
    with ctx["projected"]():
        e0, f0 = (x.detach() for x in nets["projected"].energy_forces(*args, create_graph=False))
    gen = torch.Generator().manual_seed(799)
    e_ref = e0 + (0.03 * torch.randn(e0.shape, generator=gen)).to(e0)
    f_ref = f0 + (0.1 * torch.randn(f0.shape, generator=gen)).to(f0)

    def step(w):
        net, opt = nets[w], opts[w]
        opt.zero_grad(set_to_none=True)
        sync()
        base = torch.cuda.memory_allocated() if cuda else 0
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        with ctx[w]():
            t0 = time.perf_counter()
            e, f = net.energy_forces(*args)
            sync(); t1 = time.perf_counter()
            (((e - e_ref) ** 2).mean() + ((f - f_ref) ** 2).mean()).backward()
            sync(); t2 = time.perf_counter()
            opt.step()
            sync(); t3 = time.perf_counter()
        peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if cuda else None
        return (t1 - t0, t2 - t1, t3 - t2), peak

    times = {w: [] for w in ways}
    peaks = {w: 0.0 for w in ways}
    ok = {w: True for w in ways}
    for r in range(a.warmup + a.rounds):
        order = ways[r % 3:] + ways[:r % 3]
        for w in order:
            if not ok[w]:
                continue
            try:
                dt_, peak = step(w)
            except torch.OutOfMemoryError:
                ok[w] = False
                opts[w].zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.empty_cache()
                continue
            if r >= a.warmup:
                times[w].append(dt_)
                peaks[w] = max(peaks[w], peak or 0.0)
    forces = {}
    for w in ways:
        if ok[w]:
            with ctx[w]():
                forces[w] = nets[w].energy_forces(*args, create_graph=False)[1].detach()
    row = dict(model=label, atoms=len(atoms), edges=int(len(g.sender)))
    for w in ways:
        if not ok[w]:
            row[w] = None
            continue
        ph = np.median(np.array(times[w]), axis=0) * 1e3
        row[w] = dict(forward_ms=float(ph[0]), backward_ms=float(ph[1]), optimiser_ms=float(ph[2]),
                      step_ms=float(np.median(np.array(times[w]).sum(1)) * 1e3), peak_mib=peaks[w] if cuda else None,
                      force_diff=float((forces[w] - forces["projected"]).abs().max()))
    row["force_scale"] = float(forces["projected"].abs().max())
    print(row, flush=True)
    del nets, opts
    if cuda:
        torch.cuda.empty_cache()
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--sizes", type=int, nargs="+", default=[3, 6, 8])
    p.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch
    from ase import Atoms

    from bench.training_symcon_orders import _ethanols
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.program import Program

    Factorised = _executor()
    prog = Program.load(a.model)
    out = dict(device=torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu",
               torch=torch.__version__, rtol=RTOL, ranks=_ranks(prog, os.path.basename(a.model)), steps=[])
    synthetic = {}
    irreps = "+".join(f"{a.channels}x{ir}" for ir in ("0e", "1o", "2e"))
    for nu in a.orders:
        model = make_model(hidden=irreps, correlation=nu, max_ell=3, zs=(1, 6, 8), mlp="16x0e")
        synthetic[nu] = export_model(model)
        out["ranks"] += _ranks(synthetic[nu], f"synthetic {irreps} nu={nu}")
    sto = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                cell=[3.905] * 3, pbc=True)
    for n in a.sizes:
        s = sto * (n, n, n)
        s.rattle(0.02, seed=0)
        out["steps"].append(_steps(prog, s, os.path.basename(a.model), a, Factorised))
    for nu in a.orders:
        out["steps"].append(_steps(synthetic[nu], _ethanols(), f"synthetic {irreps} nu={nu}", a, Factorised))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
