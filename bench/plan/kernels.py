"""Kernel micro-benchmarks K1-K7 of docs/workflow/benchmark-plan.md (A100).

One fresh subprocess per (package, case); a case is one synthetic MACE model configuration (channels, l_max, correlation,
block variant, radial settings), one SrTiO3 supercell and one precision. The worker times every kernel of the model that
the package can isolate and writes one JSONL record per (row, kernel) to ``bench/baselines/plan-2026-11/K<n>-<pkg>.jsonl``
(schema of ``bench/plan/common.py`` plus ``kernel``, ``params`` and kernel metrics).

  tm       TurboMACE CUDA engine: ``TM_PROFILE=1`` per-op CUDA-event times of ``compute_torch`` (forces on) on a prepared
           graph, one sample per call (>= 15 calls after warm-up), summed over the model's layers.
  mt       mace-torch (e3nn): the very same op (module) of the same model at the same shapes, inputs captured by forward
           hooks from one model evaluation; forward and backward (``autograd.grad`` to the same inputs) CUDA-event timed.
  mt-cueq  as mt on the model converted by ``mace.cli.convert_e3nn_cueq.run`` (cuEquivariance public operators).

  python -m bench.plan.kernels run --rows K1,K2 --pkgs tm,mt,mt-cueq        (driver, fresh process per case)
  python -m bench.plan.kernels worker '<case json>'                          (inside the package's environment)

FLOP counting (algorithmic "useful" FLOPs, identical for every package; 1 FMA = 2 FLOP):
  K1 conv: per edge sum over instructions of 2 * nnz(CG) * mul_u (uvu), forward F; backward (dx, dsh, dw) 3F; fwd+bwd 4F.
  K2 symmetric contraction: per node 2 * C * sum_nu nnz(U_nu) (one FMA per non-zero coupling coefficient, monomial
     evaluation and weight contraction not counted); backward 2x forward.  Nominal: algorithms differ.
  K4 linear / element-linear: per node sum over paths 2 * mul_in * mul_out * (2l+1); backward 2x forward.
Peaks used for % of roofline (A100-SXM4-80GB): fp32 19.5 TFLOP/s (CUDA cores, TF32/tensor cores not used), fp64 9.7 TFLOP/s
(CUDA cores), HBM 2039 GB/s; roofline-limited rate = min(peak, bytes-limited), bytes = compulsory traffic of the isolated op.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = ROOT / "bench" / "baselines" / "plan-2026-11"
CACHE = HERE / "cache"
TILING = Path("/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling")
PEAK = {"fp32": 19.5e12, "fp64": 9.7e12}
BW = 2039e9
ENV = {"tm": "tm", "mt": "tm", "mt-cueq": "cueq"}
Z3 = (8, 22, 38)
Z8 = (1, 6, 7, 8, 9, 15, 16, 17)


class Unsupported(Exception):
    pass


# ----------------------------------------------------------------------------- model
def cfg_key(cfg):
    return hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


VARIANT_KW = {
    "residual": {},
    "density": dict(block="RealAgnosticDensityResidualInteractionBlock", first_block="RealAgnosticDensityInteractionBlock"),
    "nonlinear": dict(block="RealAgnosticResidualNonLinearInteractionBlock",
                      first_block="RealAgnosticResidualNonLinearInteractionBlock"),
    "att": dict(block="RealAgnosticAttResidualInteractionBlock", first_block="RealAgnosticAttResidualInteractionBlock"),
    "zbl": dict(pair_repulsion=True),
    "agnesi": dict(distance_transform="Agnesi", pair_repulsion=True),
    "soft": dict(distance_transform="Soft", pair_repulsion=True),
    "readout": dict(readout="NonLinearBiasReadoutBlock", heads=["a", "b", "c", "d"]),
    "embedding": dict(embedding=True),
}


def build_model(cfg):
    """Random-weight fp64 mace-torch model of the configuration (cached pickle, written in the tm env)."""
    import torch
    path = CACHE / f"model-{cfg_key(cfg)}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    sys.path.insert(0, str(TILING / "tests"))
    import numpy as np
    from e3nn import o3
    from mace import modules
    from mace.modules import blocks
    from helpers import EMBEDDING_SPECS
    torch.set_default_dtype(torch.float64)
    kw0 = VARIANT_KW[cfg["variant"]]
    C, hl = cfg["C"], cfg.get("hid_l", 1)
    hidden = "+".join([f"{C}x0e", f"{C}x1o", f"{C}x2e", f"{C}x3o"][: hl + 1])
    zs = tuple(cfg.get("zs", Z3))
    heads = kw0.get("heads")
    n_heads = len(heads) if heads else 1
    cls = getattr(blocks, kw0.get("block", "RealAgnosticResidualInteractionBlock"))
    first = getattr(blocks, kw0.get("first_block", kw0.get("block", "RealAgnosticResidualInteractionBlock")))
    torch.manual_seed(0)
    mkw = dict(r_max=cfg.get("r_max", 6.0), num_bessel=cfg.get("nb", 8), num_polynomial_cutoff=5, max_ell=cfg["lmax"],
               interaction_cls=cls, interaction_cls_first=first, num_interactions=2, num_elements=len(zs),
               hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps("16x0e"),
               atomic_energies=np.random.default_rng(0).normal(size=(n_heads, len(zs)) if heads else len(zs)),
               avg_num_neighbors=cfg.get("avg_nn", 74.0), atomic_numbers=list(zs), correlation=cfg["corr"],
               gate=torch.nn.functional.silu, pair_repulsion=kw0.get("pair_repulsion", False),
               distance_transform=kw0.get("distance_transform", "None"), apply_cutoff=True,
               readout_cls=getattr(blocks, kw0.get("readout", "NonLinearReadoutBlock")), use_reduced_cg=False,
               use_agnostic_product=False, radial_MLP=cfg.get("mlp", [64, 64, 64]), heads=heads,
               radial_type="bessel", embedding_specs=EMBEDDING_SPECS if cfg["variant"] == "embedding" else None,
               use_embedding_readout=cfg["variant"] == "embedding")
    sc = [1.3 + 0.1 * i for i in range(n_heads)] if heads else 1.3
    sh = [-0.2 + 0.05 * i for i in range(n_heads)] if heads else -0.2
    model = modules.ScaleShiftMACE(atomic_inter_scale=sc, atomic_inter_shift=sh, **mkw)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    model = model.double().eval()
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return model


def build_program(cfg, model):
    from turbomace.export.mace_export import export_model
    path = CACHE / f"prog-{cfg_key(cfg)}.tmace"
    if path.exists():
        import turbomace
        return str(path)
    prog = export_model(model, head=(["a", "b", "c", "d"][0] if cfg["variant"] == "readout" else None))
    prog.save(str(path))
    return str(path)


def structure(cfg):
    """SrTiO3 supercell (5 n^3 atoms), species drawn from the model's elements."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from bench.plan.common import make_structure
    at = make_structure("srtio3", int(cfg["n"]))
    zs = tuple(cfg.get("zs", Z3))
    if tuple(zs) != Z3:
        at.numbers = np.random.default_rng(0).choice(zs, size=len(at))
    return at


def make_graph(cfg, r_max):
    import numpy as np
    import torch
    sys.path.insert(0, str(TILING / "python"))
    from turbomace.neighbors import batched_neighbor_list
    at = structure(cfg)
    dev = torch.device("cuda")
    f64 = dict(dtype=torch.float64, device=dev)
    pos = torch.as_tensor(at.positions, **f64).contiguous()
    cell = torch.as_tensor(at.cell.array[None], **f64)
    pbc = torch.as_tensor(at.pbc[None], dtype=torch.bool, device=dev)
    system = torch.zeros(len(at), dtype=torch.long, device=dev)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, r_max, system, 1, compact=True)
    return dict(atoms=at, pos=pos, cell=cell, snd=snd, rcv=rcv, sh=sh, system=system, N=len(at), E=int(snd.numel()))


# ----------------------------------------------------------------------------- flops and bytes
def prog_ops(path):
    from turbomace.program import Program
    return Program.load(path).ops


def lin_flops(attrs):
    """Per node FMA-flops of a (element-)linear op: 2 * mul_in * mul_out * (2l+1) summed over paths."""
    ii, io = attrs["irreps_in"], attrs["irreps_out"]
    return sum(2 * ii[a][0] * io[b][0] * (2 * ii[a][1] + 1) for a, b in attrs["paths"])


def conv_flops_per_edge(model):
    from e3nn import o3
    tot = []
    for blk in model.interactions:
        tp = blk.conv_tp
        f = 0
        for ins in tp.instructions:
            l1, l2, l3 = (tp.irreps_in1[ins.i_in1].ir.l, tp.irreps_in2[ins.i_in2].ir.l, tp.irreps_out[ins.i_out].ir.l)
            nnz = int((o3.wigner_3j(l1, l2, l3).abs() > 1e-9).sum())
            f += 2 * nnz * tp.irreps_in1[ins.i_in1].mul
        tot.append((f, tp.irreps_in1.dim, tp.irreps_out.dim, tp.weight_numel))
    return tot


def symcon_nnz(model):
    """Per layer: sum over output L and nu of nnz(U) (per channel)."""
    out = []
    for prod in model.products:
        n = 0
        for c in prod.symmetric_contractions.contractions:
            for k, b in c.named_buffers():
                if k.startswith("U_matrix"):
                    n += int((b.abs() > 1e-12).sum())
        out.append(n)
    return out


# ----------------------------------------------------------------------------- timing helpers
def n_samples(t):
    return int(min(50, max(15, 8.0 / max(t, 1e-6))))


def summ(x):
    return {"median": statistics.median(x), "min": min(x), "max": max(x), "n": len(x)}


def free_gpu():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def gpu_mem_mb():
    import torch
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def is_oom(msg):
    m = msg.lower()
    return "out of memory" in m or "outofmemory" in m or "cudamalloc" in m or "bad_alloc" in m or "oom" in m.split()


# ----------------------------------------------------------------------------- tm worker
PROF_RE = re.compile(r"^cuda (.+?)\s+([0-9.]+) ms(?:\s+\((\d+) x\))?")


def parse_profile(text):
    """List of per-call dicts name -> ms from the engine's TM_PROFILE tables (one per compute call)."""
    calls, cur = [], {}
    for line in text.splitlines():
        m = PROF_RE.match(line)
        if not m:
            continue
        name, ms = re.sub(r"\s+", " ", re.sub(r"#\d+", "", m.group(1))).strip(), float(m.group(2))
        if name == "TOTAL":
            cur["TOTAL"] = ms
            calls.append(cur)
            cur = {}
        else:
            cur[name] = cur.get(name, 0.0) + ms
    return calls


def tm_samples(calls, names):
    """Per-call sum of the named ops (missing -> None if none present in any call)."""
    names = list(names) + ["tile " + n for n in names]  # receiver-tiled plans name their ops "tile fwd ..."
    out = []
    for c in calls:
        if any(n in c for n in names):
            out.append(sum(c.get(n, 0.0) for n in names))
    return out


def worker_tm(case, emit):
    import numpy as np
    import torch
    import turbomace
    cfg, prec = case["cfg"], case["precision"]
    errfile = tempfile.TemporaryFile(mode="w+b")
    os.dup2(errfile.fileno(), 2)  # engine profile tables go to fd 2
    model = build_model(cfg)
    path = build_program(cfg, model)
    ops = prog_ops(path)
    r_max = float(model.r_max)
    t0 = time.perf_counter()
    kw = dict(device="cuda", precision=prec)
    if case.get("radial"):
        kw["radial"] = case["radial"]
        if case.get("spline_tol"):
            kw["spline_tol"] = case["spline_tol"]
    tm = turbomace.load(path, **kw)
    load_s = time.perf_counter() - t0
    g = make_graph(cfg, r_max)
    N, E = g["N"], g["E"]
    case["atoms"], case["edges"] = N, E
    from turbomace._graph_version import next_graph_version
    species = torch.as_tensor(tm.species_of(g["atoms"].numbers), device="cuda")
    sys32 = g["system"].to(torch.int32)
    version = next_graph_version()
    tm.prepare_graph(species, sys32, g["snd"], g["rcv"], g["sh"], 1, version)
    cellc = g["cell"].contiguous()
    feats = None
    if cfg["variant"] == "embedding":
        feats = None

    def call():
        return tm.compute_torch(g["pos"], species, sys32, None, None, None, 1, version, forces=True, virial=False,
                                cells=cellc)
    t0 = time.perf_counter()
    call()
    torch.cuda.synchronize()
    first_call_s = time.perf_counter() - t0
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    call()
    torch.cuda.synchronize()
    wall1 = time.perf_counter() - t0
    mark = errfile.tell()
    n = n_samples(wall1)
    walls = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        call()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1e3)
    os.fsync(errfile.fileno())
    errfile.seek(0)
    text = errfile.read().decode(errors="replace")
    calls = parse_profile(text[text.find("") + 0:])
    calls = calls[-n:]
    table_mb = None
    m = re.search(r"spline tables: device layout \+ upload [0-9.]+ ms \(([0-9.]+) MB\)", text)
    if m:
        table_mb = float(m.group(1))
    notices = list(getattr(tm, "notices", []) or [])
    prov_extra = dict(tiled=any(k_.startswith("tile ") for c in calls for k_ in c), load_s=load_s, first_call_s=first_call_s, table_mb=table_mb, notices=notices[:3],
                      wall_ms=statistics.median(walls), peak_mem_mb=gpu_mem_mb(), edges=E, atoms=N,
                      ops_sum_ms=statistics.median([c["TOTAL"] for c in calls]) if calls else None)
    # flops / bytes from the program and the mace model
    L = len(model.interactions)
    cf = conv_flops_per_edge(model)
    snz = symcon_nnz(model)
    wb = 4 if prec == "fp32" else 8
    lin = [o for o in ops if o.op == "linear"]
    elin = [o for o in ops if o.op == "elem_linear"]
    json.dump(dict(lin=sum(lin_flops(o.attrs) for o in lin), elin=sum(lin_flops(o.attrs) for o in elin)),
              open(CACHE / f"flops-{cfg_key(cfg)}.json", "w"))  # per node; the mt workers (no safetensors) read it
    C = cfg["C"]
    kernels = []
    base = dict(package="tm", model=f"syn:{cfg['variant']}", device="A100-80", precision=prec, structure="srtio3",
                atoms=N, batch=1, outputs="ef", scope="graph", threads=None)

    def kern(row, kernel, fwd_names, bwd_names, flops=None, nbytes=None, **extra):
        f = tm_samples(calls, fwd_names) if fwd_names else []
        b = tm_samples(calls, bwd_names) if bwd_names else []
        kernels.append(dict(row=row, kernel=kernel, f=f, b=b, flops=flops, nbytes=nbytes, **extra))

    fl_conv = sum(c[0] for c in cf) * E
    by_conv = sum(wb * (N * c[1] + E * (cfg["lmax"] + 1) ** 2 + E * c[3] + N * c[2]) for c in cf)
    kern("K1", "conv", ["fwd conv"], ["bwd conv"], flops=4 * fl_conv, nbytes=3 * by_conv, flops_fwd=fl_conv, flops_bwd=3 * fl_conv)
    fl_sym = 2 * C * sum(snz) * N
    kern("K2", "symcon", ["fwd symcon"], ["bwd symcon"], flops=3 * fl_sym, flops_fwd=fl_sym, flops_bwd=2 * fl_sym)
    fl_lin = sum(lin_flops(o.attrs) for o in lin) * N
    fl_el = sum(lin_flops(o.attrs) for o in elin) * N
    kern("K4", "linear", ["fwd linear"], ["bwd linear"], flops=3 * fl_lin, flops_fwd=fl_lin, flops_bwd=2 * fl_lin)
    if elin:
        kern("K4", "elem_linear", ["fwd elem_linear"], ["bwd elem_linear"], flops=3 * fl_el, flops_fwd=fl_el,
             flops_bwd=2 * fl_el)
    kern("K3", "radial", ["fwd radial"], ["bwd radial"], radial=case.get("radial") or "spline",
         spline_tol=case.get("spline_tol"))
    kern("K3", "radial+conv", ["fwd radial", "fwd conv"], ["bwd radial", "bwd conv"], radial=case.get("radial") or "spline",
         spline_tol=case.get("spline_tol"))
    if cfg["variant"] == "density":
        kern("K5", "node_div", ["fwd node_div"], ["bwd node_div"])
        kern("K5", "edge_sum", ["fwd edge_sum"], ["bwd edge_sum"])
    if cfg["variant"] == "nonlinear":
        kern("K6", "gate", ["fwd nl_gate"], ["bwd nl_gate"])  # fused node_div + add + gate
    if cfg["variant"] == "att":
        kern("K6", "edge_mlp", ["fwd edge_mlp"], ["bwd edge_mlp"])
    if cfg["variant"] in ("zbl", "agnesi", "soft"):
        kern("K7", "zbl", ["fwd zbl"], ["bwd zbl"])
        kern("K7", cfg["variant"] if cfg["variant"] != "zbl" else "radial_op", ["fwd radial"], ["bwd radial"], radial=case.get("radial") or "spline", note="radial op (basis + transform + MLP or tables), not the transform alone")
    if cfg["variant"] == "embedding":
        from turbomace.embedding import joint_embedding, graph_embedding
        from turbomace.program import Program
        prog = Program.load(path)
        sysn = np.zeros(N, np.int64)
        for nm_, fn_ in (("embedding", lambda: joint_embedding(prog, sysn, 1, None)),
                         ("embedding_per_system", lambda: graph_embedding(prog, 1, None))):
            fn_()
            ts = []
            for _ in range(max(15, min(50, int(8.0 / max(1e-6, (lambda t0: (fn_(), time.perf_counter() - t0)[1])(time.perf_counter())))))):
                t0 = time.perf_counter()
                fn_()
                ts.append((time.perf_counter() - t0) * 1e6)
            emit({**base, "row": "K6", "kernel": nm_, "params": params(cfg, case, N, E), "status": "ok", "reason": "host (NumPy) evaluation in turbomace.embedding, wall time",
                  "metric": dict(us=statistics.median(ts), us_min=min(ts), us_max=max(ts), us_fwd=statistics.median(ts), us_bwd=0.0,
                                 ms_per_call=statistics.median(ts) * 1e-3), "samples": len(ts), "fidelity": None, **extra_prov(prov_extra)})
    if cfg["variant"] == "readout":
        pass
    for k in kernels:
        if case.get("rows") and k["row"] not in case["rows"]:
            continue
        if case.get("want") and [k["row"], k["kernel"]] not in [list(w) for w in case["want"]]:
            continue
        if case.get("only") and k["kernel"] not in case["only"]:
            continue
        us_f = [x * 1e3 for x in k["f"]]
        us_b = [x * 1e3 for x in k["b"]]
        if not us_f and not us_b:
            emit({**base, "row": k["row"], "kernel": k["kernel"], "params": params(cfg, case, N, E), "status": "failed",
                  "reason": "op absent from TM_PROFILE output (not in this program or merged into another op)",
                  "metric": None, "samples": 0, **extra_prov(prov_extra)})
            continue
        tot = [a + b for a, b in zip(us_f, us_b)] if us_f and us_b and len(us_f) == len(us_b) else (us_f or us_b)
        met = dict(us=statistics.median(tot), us_min=min(tot), us_max=max(tot),
                   us_fwd=statistics.median(us_f) if us_f else None, us_bwd=statistics.median(us_b) if us_b else None)
        add_rates(met, k, prec)
        met.update(table_mb=table_mb, edges_per_s=E / (met["us"] * 1e-6), ms_per_call=met["us"] * 1e-3,
                   atom_steps_per_s=N / (met["us"] * 1e-6), peak_mem_mb=prov_extra["peak_mem_mb"])
        emit({**base, "row": k["row"], "kernel": k["kernel"], "params": params(cfg, case, N, E), "status": "ok",
              "reason": "", "metric": met, "samples": len(tot), "fidelity": None, **extra_prov(prov_extra),
              **{x: k[x] for x in ("radial", "spline_tol", "note") if x in k}})
    # whole-call record (context for the share of the op in a call)
    emit({**base, "row": case.get("row") or case["want"][0][0], "kernel": "call_total" + case.get("tag", ""), "params": params(cfg, case, N, E), "status": "ok",
          "reason": "all ops of the model, forces on", "metric": dict(us=statistics.median(walls) * 1e3, us_min=min(walls) * 1e3,
          us_max=max(walls) * 1e3, ms_per_call=statistics.median(walls), atom_steps_per_s=N / (statistics.median(walls) * 1e-3)),
          "samples": len(walls), "fidelity": None, **extra_prov(prov_extra), "ops_us": {k_: statistics.median([c[k_] for c in calls if k_ in c]) * 1e3 for k_ in sorted({k_ for c in calls for k_ in c})} if calls else {}})


def params(cfg, case, N, E):
    return dict(cfg, atoms=N, edges=E, radial=case.get("radial"), spline_tol=case.get("spline_tol"))


def extra_prov(p):
    return {"extra": {k: v for k, v in p.items()}}


def add_rates(met, k, prec):
    """TFLOP/s and roofline fractions from the nominal FLOP count (if any)."""
    fl = k.get("flops")
    if not fl:
        return
    t = met["us"] * 1e-6
    met["flops"] = fl
    met["tflops"] = fl / t / 1e12
    met["pct_peak"] = 100 * fl / t / PEAK[prec]
    if k.get("nbytes"):
        ai = fl / k["nbytes"]
        roof = min(PEAK[prec], ai * BW)
        met["bytes_min"] = k["nbytes"]
        met["roofline_tflops"] = roof / 1e12
        met["pct_roofline"] = 100 * fl / t / roof
    if k.get("flops_fwd") and met.get("us_fwd"):
        met["tflops_fwd"] = k["flops_fwd"] / (met["us_fwd"] * 1e-6) / 1e12
    if k.get("flops_bwd") and met.get("us_bwd"):
        met["tflops_bwd"] = k["flops_bwd"] / (met["us_bwd"] * 1e-6) / 1e12


# ----------------------------------------------------------------------------- mt worker
def mt_batch(cfg, model, dtype):
    import numpy as np
    import torch
    g = make_graph(cfg, float(model.r_max))
    dev = torch.device("cuda")
    at = g["atoms"]
    zs = [int(z) for z in model.atomic_numbers]
    idx = torch.as_tensor([zs.index(int(z)) for z in at.numbers], device=dev)
    node_attrs = torch.nn.functional.one_hot(idx, len(zs)).to(dtype)
    pos = g["pos"].to(dtype)
    ei = torch.stack([g["snd"].long(), g["rcv"].long()])
    sh = g["sh"].to(dtype)
    for sgn in (1.0, -1.0):  # pick the shift sign that gives edge lengths inside the cutoff
        vec = pos[ei[1]] - pos[ei[0]] + sgn * sh
        if float(vec.norm(dim=-1).max()) <= float(model.r_max) * 1.001:
            break
    shifts = sgn * sh
    N = g["N"]
    data = dict(positions=pos, node_attrs=node_attrs, edge_index=ei, shifts=shifts, unit_shifts=torch.zeros_like(shifts),
                cell=g["cell"][0].to(dtype), batch=torch.zeros(N, dtype=torch.long, device=dev),
                ptr=torch.tensor([0, N], device=dev), head=torch.zeros(1, dtype=torch.long, device=dev))
    if cfg["variant"] == "embedding":
        data["total_charge"] = torch.tensor([1.0], dtype=dtype, device=dev)
        data["total_spin"] = torch.tensor([2.0], dtype=dtype, device=dev)
    return data, g


def capture(model, data, names):
    """Run one forward and keep (args, kwargs, output) of the named submodules."""
    import torch
    store, hs = {}, []
    mods = dict(model.named_modules())
    for nm in names:
        if nm in mods:
            def hook(mod, args, kwargs, out, nm=nm):
                if nm not in store:
                    store[nm] = ([a.detach() if hasattr(a, "detach") else a for a in args],
                                 {k: (v.detach() if hasattr(v, "detach") else v) for k, v in kwargs.items()},
                                 out.detach() if hasattr(out, "detach") else (
                                     tuple(o.detach() if hasattr(o, "detach") else o for o in out) if isinstance(out, (tuple, list)) else out))
            hs.append(mods[nm].register_forward_hook(hook, with_kwargs=True))
    with torch.no_grad():
        model(dict(data), training=False, compute_force=False, compute_virials=False, compute_stress=False)
    for h in hs:
        h.remove()
    return store


def time_fb(replay, leaves, want_bwd=True):
    """replay(*leaves) -> tensor or tuple. Returns (fwd ms list, bwd ms list). CUDA events, >= 15 samples."""
    import torch

    def once(timed):
        a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        out = replay(*leaves)
        b.record()
        outs = [o for o in (out if isinstance(out, (tuple, list)) else [out]) if torch.is_tensor(o) and o.requires_grad]
        if want_bwd and outs:
            gos = [torch.ones_like(o) for o in outs]
            torch.autograd.grad(outs, [x for x in leaves if x.requires_grad], gos, allow_unused=True)
        c.record()
        c.synchronize()
        return a.elapsed_time(b), b.elapsed_time(c)
    for _ in range(3):
        once(False)
    t0 = time.perf_counter()
    once(False)
    n = n_samples(time.perf_counter() - t0)
    f, b = [], []
    for _ in range(n):
        x, y = once(True)
        f.append(x)
        b.append(y)
    return f, b


def mk_leaves(args, diff_idx):
    import torch
    out = []
    for i, a in enumerate(args):
        if torch.is_tensor(a) and a.is_floating_point() and i in diff_idx:
            out.append(a.detach().clone().requires_grad_(True))
        else:
            out.append(a)
    return out


def worker_mt(case, emit):
    import torch
    cfg, prec = case["cfg"], case["precision"]
    cueq = case["package"] == "mt-cueq"
    dtype = torch.float32 if prec == "fp32" else torch.float64
    model = build_model(cfg)
    sys.path.insert(0, str(TILING / "python"))
    fj = CACHE / f"flops-{cfg_key(cfg)}.json"
    fp = json.load(open(fj)) if fj.exists() else {"lin": 0, "elin": 0}  # written by the tm worker of the same case
    cf = conv_flops_per_edge(model)
    snz = symcon_nnz(model)
    model = model.to(dtype)
    torch.set_default_dtype(dtype)
    model = model.cuda().eval()
    if cueq:
        from mace.cli.convert_e3nn_cueq import run as to_cueq
        model = to_cueq(model, device="cuda").cuda().eval()
        model = model.to(dtype)
    data, g = mt_batch(cfg, model, dtype)
    N, E = g["N"], g["E"]
    case["atoms"], case["edges"] = N, E
    L = len(model.interactions)
    names = []
    for i in range(L):
        names += [f"interactions.{i}.{x}" for x in ("linear_up", "conv_tp", "conv_tp_weights", "linear", "skip_tp", "density_fn",
                                                    "equivariant_nonlin", "linear_down", "skip_linear")]
        names += [f"products.{i}.symmetric_contractions", f"products.{i}.linear"]
    for j in range(len(model.readouts)):
        names += [f"readouts.{j}", f"readouts.{j}.linear", f"readouts.{j}.linear_1", f"readouts.{j}.linear_2",
                  f"readouts.{j}.linear_mid"]
    names += ["radial_embedding", "radial_embedding.distance_transform", "pair_repulsion_fn", "joint_embedding"]
    mods = dict(model.named_modules())
    base = dict(package=case["package"], model=f"syn:{cfg['variant']}", device="A100-80", precision=prec,
                structure="srtio3", atoms=N, batch=1, outputs="ef", scope="graph", threads=None)
    recs = []
    done = {}

    def finish(row, kernel, per_mod, flops=None, nbytes=None, extra=None, bwd=True):
        """per_mod: list of (fwd list, bwd list) over modules; sum of medians."""
        f = sum(statistics.median(x[0]) for x in per_mod) * 1e3
        b = sum(statistics.median(x[1]) for x in per_mod) * 1e3 if bwd else None
        tot = f + (b or 0)
        mn = sum(min(x[0]) + (min(x[1]) if bwd else 0) for x in per_mod) * 1e3
        mx = sum(max(x[0]) + (max(x[1]) if bwd else 0) for x in per_mod) * 1e3
        met = dict(us=tot, us_min=mn, us_max=mx, us_fwd=f, us_bwd=b, edges_per_s=E / (tot * 1e-6),
                   ms_per_call=tot * 1e-3, atom_steps_per_s=N / (tot * 1e-6), peak_mem_mb=gpu_mem_mb())
        k = dict(flops=flops, nbytes=nbytes, flops_fwd=(extra or {}).pop("flops_fwd", None),
                 flops_bwd=(extra or {}).pop("flops_bwd", None))
        add_rates(met, k, prec)
        recs.append({**base, "row": row, "kernel": kernel, "params": params(cfg, case, N, E), "status": "ok", "reason": "",
                     "metric": met, "samples": min(len(x[0]) for x in per_mod), "fidelity": None,
                     "extra": dict(edges=E, atoms=N, peak_mem_mb=gpu_mem_mb(), **(extra or {}))})

    def fail(row, kernel, ex):
        msg = f"{type(ex).__name__}: {ex}"
        recs.append({**base, "row": row, "kernel": kernel, "params": params(cfg, case, N, E),
                     "status": "oom" if is_oom(msg) else ("unsupported" if isinstance(ex, Unsupported) else "failed"),
                     "reason": msg[:400], "metric": None, "samples": 0, "fidelity": None, "extra": dict(edges=E, atoms=N)})
        free_gpu()

    try:
        store = capture(model, data, names)
    except Exception as ex:  # capture forward OOM etc.: every row of this case fails the same way
        msg = f"{type(ex).__name__}: {ex}"
        st = "oom" if is_oom(msg) else "failed"
        for row, kernel in case["want"]:
            recs.append({**base, "row": row, "kernel": kernel, "params": params(cfg, case, N, E), "status": st,
                         "reason": "model forward (input capture): " + msg[:300], "metric": None, "samples": 0, "fidelity": None})
        for r in recs:
            r["provenance"] = {}
            emit(r)
        return
    free_gpu()
    sender, receiver = data["edge_index"][0], data["edge_index"][1]
    from mace.tools.scatter import scatter_sum
    wb = 4 if prec == "fp32" else 8

    def timed(row, kernel, fns, flops=None, nbytes=None, extra=None, bwd=True):
        """fns: list of (replay, leaves) over the layers/modules."""
        if (row, kernel) not in [tuple(w) for w in case["want"]]:
            return
        try:
            if not fns:
                raise Unsupported("module not present in this model")
            res = [time_fb(r, l, bwd) for r, l in fns]
            done[(row, kernel)] = res
            finish(row, kernel, res, flops, nbytes, extra, bwd)
        except Exception as ex:
            fail(row, kernel, ex)
        free_gpu()

    def have(*nm):
        return all(n in store for n in nm)

    # ---- K1 conv
    fns = []
    for i in range(L):
        blk = model.interactions[i]
        if not have(f"interactions.{i}.conv_tp"):
            continue
        a, kw, _ = store[f"interactions.{i}.conv_tp"]
        if hasattr(blk, "conv_fusion"):
            lv = mk_leaves(a, {0, 1, 2})
            fns.append((lambda *l, m=blk.conv_tp, ee=a[3]: m(l[0], l[1], l[2], ee), lv))
        else:
            xn = store[f"interactions.{i}.linear_up"][2]
            lv = [xn.detach().clone().requires_grad_(True), a[1].detach().clone().requires_grad_(True),
                  a[2].detach().clone().requires_grad_(True)]
            fns.append((lambda x, s, w, m=blk.conv_tp: scatter_sum(m(x[sender], s, w), receiver, 0, None, x.shape[0]), lv))
    fl_conv = sum(c[0] for c in cf) * E
    by_conv = sum(wb * (N * c[1] + E * (cfg["lmax"] + 1) ** 2 + E * c[3] + N * c[2]) for c in cf)
    timed("K1", "conv", fns, 4 * fl_conv, 3 * by_conv, dict(flops_fwd=fl_conv, flops_bwd=3 * fl_conv))
    # ---- K2 symcon
    fns = []
    for i in range(L):
        nm = f"products.{i}.symmetric_contractions"
        if have(nm):
            a, kw, _ = store[nm]
            fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
    fl_sym = 2 * cfg["C"] * sum(snz) * N
    timed("K2", "symcon", fns, 3 * fl_sym, None, dict(flops_fwd=fl_sym, flops_bwd=2 * fl_sym))
    # ---- K3 radial (radial embedding + conv weight MLPs of both layers)
    fns = []
    if have("radial_embedding"):
        a, kw, _ = store["radial_embedding"]
        fns.append((lambda *l, m=mods["radial_embedding"], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
        for i in range(L):
            nm = f"interactions.{i}.conv_tp_weights"
            if have(nm) and cfg["variant"] != "att":
                a, kw, _ = store[nm]
                fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
    timed("K3", "radial", fns)
    if ("K3", "radial+conv") in [tuple(w) for w in case["want"]] and ("K1", "conv") in done and ("K3", "radial") in done:
        finish("K3", "radial+conv", done[("K1", "conv")] + done[("K3", "radial")])
    # ---- K4 linear / element-linear
    lin_names = []
    for i in range(L):
        lin_names += [f"interactions.{i}.linear_up", f"interactions.{i}.linear", f"products.{i}.linear"]
    for j in range(len(model.readouts)):
        lin_names += [f"readouts.{j}.linear", f"readouts.{j}.linear_1", f"readouts.{j}.linear_2"]
    fns = []
    for nm in lin_names:
        if have(nm):
            a, kw, _ = store[nm]
            fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
    fl_lin = fp['lin'] * N
    timed("K4", "linear", fns, 3 * fl_lin, None, dict(flops_fwd=fl_lin, flops_bwd=2 * fl_lin))
    fns = []
    for i in range(L):
        nm = f"interactions.{i}.skip_tp"
        if have(nm):
            a, kw, _ = store[nm]
            fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
    fl_el = fp['elin'] * N
    timed("K4", "elem_linear", fns, 3 * fl_el, None, dict(flops_fwd=fl_el, flops_bwd=2 * fl_el))
    # ---- K5 density
    if cfg["variant"] in ("density", "nonlinear"):
        fns = []
        for i in range(L):
            if have(f"interactions.{i}.density_fn"):
                ed = torch.rand(E, 1, device="cuda", dtype=dtype).requires_grad_(True)
                fns.append((lambda e: scatter_sum(e, receiver, 0, None, N), [ed]))
        timed("K5", "edge_sum", fns)
        fns = []
        for i in range(L):
            nm = f"interactions.{i}.linear"
            if have(nm):
                msg = store[nm][2]
                msg = msg[0] if isinstance(msg, (tuple, list)) else msg
                m_ = msg.detach().clone().requires_grad_(True)
                rho = torch.rand(N, 1, device="cuda", dtype=dtype).requires_grad_(True)
                fns.append((lambda m, r: m / (r + 1), [m_, rho]))
        timed("K5", "node_div", fns)
    # ---- K6
    if cfg["variant"] == "nonlinear":
        fns = []
        for i in range(L):
            nm = f"interactions.{i}.equivariant_nonlin"
            if have(nm):
                a, kw, _ = store[nm]
                fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
        timed("K6", "gate", fns)
    if cfg["variant"] == "att":
        fns = []
        for i in range(L):
            nm = f"interactions.{i}.conv_tp_weights"
            if have(nm):
                a, kw, _ = store[nm]
                fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
        timed("K6", "edge_mlp", fns)
    if cfg["variant"] == "readout":
        fns = []
        for j in range(len(model.readouts)):
            nm = f"readouts.{j}"
            if have(nm):
                a, kw, _ = store[nm]
                fns.append((lambda *l, m=mods[nm], kw=kw: m(*l, **kw), mk_leaves(a, {0})))
        timed("K6", "readout", fns)
    if cfg["variant"] == "embedding" and have("joint_embedding"):
        a, kw, _ = store["joint_embedding"]
        timed("K6", "embedding", [(lambda *l, m=mods["joint_embedding"], kw=kw: m(*l, **kw), mk_leaves(a, set()))], bwd=False)
    # ---- K7
    if cfg["variant"] in ("zbl", "agnesi", "soft"):
        if have("pair_repulsion_fn"):
            a, kw, _ = store["pair_repulsion_fn"]
            timed("K7", "zbl", [(lambda *l, m=mods["pair_repulsion_fn"], kw=kw: m(*l, **kw), mk_leaves(a, {0}))])
        if have("radial_embedding.distance_transform"):
            a, kw, _ = store["radial_embedding.distance_transform"]
            timed("K7", cfg["variant"], [(lambda *l, m=mods["radial_embedding.distance_transform"], kw=kw: m(*l, **kw),
                                          mk_leaves(a, {0}))])
    hide = [tuple(h) for h in case.get("hide", [])]
    for r in recs:
        if (r["row"], r["kernel"]) in hide:
            continue
        r["provenance"] = {}
        emit(r)


# ----------------------------------------------------------------------------- driver
def provenance(pkg):
    import platform
    import torch
    import importlib.metadata as md
    p = {"node": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
         "cuda": torch.version.cuda, "affinity_cpus": len(os.sched_getaffinity(0)),
         "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "git_rev": subprocess.run(
             f"git -C {ROOT} rev-parse --short HEAD", shell=True, capture_output=True, text=True).stdout.strip(),
         "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    if torch.cuda.is_available():
        p["gpu"] = torch.cuda.get_device_name(0)
        p["driver"] = subprocess.run("nvidia-smi --query-gpu=driver_version,clocks.sm,clocks.mem --format=csv,noheader | head -1",
                                     shell=True, capture_output=True, text=True).stdout.strip()
    for name in ("mace-torch", "cuequivariance", "cuequivariance-torch", "e3nn"):
        try:
            p[name] = md.version(name)
        except Exception:
            pass
    return p


def worker(case):
    out = []

    def emit(r):
        r.setdefault("provenance", {})
        r["provenance"] = {**provenance(case["package"]), **r["provenance"]}
        print("RESULT " + json.dumps(r), flush=True)
    try:
        if case["package"] == "tm":
            worker_tm(case, emit)
        else:
            worker_mt(case, emit)
    except Exception as ex:  # noqa
        import traceback
        msg = f"{type(ex).__name__}: {ex}"
        for row, kernel in case["want"]:
            emit(dict(package=case["package"], row=row, kernel=kernel, model=f"syn:{case['cfg']['variant']}",
                      device="A100-80", precision=case["precision"], structure="srtio3", atoms=case.get("atoms", 0), batch=1,
                      outputs="ef", scope="graph", threads=None, params=params(case["cfg"], case, case.get("atoms"), case.get("edges")),
                      status="oom" if is_oom(msg) else "failed", reason=msg[:400] + " | " + traceback.format_exc()[-300:].replace("\n", " / "),
                      metric=None, samples=0, fidelity=None))


def run_case(case, timeout):
    pkg = case["package"]
    env = {**os.environ, "TM_PROFILE": "1" if pkg == "tm" else "0", "TM_GRAPH": "0", **case.get("env", {})}
    cmd = ["bash", str(HERE / "envs" / f"{ENV[pkg]}.sh"), "python", "-m", "bench.plan.kernels", "worker", json.dumps(case)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True, env=env)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return [dict(package=pkg, row=r, kernel=k, status="failed", reason=f"timeout after {timeout}s", metric=None, samples=0,
                     params=params(case["cfg"], case, None, None), precision=case["precision"], model=f"syn:{case['cfg']['variant']}",
                     device="A100-80", structure="srtio3", atoms=0, batch=1, outputs="ef", scope="graph", threads=None,
                     fidelity=None, provenance={"node": socket.gethostname()}) for r, k in case["want"]]
    recs = [json.loads(l[7:]) for l in out.splitlines() if l.startswith("RESULT ")]
    if not recs:
        tail = " | ".join((err or "").strip().splitlines()[-3:])
        st = "oom" if is_oom(err or "") else "failed"
        recs = [dict(package=pkg, row=r, kernel=k, status=st, reason=f"worker exit {proc.returncode}: {tail[:400]}", metric=None,
                     samples=0, params=params(case["cfg"], case, None, None), precision=case["precision"],
                     model=f"syn:{case['cfg']['variant']}", device="A100-80", structure="srtio3", atoms=0, batch=1,
                     outputs="ef", scope="graph", threads=None, fidelity=None, provenance={"node": socket.gethostname()})
                for r, k in case["want"]]
    return recs


def append(rec):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{rec['row']}-{rec['package']}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------- sweeps
ALL5 = [("K1", "conv"), ("K2", "symcon"), ("K3", "radial"), ("K4", "linear"), ("K4", "elem_linear")]


def time_left_min():
    try:
        out = subprocess.run("squeue -j 60765481 -h -o %L", shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
        d = 0
        if "-" in out:
            d, out = out.split("-")
        parts = [int(x) for x in out.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return int(d) * 1440 + parts[0] * 60 + parts[1] + parts[2] / 60
    except Exception:
        return 1e9


def sweep_items(name):
    """Yield (series, cfg, want, precs, pkgs, extra) in increasing-size order within a series."""
    E_N = [3, 7, 13, 30]
    if name == "k1":
        for n in E_N:
            yield ("E", dict(variant="residual", C=128, lmax=3, corr=3, n=n), ALL5, ("fp32", "fp64"), ("tm", "mt", "mt-cueq"), {})
        for lmax in (1, 2, 4):
            yield (f"L", dict(variant="residual", C=64, lmax=lmax, corr=3, n=7), ALL5, ("fp32", "fp64"), ("tm", "mt", "mt-cueq"), {})
        for C in (32, 64, 256):
            yield ("C", dict(variant="residual", C=C, lmax=3, corr=3, n=7), ALL5, ("fp32", "fp64"), ("tm", "mt", "mt-cueq"), {})
    elif name == "k2":
        w = [("K2", "symcon")]
        for n in (6, 13, 27, 58):
            yield ("nodes", dict(variant="residual", C=128, lmax=3, corr=3, n=n, r_max=3.0, avg_nn=12.0), w, ("fp32", "fp64"),
                   ("tm", "mt", "mt-cueq"), {})
        for corr in (2, 3, 4):
            for lmax in (1, 2, 3):
                yield (f"corr{corr}", dict(variant="residual", C=64, lmax=lmax, corr=corr, n=27, r_max=3.0, avg_nn=12.0), w,
                       ("fp32", "fp64"), ("tm", "mt", "mt-cueq"), {})
        for C in (32, 256):
            yield ("C", dict(variant="residual", C=C, lmax=3, corr=3, n=27, r_max=3.0, avg_nn=12.0), w, ("fp32", "fp64"),
                   ("tm", "mt", "mt-cueq"), {})
    elif name == "k3":
        modes = [("exact", None), ("spline", 1e-5), ("spline", 1e-7), ("spline", 1e-10)]
        for n in (3, 7, 13, 30, 65):
            for mode, tol in modes:
                for prec in ("fp64", "fp32"):
                    if prec == "fp32" and tol == 1e-10:
                        continue
                    yield (f"{mode}{tol}-{prec}", dict(variant="residual", C=128, lmax=3, corr=3, n=n), [("K3", "radial"), ("K3", "radial+conv")],
                           (prec,), ("tm",), dict(radial=mode, spline_tol=tol))
            for prec in ("fp32", "fp64"):
                yield ("mlp", dict(variant="residual", C=128, lmax=3, corr=3, n=n), [("K3", "radial"), ("K3", "radial+conv"), ("K1", "conv")],
                       (prec,), ("mt",), dict(hide=[["K1", "conv"]]))
        for mode, tol in modes:
            for prec in ("fp64",):
                yield (f"nb16-{mode}{tol}", dict(variant="residual", C=128, lmax=3, corr=3, n=13, nb=16),
                       [("K3", "radial"), ("K3", "radial+conv")], (prec,), ("tm",), dict(radial=mode, spline_tol=tol))
        yield ("nb16-mlp", dict(variant="residual", C=128, lmax=3, corr=3, n=13, nb=16), [("K3", "radial"), ("K3", "radial+conv"), ("K1", "conv")],
               ("fp64",), ("mt",), dict(hide=[["K1", "conv"]]))
    elif name == "k4":
        zsets = {1: (1,), 3: Z3, 8: Z8, 32: tuple(range(1, 33)), 89: tuple(range(1, 90))}
        w = [("K4", "linear"), ("K4", "elem_linear")]
        for ne, zs in zsets.items():
            yield ("elements", dict(variant="residual", C=128, lmax=3, corr=3, n=7, zs=list(zs)), w, ("fp32", "fp64"),
                   ("tm", "mt", "mt-cueq"), {})
    elif name == "k5":
        w = [("K5", "edge_sum"), ("K5", "node_div")]
        for n in E_N:
            yield ("density", dict(variant="density", C=128, lmax=3, corr=3, n=n), w, ("fp32", "fp64"), ("tm", "mt"), {})
    elif name == "k6":
        for n in (3, 7, 13):
            yield ("nonlinear", dict(variant="nonlinear", C=128, lmax=3, corr=3, n=n), [("K6", "gate")], ("fp32", "fp64"),
                   ("tm", "mt"), {})
        for n in (3, 7, 13):
            yield ("att", dict(variant="att", C=128, lmax=3, corr=3, n=n), [("K6", "edge_mlp")], ("fp32", "fp64"), ("tm", "mt"), {})
        for n in (3, 13):
            yield ("readout", dict(variant="readout", C=128, lmax=3, corr=3, n=n), [("K6", "readout")], ("fp32",), ("tm", "mt"), {})
        for n in (3, 13, 30):
            yield ("embedding", dict(variant="embedding", C=128, lmax=3, corr=3, n=n), [("K6", "embedding"), ("K6", "embedding_per_system")],
                   ("fp32",), ("tm", "mt"), {})
        for n in (2, 3, 4):
            for g in (0, 1):
                yield (f"replay{g}", dict(variant="residual", C=128, lmax=3, corr=3, n=n), [("K6", "call_total")], ("fp32", "fp64"),
                       ("tm",), dict(env={"TM_GRAPH": str(g), "TM_PROFILE": "0"}, tag=f"_graph{g}", row="K6", rows=["none"]))
    elif name == "k7":
        w = [("K7", "zbl")]
        for ne, zs in ((3, Z3), (8, Z8)):
            for var in ("zbl", "agnesi", "soft"):
                for mode in ("spline", "exact"):
                    for n in (3, 7, 13, 30):
                        if mode == "exact" and n == 30:
                            continue
                        ww = w + ([("K7", var)] if var != "zbl" else [("K7", "radial_op")])
                        yield (f"{var}-{ne}el-{mode}", dict(variant=var, C=128, lmax=3, corr=3, n=n, zs=list(zs)), ww, ("fp32",),
                               ("tm", "mt") if mode == "spline" else ("tm",), dict(radial=mode))
    else:
        raise ValueError(name)


def sweep(name, timeout, stop_min, only_pkgs=None, only_series=None, only_where=None):
    dead = set()
    for series, cfg, want, precs, pkgs, extra in sweep_items(name):
        if only_series and series not in only_series:
            continue
        if only_where and not all(cfg.get(k) == v for k, v in only_where.items()):
            continue
        for prec in precs:
            for pkg in pkgs:
                if only_pkgs and pkg not in only_pkgs:
                    continue
                key = (series, pkg, prec, extra.get("radial"), extra.get("spline_tol"))
                case = dict(package=pkg, precision=prec, cfg=cfg, want=want, rows=sorted({r for r, _ in want}))
                case.update(extra)
                if time_left_min() < stop_min or os.path.exists(HERE / "STOP"):
                    print("STOP: out of time", flush=True)
                    return
                if key in dead and name != "k4":
                    recs = [dict(package=pkg, row=r, kernel=k, status="oom", reason="not run: out of memory or failure at a smaller size of this series",
                                 metric=None, samples=0, params=params(cfg, case, None, None), precision=prec, model=f"syn:{cfg['variant']}",
                                 device="A100-80", structure="srtio3", atoms=5 * cfg["n"] ** 3, batch=1, outputs="ef", scope="graph", threads=None,
                                 fidelity=None, provenance={"node": socket.gethostname()}) for r, k in want if (r, k) not in [tuple(h) for h in extra.get("hide", [])]]
                else:
                    t0 = time.time()
                    recs = run_case(case, timeout)
                print(f"== {name} {series} {pkg} {prec} {json.dumps(cfg)} {extra}", flush=True)
                for rec in recs:
                    m = rec.get("metric") or {}
                    print(f"   {rec['row']} {rec['kernel']:22s} {rec['status']:11s} us={m.get('us', 0):12.1f} tf={m.get('tflops', 0):6.2f} {rec['reason'][:90]}", flush=True)
                    append(rec)
                if any(r["status"] in ("oom", "failed") for r in recs):
                    dead.add(key)
        # readout: TurboMACE cannot isolate it
    if name == "k6":
        for n in (3, 13):
            cfg = dict(variant="readout", C=128, lmax=3, corr=3, n=n)
            append(dict(package="tm", row="K6", kernel="readout", status="unsupported", params=cfg, precision="fp32", model="syn:readout",
                        device="A100-80", structure="srtio3", atoms=5 * n ** 3, batch=1, outputs="ef", scope="graph", threads=None,
                        reason="readout linears and activation are merged with the model's other linear/act ops in the TM_PROFILE per-op table; no single-op program was built",
                        metric=None, samples=0, fidelity=None, provenance={}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("case")
    sw = sub.add_parser("sweep")
    sw.add_argument("name")
    sw.add_argument("--timeout", type=int, default=1500)
    sw.add_argument("--stop-min", type=float, default=90)
    sw.add_argument("--pkgs", default="")
    sw.add_argument("--series", default="")
    sw.add_argument("--where", default="{}", help="json of cfg values a case must match, e.g. '{\"lmax\": 4}'")
    sw.add_argument("--prec", default="")
    r = sub.add_parser("case", help="run one case (driver side): --case '<json>'")
    r.add_argument("case")
    r.add_argument("--timeout", type=int, default=1500)
    a = ap.parse_args()
    if a.cmd == "worker":
        worker(json.loads(a.case))
    elif a.cmd == "sweep":
        sweep(a.name, a.timeout, a.stop_min, set(a.pkgs.split(",")) - {""}, set(a.series.split(",")) - {""}, json.loads(a.where))
    else:
        case = json.loads(a.case)
        t0 = time.time()
        for rec in run_case(case, a.timeout):
            m = rec.get("metric") or {}
            print(f"{rec['row']} {rec['package']:8s} {rec['precision']} {rec['kernel']:12s} {rec['status']:11s} us={m.get('us', 0):12.1f} "
                  f"tf={m.get('tflops', 0):6.2f} {rec['reason'][:100]}", flush=True)
            append(rec)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
