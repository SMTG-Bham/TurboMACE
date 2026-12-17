"""Benchmark only. Evaluate the cost of a stricter per-system Verlet reuse test.

Build the standalone kernel for the test device, then run with an MP-0 medium model.

    nvcc -O3 -arch=sm_80 -shared -Xcompiler=-fPIC bench/skin_stretch.cu -o stretch.so
    python -m bench.skin_stretch --model mp0_medium.tmace --rounds 6

Only these fully periodic, float64 MD and relaxation fixtures use the candidate.
No installed module is changed. Replays still pay the fused integrator's existing
bound and overwrite its decision in the same graph before the ordinary host read.
"""

import argparse
import contextlib
import ctypes as C
import itertools
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from ase import units
from ase.build import bulk

from turbomace import load
from turbomace.md import CRescale, Langevin, MD, NPT, NVE
from turbomace.md import driver as md
from turbomace.neighbors import batched_neighbor_list, image_shifts, skin_bound, skin_reference
from turbomace.relax import ExpCell, NoCell, Relaxation
from turbomace.relax import driver as relax

MODES = ("current", "translation", "stretch")
ADAPTIVE = ("current", "adaptive-translation", "adaptive-stretch")


class Bound:
    def __init__(self, library, mode):
        self.run = C.CDLL(str(Path(library).resolve())).run_bound
        self.run.argtypes = [C.c_void_p] * 7 + [C.c_int, C.c_int, C.c_double, C.c_int, C.c_void_p]
        self.run.restype = C.c_int
        self.stretch = mode == "stretch"

    def launch(self, pos, anchor, system, radius, cell, inv=None, old=None):
        # All arrays stay on the PyTorch stream, including during capture.
        if not (pos.is_cuda and pos.dtype == torch.float64 and pos.shape == anchor.shape == (len(pos), 3)
                and system.shape == (len(pos),) and system.dtype == torch.int64
                and 0 < len(pos) < 2**29 and cell.shape == (len(cell), 3, 3) and len(cell) > 0):
            raise ValueError("unexpected benchmark layout")
        arrays = [pos, anchor, system, inv, old, cell]
        if any(a is not None and (a.device != pos.device or a.dtype != (system.dtype if a is system else pos.dtype))
               for a in arrays):
            raise ValueError("unexpected benchmark device or dtype")
        if inv is not None and not (inv.shape == old.shape == cell.shape):
            raise ValueError("incompatible cells")
        out = pos.new_empty(len(cell))
        keep = [a.contiguous() if a is not None else None for a in arrays]
        code = self.run(*(a.data_ptr() if a is not None else None for a in keep), out.data_ptr(),
                        len(pos), len(cell), radius, self.stretch, torch.cuda.current_stream(pos.device).cuda_stream)
        if code:
            raise RuntimeError(f"CUDA launch failed ({code})")
        return out.view(()) if len(cell) == 1 else out.amax()

    def __call__(self, pos, cell, ref, list_cutoff, fixed_cell=False, *, full_pbc=True):
        if not full_pbc or ref["mode"] != "strain" or not len(pos):
            return skin_bound(pos, cell, ref, list_cutoff, fixed_cell=fixed_cell)
        sys = ref["system"]
        anchor = torch.einsum("ni,nij->nj", ref["frac"], cell[sys])
        return self.launch(pos, anchor, sys, list_cutoff, cell, ref["cinv"], ref["cell"])


@contextlib.contextmanager
def variant(library, mode):
    adaptive = mode.startswith("adaptive-")
    bound = Bound(library, mode.removeprefix("adaptive-"))
    counts = {"pre": 0, "alternate": 0}

    class Graph(md.StepGraph):
        previous_failure = -100
        switched = False
        blocked = False

        previous_rebuild = None

        def begin(self, b):
            self.start = b.step
            previous = self.nl_version
            super().begin(b)
            if adaptive and not self.var_cell and not b.fix_com and previous != self.nl_version:
                # With an explicit boost the ordinary planner often predicts every
                # rebuild correctly. Use list version changes, never a device read.
                if self.previous_rebuild is not None:
                    self._observe(b, self.start)
                self.previous_rebuild = self.start

        def restore(self, b, j):
            super().restore(b, j)
            if adaptive and self.var_cell:
                self._observe(b, self.start + j + 1)

        def _observe(self, b, step):
            if self.blocked:
                return
            # Require two rollbacks or rebuilds within 16 steps.
            frequent = step - self.previous_failure <= 16
            self.previous_failure = step
            if not frequent:
                return
            if self.switched:
                # If rollbacks persist, abandon the extra graph for this batch.
                self.pre_g = self.original
                self.switched, self.blocked = False, True
            elif all(item.pbc.all() for item in b.items):
                self.original = self.pre_g
                self.switched = True
                self.pre_g = self._capture(self._pre)

        def _pre(self):
            super()._pre()
            if self.switched or (not adaptive and mode != "current"):
                b = self.b
                extra = (self.cinv, self.cell0) if self.var_cell else ()
                value = bound.launch(b.pos, self.anchor, b.system, self.r_list, b.cell, *extra)
                self.chk[:, 0].index_copy_(0, self.slot - 1, value.view(1))

        def pre(self):
            counts["pre"] += 1
            counts["alternate"] += int(self.switched)
            super().pre()

    fn = skin_bound if adaptive or mode == "current" else bound
    with patch.dict(os.environ, TM_MD_STRETCH="0"), patch.object(md, "StepGraph", Graph), patch.object(md, "skin_bound", fn), patch.object(relax, "skin_bound", fn):
        yield counts


class Imposed(CRescale):
    """Artificial motion stress test, not a physical ensemble."""

    def __init__(self, kind):
        super().__init__(tau=500., compressibility=0.01)
        self.kind = kind

    def apply(self, st, stage):
        super().apply(st, stage)
        if self.kind == "translation":
            st.pos[:, 0].add_(0.04)
            return

        def matrix():
            f = np.eye(3)
            if self.kind == "rotation":
                c, s = math.cos(0.01), math.sin(0.01)
                f[:2, :2] = [[c, -s], [s, c]]
            else:
                f[0, 1] = 0.0008
            return torch.as_tensor(f, device=st.pos.device)

        f = st.cached("imposed_matrix", matrix)
        st.pos.copy_(st.pos @ f)
        st.vel.copy_(st.vel @ f)
        st.set_cell(st.cell @ f, st.volume)


def systems():
    structures = [bulk("Si", "diamond", a=5.48, cubic=True) * reps for reps in ((4, 4, 2), (2, 2, 2))]
    for i, at in enumerate(structures):
        at.rattle(0.035, seed=960+i)
    return structures


def run(model, structures, case, n, skin=0.5):
    if case.startswith("relax"):
        driver = Relaxation(model, cell=ExpCell() if case == "relax-cell" else NoCell(), skin=skin)
        return driver.run(structures, steps=n, fmax=1.e-8, return_stats=True)
    bar = CRescale(tau=500., compressibility=0.01) if case == "npt" else Imposed(case)
    if case == "drift":
        # Two independently translating NVE solids with finite initial momentum.
        # Add the boost once. No coordinate transform or velocity reset in the loop.
        rng = np.random.default_rng(960)
        for a, speed in zip(structures, [0.04, -0.03]):
            sigma = np.sqrt(units.kB * 350. / a.get_masses())
            v = rng.normal(size=(len(a), 3)) * sigma[:, None]
            v[:, 0] += speed / units.fs
            a.set_velocities(v)
    ensemble = NVE() if case in ("fixed", "drift") else NPT(Langevin(0.02), bar)
    driver = MD(model, ensemble=ensemble, timestep=1., seed=960, skin=skin, log_interval=32, fix_com=case != "drift")
    return driver.run(structures, steps=n, temperature=350, return_stats=True)


def time_one(args, model, case, mode, n):
    structures = systems()
    with variant(args.lib, mode) as counts:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        result, stats = run(model, structures, case, n)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
    assert all(not r.failed for r in result)
    if not case.startswith("relax"):
        assert counts["pre"] > 0, "step graphs were bypassed"
    return dict(case=case, mode=mode, elapsed=elapsed, steps=stats.steps, rebuilds=stats.rebuilds,
                syncs=stats.host_syncs, graph_pre=counts["pre"], alternate=counts["alternate"], undo=getattr(stats, "replays", 0),
                torch_peak=torch.cuda.max_memory_allocated(), atom_steps_s=sum(len(a)*r.steps for a, r in
                                                                            zip(structures, result)) / elapsed)


def validate(args, model):
    # Two systems with different cell transforms and unrelated translations.
    rng = np.random.default_rng(960)
    atoms = systems()
    device = "cuda"
    cell = torch.tensor(np.stack([a.cell.array for a in atoms]), device=device)
    pos = torch.tensor(np.vstack([a.positions for a in atoms]), device=device)
    sys = torch.tensor(np.repeat([0, 1], [len(a) for a in atoms]), device=device)
    species = torch.tensor(model.species_of(np.concatenate([a.numbers for a in atoms])),
                           dtype=torch.int32, device=device)
    pbc = torch.ones((2, 3), dtype=torch.bool, device=device)
    radius = model.r_max + 0.5
    ref = skin_reference(pos, cell, pbc, sys)

    def graph(x, c, r):
        return batched_neighbor_list(x, c, pbc, r, sys, 2, compact=True)

    def active(g, x, c):
        s, r, es, shift = g
        delta = x[r.long()] - x[s.long()] + image_shifts(shift, c, es)
        hit = torch.linalg.vector_norm(delta, dim=-1) < model.r_max
        return sorted(map(tuple, torch.cat((s[:, None], r[:, None], shift), 1)[hit].cpu().tolist()))

    def evaluate(g, x, c):
        s, r, _, shift = g
        return model.compute_torch(x, species, sys.int(), s, r, shift, 2, cells=c)

    initial = graph(pos, cell, radius)
    peak = dict(energy=0., forces=0., dE_dstrain=0.)
    ncheck = 0
    for mode in MODES[1:]:
        rule = Bound(args.lib, mode)
        accepted = 0
        for i in range(64):
            theta = rng.uniform(-0.25, 0.25) if i % 2 else rng.uniform(-0.01, 0.01)
            u, v = np.cos(theta), np.sin(theta)
            f = np.array([[[u, v, 0], [-v, u, 0], [0, 0, 1]], np.eye(3)])
            f += rng.normal(0., 0.008, size=f.shape)
            c = cell @ torch.tensor(f, device=device)
            affine = torch.einsum("ni,nij->nj", ref["frac"], c[sys])
            offset = rng.normal(size=(2, 3))
            dx = torch.tensor(rng.normal(0., 0.018, size=pos.shape), device=device)
            x = affine + dx + torch.tensor(offset, device=device)[sys]
            result = float(rule(x, c, ref, radius))
            exact = []
            for j in range(2):
                d = dx[sys == j].cpu().numpy()
                pair = np.sort(np.linalg.norm(d - d.mean(0), axis=-1))[-2:].sum()
                strain = max(0., 1. - np.linalg.svd(f[j], compute_uv=False)[-1]) if mode == "stretch" else (
                    np.linalg.norm(f[j] - np.eye(3)))
                exact.append(pair + radius * strain)
            assert max(exact) - 1.e-11 <= result <= max(exact) + 1.e-7, (result, exact)
            if result >= 0.5:
                continue
            accepted += 1
            if accepted <= 8:
                fresh = graph(x, c, model.r_max)
                assert active(initial, x, c) == active(fresh, x, c)
                a, b = evaluate(initial, x, c), evaluate(fresh, x, c)
                for key in peak:
                    err = float((a[key] - b[key]).abs().max())
                    assert err < 1.e-9, (mode, i, key, err)
                    peak[key] = max(peak[key], err)
                ncheck += 1
        assert accepted >= 8

        # A self-image absent from the initial list moves within the model cutoff.
        small = torch.eye(3, device=device, dtype=pos.dtype)[None] * (radius + 0.1)
        tiny = pos[:1] * 0.
        old = skin_reference(tiny, small, pbc[:1], sys[:1])
        compressed = small.clone()
        compressed[0, 0, 0] = model.r_max - 0.1
        before = batched_neighbor_list(tiny, small, pbc[:1], radius, sys[:1], 1, compact=True)
        after = batched_neighbor_list(tiny, compressed, pbc[:1], model.r_max, sys[:1], 1, compact=True)
        assert not len(before[0]) and sorted(after[3].tolist()) == [[-1, 0, 0], [1, 0, 0]]
        assert float(rule(tiny, compressed, old, radius)) >= 0.5
        for bad in (float("nan"), float("inf")):
            assert not float(rule(pos * bad, cell, ref, radius)) < 0.5
            assert not float(rule(pos, cell * bad, ref, radius)) < 0.5
        ill = cell.clone()
        ill[0, 0, 0] *= 1.e-9
        assert float(rule(pos, ill, skin_reference(pos, ill, pbc, sys), radius)) >= 0.5
        wrapped = pos.clone()
        wrapped[0] += cell[0, 0]
        assert float(rule(wrapped, cell, ref, radius)) >= 0.5
        partial = pbc.clone()
        partial[0, 2] = False
        slab = skin_reference(pos, cell, partial, sys)
        assert rule(wrapped, cell, slab, radius, full_pbc=False) == skin_bound(wrapped, cell, slab, radius)

        # Force overly long speculative chunks so every run has to roll back.
        def long_chunk(last, step, bound, vmax, cfg):
            return (step, bound, step if bound == 0.0 else last[2]), 1 << 20

        for case in ("fixed", "npt"):
            with variant(args.lib, mode), patch.dict(os.environ, TM_MD_SYNC="1"):
                control, _ = run(model, systems(), case, 48, 0.12)
            with variant(args.lib, mode), patch.dict(os.environ, TM_MD_SYNC="16"), patch.object(
                    md, "_plan_chunk", long_chunk):
                trial, stats = run(model, systems(), case, 48, 0.12)
            assert stats.replays and stats.graph_chunks and all(not a.failed for a in control + trial)
            for a, b in zip(control, trial):
                np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, atol=1.e-10, rtol=0.)
                np.testing.assert_allclose(a.atoms.cell.array, b.atoms.cell.array, atol=1.e-10, rtol=0.)
                np.testing.assert_allclose(a.energy, b.energy, atol=1.e-9, rtol=0.)
            print(json.dumps(dict(case=case, mode=mode, rollback_checks=stats.replays)))
    # Check the selective switch across a real rollback and the fallback when
    # translation alone cannot handle rotation. Compare final states against
    # a one-step reference and recompute every output from fresh image tuples.
    if args.adaptive:
        for case in ("translation", "rotation", "drift"):
            with variant(args.lib, "current"), patch.dict(os.environ, TM_MD_SYNC="1"):
                control, _ = run(model, systems(), case, 48)
            for mode in ADAPTIVE[1:]:
                with variant(args.lib, mode) as counts, patch.dict(os.environ, TM_MD_SYNC="16"):
                    trial, stats = run(model, systems(), case, 48)
                assert all(not a.failed for a in control + trial)
                assert counts["alternate"] and (case == "drift" or stats.replays >= 2)
                outputs = []
                for results in (control, trial):
                    x = torch.tensor(np.vstack([a.atoms.positions for a in results]), device=device)
                    c = torch.tensor(np.stack([a.atoms.cell.array for a in results]), device=device)
                    outputs.append(evaluate(graph(x, c, model.r_max), x, c))
                for a, b in zip(control, trial):
                    np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, atol=1.e-10, rtol=0.)
                    np.testing.assert_allclose(a.atoms.cell.array, b.atoms.cell.array, atol=1.e-10, rtol=0.)
                for key in peak:
                    diff = float((outputs[0][key] - outputs[1][key]).abs().max())
                    assert diff < 1.e-9, (mode, case, key, diff)
                    peak[key] = max(peak[key], diff)
    print(json.dumps(dict(accepted_checked=ncheck, peak_errors=peak)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", default="stretch.so")
    p.add_argument("--model", required=True)
    p.add_argument("--count-replays", action="store_true", help="extra untimed CUDA graph replay audit")
    p.add_argument("--adaptive", action="store_true", help="switch after frequent variable-cell rollbacks or fixed-cell rebuilds")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--cases", nargs="+", default="fixed npt rotation translation shear drift relax-fixed relax-cell".split())
    args = p.parse_args()
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__)))
    model = load(args.model, device="cuda", precision="fp64", elements=[14])
    validate(args, model)
    modes = ADAPTIVE if args.adaptive else MODES
    for case in args.cases:
        n = min(args.steps, 36) if case.startswith("relax") else args.steps
        for mode in modes:
            time_one(args, model, case, mode, min(n, 16))
        if args.count_replays:
            original = torch.cuda.CUDAGraph.replay

            def traced(graph):
                nonlocal calls
                calls += 1
                return original(graph)

            for mode in modes:
                calls = 0
                with patch.object(torch.cuda.CUDAGraph, "replay", traced):
                    row = time_one(args, model, case, mode, n)
                print(json.dumps(dict(case=case, mode=mode, python_replays=calls,
                                      pre=row["graph_pre"], alternate=row["alternate"])), flush=True)
        for repeat, order in enumerate(itertools.islice(itertools.cycle(itertools.permutations(modes)), args.rounds)):
            for mode in order:
                print(json.dumps(dict(repeat=repeat, **time_one(args, model, case, mode, n))), flush=True)


if __name__ == "__main__":
    main()
