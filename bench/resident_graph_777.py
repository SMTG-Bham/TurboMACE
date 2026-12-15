"""Fixed-cell GPU list pruning and moving host positions (#777).

Run python -m bench.resident_graph_777 --model mpa0.tmace. Each timed run starts
from a new list and includes transfers, rebuilds, filtering and synchronization.
Use --profile separately with TM_PROFILE=1 for per-stage timing.
"""

import argparse
import json
import resource
import time

import numpy as np
import torch

import turbomace
import turbomace._core
from bench.ase_overhead import srtio3
from turbomace.neighbors import build_graph


class FixedCellGraph:
    """Experimental one-system CUDA graph for moving host positions, with optional device pruning (#777).

    Cell, image convention and species belong to this object. Construct a new one for a different system.
    Raw displacement is conservative at a wrap, triggering an outer rebuild. If an omitted edge was at least
    r_max + skin away at the reference, it cannot contribute until twice the largest displacement reaches
    skin. Require the entire inner shell to be covered by the outer list when pruning. Then every step
    between prunes only needs the inner displacement bound, including steps through a periodic boundary.
    """

    def __init__(self, model, atoms, outer=0.5, inner=None):
        import torch

        if not model.is_cuda or not len(atoms):
            raise ValueError("expected a CUDA model with a nonempty fixed system")
        if not 0 < outer < np.inf or (inner is not None and not 0 < inner < outer):
            raise ValueError("require 0 < inner < outer")
        self.outer, self.inner, self.cutoff = outer, inner, model.r_max
        self.cell = atoms.cell.array[None].copy()
        self.pbc = atoms.pbc[None].copy()
        self.species = torch.tensor(model.species_of(atoms.numbers), dtype=torch.int32, device=model.device)
        self.system = torch.zeros(len(atoms), dtype=torch.int32, device=model.device)
        self.device_cell = torch.tensor(self.cell[0], dtype=torch.float64, device=model.device)
        self.reference = self.filtered = None
        self.rebuilds = self.prunes = 0
        self.prep = {}

    @staticmethod
    def _valid(pos, ref, skin):
        if ref is None:
            return False
        d = pos - ref
        return np.einsum("ij,ij->i", d, d).max() < (0.5 * skin) ** 2

    def graph(self, positions):
        import torch
        from turbomace.model import Graph, next_graph_version
        from turbomace.neighbors import _cuda_nl_search

        x = np.ascontiguousarray(positions, dtype=np.float64)
        if x.shape != (len(self.species), 3):
            raise ValueError("positions must have shape (N, 3)")
        if not self._valid(x, self.filtered, self.inner or self.outer):
            if not np.isfinite(x).all():
                raise RuntimeError("nonfinite position")
            rebuild = not self.inner or not self._valid(x, self.reference, self.outer - self.inner)
            pos = torch.as_tensor(x, device=self.species.device)
            if rebuild:
                s, r, img = _cuda_nl_search(pos, self.cell, self.pbc, self.cutoff + self.outer,
                                            self.system.long(), prep=self.prep)
                edges = s, r, img.double() @ self.device_cell
            else:
                edges = self.edges
            s, r, shift = edges
            if self.inner:
                d = pos.index_select(0, r).sub_(pos.index_select(0, s)).add_(shift)
                keep = (d.square_().sum(1) <= (self.cutoff + self.inner) ** 2).nonzero().flatten()
                s, r, shift = (a.index_select(0, keep) for a in edges)
            self.active = Graph(x, self.species, self.system, s, r, shift, 1, next_graph_version())
            self.edges = edges
            self.filtered = x.copy()
            self.prunes += int(self.inner is not None)
            if rebuild:
                self.reference = self.filtered
                self.rebuilds += 1
        self.active.positions = x
        return self.active


def _pairs(graph, inv, cutoff=None):
    """Return sorted directed atom and image keys, preserving multiplicity."""
    def host(x):
        return x.cpu().numpy() if torch.is_tensor(x) else x

    s, r, shifts = map(host, (graph.sender, graph.receiver, graph.shifts))
    images = np.rint(shifts @ inv).astype(int)
    keys = np.column_stack((s, r, images))
    if cutoff is not None:
        d = graph.positions[r] - graph.positions[s] + shifts
        keys = keys[np.linalg.norm(d, axis=1) < cutoff]
    return sorted(map(tuple, keys))


def _errors(result, ref, tol):
    errors = {}
    for key, gold in ref.items():
        err = float(np.max(np.abs(result[key] - gold)) / max(1., np.max(np.abs(gold))))
        assert err < tol, (key, err)
        errors[key] = err
    return errors


def _directions(n, seed):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def check(model, precision, n):
    a = srtio3(n)
    a.cell[1, 0] = .33
    inv = np.linalg.inv(a.cell.array)
    g = FixedCellGraph(model, a, outer=.5, inner=.14)
    start = a.positions.copy()
    v = _directions(len(a), 123)
    errors, pairs = {}, 0
    for i in range(36):
        x = start + v * (.015 * i)
        if i >= 21:
            x[0] += a.cell[0]
        a.positions = x
        ref, *_ = build_graph([a], model.r_max, model.species_of)
        active = g.graph(x)
        assert _pairs(ref, inv) == _pairs(active, inv, model.r_max), (n, i)
        pairs += len(ref.sender)
        gold = model.compute_graph(ref, forces=True, virial=True)
        out = model.compute_graph(active, forces=True, virial=True)
        for key, err in _errors(out, gold, 1e-4 if precision == 'fp32' else 1e-10).items():
            errors[key] = max(errors.get(key, 0), err)
    for bad in (np.nan, np.inf):
        x[2, 0] = bad
        try:
            g.graph(x)
        except RuntimeError:
            continue
        raise AssertionError("nonfinite position accepted")
    print(json.dumps(dict(precision=precision, atoms=len(a), frames=36, rebuilds=g.rebuilds,
                          prunes=g.prunes, pairs=pairs, errors=errors)), flush=True)


def benchmark(model, n, profile):
    a = srtio3(n)
    v = _directions(len(a), 44)
    count = 4 if profile else 64
    frames = [a.positions + v * (.14 * np.sin(.092 * i)) for i in range(count)]
    modes = dict(outer=(.5, None), pruned14=(.5, .14), direct14=(.14, None))
    reference = {}
    for it in range(1 if profile else 2):
        for name in (reversed(modes) if it else modes):
            args = modes[name]
            if not profile:
                warm = FixedCellGraph(model, a, *args)
                for x in frames[:8]:
                    model.compute_graph(warm.graph(x), forces=True, virial=True)
                del warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            samples, saved = [], {}
            print('mode', name, 'round', it, flush=True)
            start = time.perf_counter()
            graph = FixedCellGraph(model, a, *args)
            for i, x in enumerate(frames):
                t = time.perf_counter_ns()
                out = model.compute_graph(graph.graph(x), forces=True, virial=True)
                samples.append((time.perf_counter_ns() - t) * 1e-6)
                if i in (0, 7, 24, 63):
                    saved[i] = out
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
            if not reference:
                reference = saved
            errors = {i: _errors(y, reference[i], 1e-4) for i, y in saved.items()}
            print(json.dumps(dict(name=name, n=len(a), round=it, ms=wall*1000/count,
                                  median=float(np.median(samples)), atoms_s=len(a)*count/wall,
                                  rebuilds=graph.rebuilds, prunes=graph.prunes, errors=errors,
                                  peak_torch_bytes=torch.cuda.max_memory_allocated(),
                                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  samples=samples)), flush=True)
            del graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    print(turbomace._core.__file__, torch.cuda.get_device_name(), flush=True)
    if not args.profile:
        for prec in ("fp64", "fp32"):
            model = turbomace.load(args.model, device="cuda", precision=prec)
            for n in (2, 4):
                check(model, prec, n)
            del model
    benchmark(turbomace.load(args.model, device="cuda", precision="fp32"), 20, args.profile)


if __name__ == "__main__":
    main()
