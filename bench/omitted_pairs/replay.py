"""Replays of fixed-cell frames in an isolated benchmark process."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

from ase import Atoms
import numpy as np
import torch

import turbomace
from turbomace import _auto_skin
from turbomace.neighbors import SkinGraphBuilder, _same_flags
from _omitted import covered


class Sparse(SkinGraphBuilder):
    def reusable(self, atoms):
        ref = self._ref
        if (ref is not None and self.skin >= .60 and 128 <= len(atoms) <= 1024
                and atoms.positions.flags.c_contiguous and len(atoms) == ref['n']
                and atoms.cell.array.tobytes() == ref['cell'].tobytes()
                and _same_flags(atoms.numbers, ref['numbers'])
                and _same_flags(atoms.pbc, ref['pbc'])
                and covered(atoms.positions, ref['pos'], ref['cell'], ref['pbc'], self.cutoff, self.skin)):
            return True
        return super().reusable(atoms)


def compare(fixture, tm, model, precision, symmetrix_json):
    case = fixture.stem
    t = np.load(fixture)
    x = t['positions']
    a = Atoms(numbers=t['numbers'], positions=x[0], cell=t['cell'], pbc=True)
    if symmetrix_json:
        from symmetrix.experimental import MACEFoundation
        from bench.compare_native import DTYPES

        sm = MACEFoundation(str(symmetrix_json), device='cuda', dtype=DTYPES[precision])
    z = a.numbers.astype(np.int32)
    cell = a.cell.array
    pbc = a.pbc
    default = _auto_skin._build_width

    def replay(key, validate=False):
        if key == 'sym':
            for xx in x[:40]:
                sm.evaluator.compute(xx, z, cell, pbc)
            times = []
            for xx in x[40:]:
                start = time.perf_counter_ns()
                sm.evaluator.compute(xx, z, cell, pbc)
                times.append((time.perf_counter_ns() - start) * 1.e-3)
            return (np.mean(times), np.median(times), 0)
        _auto_skin._build_width = default if key in ('base', 'trial') else lambda *args: float(key)
        _auto_skin.SkinGraphBuilder = Sparse if key == 'trial' else SkinGraphBuilder
        tm._auto_nl = tm._auto_probe = None
        if not validate:
            for xx in x[:40]:
                a.positions[:] = xx
                tm.compute(a)
        torch.cuda.synchronize()
        times, errors, builds, saved = [], [], 0, 0
        for xx in x if validate else x[40:]:
            a.positions[:] = xx
            before = tm._auto_nl
            start = time.perf_counter_ns()
            val = tm.compute(a)
            times.append((time.perf_counter_ns() - start) * 1.e-3)
            builds += before is not tm._auto_nl
            if validate:
                if (before is not None and before is tm._auto_nl and
                        not _auto_skin._core._skin_fixed_motion(a.positions, before._ref["pos"], before.skin)):
                    saved += 1
                fresh = tm.compute(a, skin=0.)
                errors.append([float(np.max(np.abs(val[k] - fresh[k]))) / den
                               for k, den in zip(("energy", "forces", "stress"), (len(a), 1, 1))])
        torch.cuda.synchronize()
        if validate:
            return dict(saved=saved, errors=np.max(errors, axis=0).tolist(), frames=len(errors))
        return (np.mean(times), np.median(times), builds)

    keys = ['base', 'trial', '.48', '.56', '.60', '.64', '.68', '.72', '.76', '.8', '.9', '1.']
    if symmetrix_json:
        keys = ['base', 'trial', '.72', '.8', '.9', '1.', 'sym']
    results = {k: [] for k in keys}
    rng = np.random.default_rng(178)
    try:
        replay('base')
        replay('trial')
        for _ in range(2 if symmetrix_json else 3):
            rng.shuffle(keys)
            for order in (keys, keys[::-1]):
                for k in order:
                    results[k].append(replay(k))
        val = replay('trial', validate=True)
        print('RESULT', json.dumps(dict(case=case, n=len(a), model=model, precision=precision,
              job=os.getenv('SLURM_JOB_ID'), results=results, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              torch_peak=torch.cuda.max_memory_allocated(), **val), allow_nan=False), flush=True)
    finally:
        _auto_skin.SkinGraphBuilder = SkinGraphBuilder
        _auto_skin._build_width = default


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('precision', choices=['fp32', 'mixed', 'fp64'])
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--symmetrix-json', type=Path, help='Use the long protocol and this matched model export')
    args = parser.parse_args()
    tm = turbomace.load(str(args.model), device='cuda', precision=args.precision)
    compare(args.fixture, tm, args.model.stem, args.precision, args.symmetrix_json)
