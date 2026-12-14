"""CUDA experiment for exact repeated environments, two-hop MACE only (#788).

Linux, NVIDIA CUDA, fp64 MACE-MP-0 medium, a single local structure,
no auxiliary heads, halo, tiling, dispersion or global operators. From the
checkout root on an SM100 GPU (change the architecture on other GPUs)::

    mkdir -p build
    nvcc -O3 -std=c++17 -arch=sm_100 -Xcompiler=-fPIC --shared bench/graph_lift_788.cu -o build/lift788six.so
    python -m bench.repeated_788 --model /path/to/mp0_medium.tmace

This benchmark transposes a symmetric CUDA search in sender order. Only
exact directed vectors on the 1/64 angstrom grid qualify. Rows longer
than 64, repeated displacement vectors, off-grid cases, N > 65535, empty
edge lists, >=90% distinct first labels and >=50% distinct final labels
fall back to the full graph. Checking an ineligible graph has measurable
cost. Small disordered cells can be slower. Each timed call includes the
CUDA neighbor search, weight transfer through the host API, device force
lift and output copies. Six refinements are specific to this two-interaction
architecture. Run with TM_PROFILE=1 and --profile for per-op timings.
"""
import argparse
import ctypes
from functools import lru_cache
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk

import turbomace as tm
import turbomace._core
from turbomace.neighbors import _cuda_nl_search


@lru_cache(maxsize=1)
def _kernel():
    lib = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / 'build/lift788six.so'))
    fn = lib.classify
    fn.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 13
    fn.restype = ctypes.c_int
    return fn


_EMPTY = np.zeros(0, np.float64)


def _classes(pos, species, receiver, sender, shift):
    """Return exact classes of the six-round refinement or a full-graph decision."""
    n = len(pos)
    if n > 65535 or not len(sender):
        return None, [0]
    ids = torch.arange(n + 1, dtype=torch.int32, device=pos.device)
    off = torch.searchsorted(receiver, ids, out_int32=True)
    cap = 1 << (2 * n).bit_length()
    slots = torch.empty(cap, dtype=torch.int32, device=pos.device)
    status = torch.zeros(7, dtype=torch.int32, device=pos.device)
    direction, nbr = (torch.empty_like(sender) for _ in range(2))
    temp, label, fourth = (torch.empty_like(species) for _ in range(3))
    pack = (off, sender, pos, shift, species, direction, nbr, slots, temp, label, fourth, status)
    rc = _kernel()(n, cap, *(x.data_ptr() for x in pack), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"CUDA error {rc}")
    info = status.tolist()
    if info[0] or 10 * info[1] >= 9 * n or 2 * info[6] >= n:
        return None, info

    # The two-hop network computes site energies. Translating every site in
    # a four-round class as a group makes each edge depend on the labels of
    # both endpoints. Two further rounds preserve that labelled dependency
    # tree out to radius two, including the affine edge perturbation for
    # strain. Each sixth-round class therefore needs only one real row,
    # avoiding high-degree fractional records at the defect boundary.
    # Canonicalize the representative chosen by atomicCAS to the lowest original ID.
    owners = torch.full_like(label, n)
    owners.scatter_reduce_(0, label.long(), ids[:-1], 'amin')
    roots, inv, size = torch.unique(owners.index_select(0, label), sorted=True,
                                    return_inverse=True, return_counts=True)
    # Keep one actual row of each sixth-round class. Its sources have
    # equivalent fifth-round labels. Compress the second hop there, too.
    select = (owners.index_select(0, label) == ids[:-1]).index_select(0, receiver).nonzero().flatten()
    src = inv.index_select(0, nbr.index_select(0, select)).int()
    dst = inv.index_select(0, receiver.index_select(0, select)).int()
    keys = direction.index_select(0, select)
    vec = torch.stack([((keys >> bit) & 1023) - 512 for bit in (20, 10, 0)], 1).double() / 64
    nw = size.double()
    ew = torch.ones_like(src, dtype=torch.float64)
    q = pos.new_zeros((len(roots), 3))
    group = fourth.index_select(0, roots)
    mass = nw.new_zeros(n).index_add_(0, group, nw)
    inputs = (q, species.index_select(0, roots), torch.zeros_like(roots), src, dst, vec)
    return (inputs, nw, ew, inv, group, mass, fourth), info


_MP0_OPS = ("embed radial elem_linear linear conv linear symcon linear add elem_linear "
            "linear conv linear symcon linear add linear linear act linear energy").split()


def evaluate(model, atoms, compress):
    """Evaluate a single supported structure, with no cached labels or graph.

    Restrict to the tested two-interaction MACE-MP-0 execution shape. All
    intersite dependencies are through the two convolutions. Each atomic
    force sees at most two reverse hops and two forward hops. Equal depth-four
    trees thus imply equal forces, recovered by averaging the gradient of
    their joint translation. Node energies are unweighted at the native API.
    """
    if (not model.is_cuda or not len(atoms) or model.r_max != 6 or model.dispersion is not None
            or model.takes_system_inputs or model.engine.alchemical or model.precision != "fp64"
            or torch.cuda.current_device() != torch.device(model.device).index
            or [op.op for op in model.program.ops] != _MP0_OPS):
        raise ValueError("requires the local two-interaction MP-0 model on CUDA without auxiliary terms")
    cell, pbc = atoms.cell.array.copy()[None], atoms.pbc.copy()[None]
    d = model.device
    x = torch.as_tensor(atoms.positions, dtype=torch.float64, device=d).contiguous()
    species = torch.as_tensor(model.species_of(atoms.numbers), dtype=torch.int32, device=d)
    sy = torch.zeros_like(species)
    s, r, img = _cuda_nl_search(x, cell, pbc, model.r_max, sy.long())
    shift = img.double() @ torch.as_tensor(cell[0], device=d)
    inputs = (x, species, sy, s, r, shift)
    info = []
    result = None
    if compress and len(s) < 2**29:
        # Full symmetric search in sender order. Its transpose, with opposite
        # image indices, is a receiver-ordered representation of the same edges.
        result, info = _classes(x, species, s, r, shift)
    if result is not None:
        inputs, nw, ew, inv, group, mass, fourth = result
        model.engine.set_alchemical_weights(nw.cpu().numpy(), ew.cpu().numpy())
    try:
        out = model.compute_torch(*inputs, 1, version=-1, forces=True, virial=True, node_energy=True,
                                  check_geometry=True)
        if result is not None:
            total = torch.zeros_like(x).index_add_(0, group, out["forces"])
            out["forces"] = total.index_select(0, fourth) / mass.index_select(0, fourth)[:, None]
            out["node_energy"] = out["node_energy"].index_select(0, inv)
        values = {key: v.cpu().numpy() for key, v in out.items()}
    finally:
        if result is not None:
            model.engine.set_alchemical_weights(_EMPTY, _EMPTY)
    return values, dict(n=len(x), edges=len(s), classes=len(inputs[0]), records=len(inputs[3]), rounds=info)


def structure(n, mode):
    a = bulk("Si", "diamond", a=5.4375, cubic=True) * n
    k = np.argmin(np.linalg.norm(a.positions - a.cell.array.sum(0)/2, axis=1))
    if mode == "surface":
        a.pbc[2] = False
    if mode == "vacancy":
        del a[int(k)]
    if mode == "moved":
        a.positions[k] += np.array([8, -4, 2]) / 64
    if mode == "rattle":
        a.positions += np.random.default_rng(123).integers(-2, 3, size=a.positions.shape) / 64
    if mode == "offgrid":
        a.positions[k, 0] += 1e-6
    if mode == "doped":
        a.numbers[k] = 6
    return a


def check(model, case, a):
    full, _ = evaluate(model, a, False)
    lifted, stats = evaluate(model, a, True)
    errors = {k: float(np.max(np.abs(v - lifted[k]))) for k, v in full.items()}
    limits = dict(energy=len(a) * 1e-10, node_energy=1e-10, forces=1e-10, dE_dstrain=len(a) * 1e-10)
    print(json.dumps(dict(case=case, errors=errors, **stats)), flush=True)
    assert all(err < limits[k] for k, err in errors.items()), errors
    return lifted, stats


def validate(model):
    # Repeated unlike species and a sheared cell. Primitive images overlap
    # within the cutoff and one small displacement breaks a force class.
    motif = structure(1, 'perfect')
    motif.numbers[1] = 6
    motif.positions[2] += np.array([1, -3, 2]) / 64.
    motif.cell[1, 0] += .125
    a = motif * 3
    y, stats = check(model, 'skew-C-Si', a)
    assert stats['classes'] < len(a) and stats['classes'] <= len(motif)
    i, axis = np.unravel_index(np.abs(y['forces']).argmax(), y['forces'].shape)
    energies = []
    step = 1.e-4
    for sign in (-1, 1):
        b = a.copy()
        b.positions[i, axis] += sign * step
        displaced, info = evaluate(model, b, True)
        assert info['classes'] == len(b)  # off the exact grid
        energies.append(displaced['energy'][0])
    fd = (energies[0] - energies[1]) / (2 * step)
    force = y['forces'][i, axis]
    print(json.dumps(dict(fd=float(fd), force=float(force), abs_err=float(abs(force - fd)))), flush=True)
    assert abs(force - fd) < 2.e-5
    # Species, topology, positions and periodic wrapping are rebuilt on each call.
    a.numbers[2] = 6
    check(model, 'species-change', a)
    a.positions[0] += a.cell[1]
    check(model, 'periodic-wrap', a)
    del a[3]
    check(model, 'atom-removed', a)
    _, stats = check(model, 'offgrid', structure(5, 'offgrid'))
    assert stats['rounds'][0] & 2
    repeated = structure(2, 'perfect')
    repeated.positions[0] += repeated.cell[0]
    _, stats = check(model, 'wrapped-images', repeated)
    assert stats['classes'] == 2
    dense = structure(2, 'perfect')
    dense.set_cell(dense.cell * 0.75, scale_atoms=True)
    _, stats = check(model, 'over-degree', dense)
    assert stats['rounds'][0] & 1
    check(model, 'tiny-images', structure(1, 'perfect'))


def time_case(model, n, case):
    a = structure(n, case)
    _, stats = check(model, case, a)
    if case == 'rattle':
        assert stats['rounds'][1] == len(a) and not any(stats['rounds'][2:])
    if n >= 16 and case != 'rattle':
        assert stats['classes'] < len(a)
    modes = ['full', 'lift']
    if case == 'perfect':
        modes += ['known-period']
        unit = structure(1, case)

    def run(mode):
        if mode == 'known-period':
            out = evaluate(model, unit, False)[0]
            count = n**3
            return {k: np.tile(v, (count,) + (1,) * (v.ndim - 1))
                    if k in ('forces', 'node_energy') else v * count for k, v in out.items()}
        return evaluate(model, a, mode == 'lift')[0]

    if 'known-period' in modes:
        ref, period = run('full'), run('known-period')
        assert all(np.allclose(period[k], v, rtol=1e-10, atol=1e-7) for k, v in ref.items())
    for it in range(2):
        for mode in (reversed(modes) if it else modes):
            for _ in range(5):
                run(mode)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(16):
                start = time.perf_counter_ns()
                run(mode)
                torch.cuda.synchronize()
                times.append((time.perf_counter_ns() - start)*1e-6)
            print(json.dumps(dict(case=case, n=len(a), mode=mode, round=it,
                                  ms=float(np.median(times)), samples=times,
                                  peak_torch_bytes=torch.cuda.max_memory_allocated(),
                                  device_used_MiB=(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0])//1048576,
                                  peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='../mp0_medium.tmace')
    p.add_argument('--profile', action='store_true')
    args = p.parse_args()
    print(tm._core.__file__, torch.cuda.get_device_name(), flush=True)
    model = tm.load(args.model, device='cuda', precision='fp64')
    if args.profile:
        a = structure(19, 'vacancy')
        for compress in (False, True):
            print("profile", compress, flush=True)
            for _ in range(4):
                evaluate(model, a, compress)
        return
    validate(model)
    for n, case in [(19, 'vacancy'), (19, 'moved'), (19, 'perfect'), (16, 'surface'),
                    (16, 'vacancy'), (11, 'vacancy'), (10, 'moved'), (5, 'rattle'), (16, 'rattle')]:
        time_case(model, n, case)


if __name__ == '__main__':
    main()
