"""Phonons along a band path from the primitive cell's graph (turbomace.bloch, #783) against supercell phonons.

``python -m bench.phonon_bloch MODEL.tmace [--device cuda] [--supercells 2 3 4 5] [--points 60]``

For each structure (diamond Si, cubic SrTiO3, and with ``--structures srtio3-triclinic`` SrTiO3 without symmetry:
a sheared cell with unequal axes and every atom off its site), times ``turbomace.bloch.dynamical_matrices`` on a band path (exact at
every point, from the reference executor; with ``--mesh M`` on a Gamma-centred M x M x M grid instead), and ``Phonons(model, supercell=(N, N, N)).run`` + ``band_structure`` on
the same path for each N (finite displacements on the engine, interpolated between commensurate q-points). Reports
wall time, the Bloch path's peak memory (the engine's own allocations are not counted) and the largest phonon-energy difference along the path from the Bloch result (meV), and the
difference at Gamma and at (1/N, 0, 0) and (1/N, 1/N, 1/N), which each supercell contains exactly. Writes JSON with --json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np


def _structures():
    from ase.build import bulk
    from ase import Atoms

    si = bulk("Si", "diamond", a=5.43)
    a = 3.905
    sto = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                cell=[a, a, a], pbc=True)
    # low symmetry (#783's open validation): SrTiO3 in a sheared cell with unequal axes and every atom moved off its
    # site, so no point operation maps the crystal to itself and no q-point is related to another
    tri = Atoms("SrTiO3", scaled_positions=[[0.01, -0.02, 0.0], [0.5, 0.52, 0.47], [0.48, 0.5, 0.03],
                                            [0.53, 0.02, 0.5], [-0.02, 0.47, 0.51]],
                cell=[[3.93, 0.0, 0.0], [0.21, 3.88, 0.0], [-0.17, 0.12, 3.97]], pbc=True)
    return {"si": si, "srtio3": sto, "srtio3-triclinic": tri}


def _peak(device):
    if device.startswith("cuda"):
        import torch

        return torch.cuda.max_memory_allocated(device) / 2 ** 20
    from bench.suite import _peak_rss_bytes

    peak = _peak_rss_bytes()
    return None if peak is None else peak / 2 ** 20


def _reset(device):
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--supercells", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--points", type=int, default=60)
    p.add_argument("--chunk", type=int, default=8, help="q-points per Bloch evaluation (memory grows with it)")
    p.add_argument("--method", choices=["copies", "tangent"], default="copies")
    p.add_argument("--batch-size", type=int, default=4, help="wave vector and direction pairs per tangent batch")
    p.add_argument("--structures", nargs="+", default=["si", "srtio3"])
    p.add_argument("--mesh", type=int, help="a Gamma-centred MESH^3 grid of q-points instead of the band path")
    p.add_argument("--legacy-images", dest="mean_images", action="store_false",
                   help="ASE's single minimum image per supercell vector (default: the mean over equivalent images)")
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch
    from turbomace import TurboMACE
    from turbomace.program import Program
    from turbomace.bloch import dynamical_matrices
    from turbomace.phonons import Phonons

    program = Program.load(a.model)
    model = TurboMACE(program, device=a.device, radial="exact")  # the exact radial MLP, as the Bloch path
    rows = []
    for name in a.structures:
        atoms = _structures()[name]
        if a.mesh:
            g = np.arange(a.mesh) / a.mesh
            kpts = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        else:
            kpts = atoms.cell.bandpath(npoints=a.points).kpts
        extra = [[0.0, 0.0, 0.0]] + [v for n in a.supercells for v in ([1.0 / n, 0, 0], [1.0 / n] * 3)]
        q = np.vstack([kpts, extra])  # the path (or mesh), then Gamma and two q-points commensurate with each supercell
        npath = len(kpts)
        # warm-up (allocator, kernels) on one point, then the timed run
        options = dict(device=a.device, method=a.method, batch_size=a.batch_size)
        dynamical_matrices(program, atoms, q[:1], **options)
        _reset(a.device)
        t0 = time.perf_counter()
        bloch = np.concatenate([dynamical_matrices(program, atoms, q[i:i + a.chunk], **options)[1]
                                for i in range(0, len(q), a.chunk)])
        if a.device.startswith("cuda"):
            torch.cuda.synchronize(a.device)
        tb = time.perf_counter() - t0
        rows.append(dict(structure=name, atoms=len(atoms), method="bloch", supercell=None, qpoints=len(q), mesh=a.mesh,
                         seconds=tb, peak_mib=_peak(a.device), chunk=a.chunk, path_error_mev=0.0,
                         commensurate_error_mev=0.0, bloch_method=a.method, batch_size=a.batch_size,
                         lowest_mev=float(bloch[:, 0].min() * 1e3)))
        peak = rows[-1]["peak_mib"]
        memory = "unavailable" if peak is None else f"{peak:.0f} MiB"
        print(f"{name}: Bloch {len(q)} q-points {tb:.2f} s, peak {memory}, "
              f"lowest mode {rows[-1]['lowest_mev']:.2f} meV", flush=True)
        for k, n in enumerate(a.supercells):
            t0 = time.perf_counter()
            res = Phonons(model, supercell=(n, n, n), use_mean_minimum_images=a.mean_images).run(atoms)
            e = res.band_structure(q)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize(a.device)
            ts = time.perf_counter() - t0
            err = np.abs(np.sort(e, axis=1) - bloch) * 1e3
            mine = [npath, npath + 1 + 2 * k, npath + 2 + 2 * k]  # Gamma, (1/n, 0, 0), (1/n, 1/n, 1/n)
            rows.append(dict(structure=name, atoms=len(atoms), method="phonons", supercell=n, mean_images=a.mean_images, qpoints=len(q),
                             seconds=ts, peak_mib=None, path_error_mev=float(err[:npath].max()),
                             commensurate_error_mev=float(err[mine].max()),
                             lowest_mev=float(np.sort(e, axis=1)[:, 0].min() * 1e3)))
            r = rows[-1]
            print(f"{name}: Phonons {n}x{n}x{n} ({n ** 3 * len(atoms)} atoms) {ts:.2f} s, max |dE| along path {r['path_error_mev']:.3f} meV, at commensurate q "
                  f"{r['commensurate_error_mev']:.3f} meV", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(device=a.device, torch=torch.__version__, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
