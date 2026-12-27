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
from pathlib import Path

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


def _worst(q, reference, bands, select):
    """Largest signed-energy discrepancy in a mask of q-points or individual sorted modes."""
    error = (bands - reference) * 1e3
    if not np.any(select):
        return None
    i, j = np.unravel_index(np.argmax(np.where(select, np.abs(error), -1.)), error.shape)
    return dict(index=int(i), q=q[i].tolist(), band=int(j), error_mev=float(abs(error[i, j])),
                difference_mev=float(error[i, j]), bloch_mev=float(reference[i, j] * 1e3),
                measured_mev=float(bands[i, j] * 1e3))


def _errors(q, reference, energies, npath, k, n):
    """Keep the historical three probes separate from all commensurate samples on the path or mesh."""
    if energies.shape != reference.shape or len(reference) != len(q):
        raise ValueError("different q-point or mode counts")
    if not np.isfinite(energies).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite phonon energies")
    bands = np.sort(energies, axis=1)
    path = np.arange(len(q)) < (npath or len(q))
    probe = np.zeros(len(q), dtype=bool)
    probe[[npath, npath + 1 + 2 * k, npath + 2 + 2 * k]] = True
    commensurate = np.all(np.abs(n * q - np.rint(n * q)) < 1.e-10, axis=1)
    gamma = np.all(np.abs(q - np.rint(q)) < 1.e-10, axis=1)

    def worst(mask):
        return _worst(q, reference, bands, mask[:, None])

    peaks = dict(path=worst(path), probes=worst(probe), gamma=worst(probe & gamma),
                 nonzero_probes=worst(probe & ~gamma), commensurate=worst(path & commensurate),
                 interpolated=worst(path & ~commensurate),
                 above_5_mev=_worst(q, reference, bands, path[:, None] & (np.abs(reference) > .005)))
    return dict(path_error_mev=peaks["path"]["error_mev"], commensurate_error_mev=peaks["probes"]["error_mev"],
                commensurate_samples=int(sum(path & commensurate)), worst=peaks,
                lowest_mev=float(bands.min() * 1e3))


def _gamma_check(blocks, masses, probe_band):
    """Compare the two triangles at Gamma without changing the force constants or reported bands."""
    from ase import units

    g = np.sum(blocks, axis=0)
    w = np.repeat(np.asarray(masses) ** -.5, 3)
    if g.shape != (len(w), len(w)) or not np.isfinite(g).all():
        raise ValueError("expected finite 3N x 3N force constants at Gamma")
    d = g * w[:, None] * w[None, :]
    scale = units._hbar * 1e13 / np.sqrt(units._e * units._amu)

    def energies(eig):
        return np.sign(eig) * np.sqrt(np.abs(eig)) * scale

    # ASE reads the upper triangle. Measure the mode's overlap with all
    # three translations, even when an unstable mode sorts ahead of them.
    eig, vectors = np.linalg.eigh(d, UPLO="U")
    translations = np.kron(np.sqrt(np.asarray(masses) / np.sum(masses))[:, None], np.eye(3))
    weight = np.sum(np.abs(translations.T @ vectors[:, probe_band]) ** 2)
    upper, lower = energies(eig), energies(np.linalg.eigvalsh(d, UPLO="L"))
    i = int(np.argmax(np.abs(upper - lower)))
    return dict(row_sum_ev_a2=float(np.abs(g.reshape(len(w), -1, 3).sum(axis=1)).max()),
                antisymmetric_ev_a2=float(np.abs(g - g.T).max()), probe_band=probe_band,
                translation_weight=float(weight), triangle_band=i,
                upper_mev=float(upper[i]), lower_mev=float(lower[i]),
                triangle_difference_mev=float(abs(upper[i] - lower[i])))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--supercells", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--points", type=int, default=60)
    p.add_argument("--delta", type=float, default=.01, help="finite displacement in Angstrom")
    p.add_argument("--max-batch", type=int, help="maximum displaced structures per Phonons batch")
    p.add_argument("--max-atoms", type=int, help="target atoms per force submission in either displacement method")
    p.add_argument("--commensurate", action="store_true",
                   help="also run CommensuratePhonons on the same probes or mesh and probes")
    p.add_argument("--coloring", action="store_true", help="group displacements with disjoint force support in Phonons")
    p.add_argument("--symmetry", action="store_true", help="reduce displacements by symmetry in both methods")
    p.add_argument("--chunk", type=int, default=8, help="q-points per Bloch evaluation (memory grows with it)")
    p.add_argument("--method", choices=["copies", "tangent"], default="copies")
    p.add_argument("--batch-size", type=int, default=4, help="wave vector and direction pairs per tangent batch")
    p.add_argument("--structures", nargs="+", default=["si", "srtio3"])
    sample = p.add_mutually_exclusive_group()
    sample.add_argument("--probes-only", action="store_true", help="only Gamma and the two extra points per size")
    sample.add_argument("--mesh", type=int, help="a Gamma-centred MESH^3 grid of q-points instead of the band path")
    p.add_argument("--legacy-images", dest="mean_images", action="store_false",
                   help="ASE's single minimum image per supercell vector (default: the mean over equivalent images)")
    p.add_argument("--json")
    a = p.parse_args(argv)
    if min(a.points, a.chunk, a.batch_size, *a.supercells) < 1 or any(
            x is not None and x < 1 for x in (a.mesh, a.max_batch, a.max_atoms)):
        p.error("all counts must be positive")
    if a.commensurate and not (a.probes_only or a.mesh):
        p.error("--commensurate needs --probes-only or --mesh for rational wave vectors")
    if a.commensurate and max(a.mesh or 1, *a.supercells) > 64:
        p.error("--commensurate supports mesh and supercell denominators up to 64")
    if not np.isfinite(a.delta) or a.delta <= 0:
        p.error("--delta must be finite and positive")
    if a.json and Path(a.json).exists() and Path(a.json).samefile(a.model):
        p.error("the JSON output would overwrite the model")
    structures = _structures()
    if not set(a.structures) <= structures.keys():
        p.error(f"choose structures from {', '.join(structures)}")
    import ase
    import torch
    from bench.suite import _file_hash
    from turbomace import TurboMACE
    from turbomace.program import Program
    from turbomace.bloch import dynamical_matrices
    from turbomace.phonons import CommensuratePhonons, Phonons

    digest = _file_hash(a.model)
    program = Program.load(a.model)
    model = TurboMACE(program, device=a.device, radial="exact", precision="fp64")
    rows = []
    for name in a.structures:
        atoms = structures[name]
        if a.probes_only:
            kpts = np.empty((0, 3))
        elif a.mesh:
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
        if bloch.shape != (len(q), 3 * len(atoms)) or not np.isfinite(bloch).all():
            raise ValueError("invalid Bloch spectrum")
        rows.append(dict(structure=name, atoms=len(atoms), method="bloch", supercell=None, qpoints=len(q), mesh=a.mesh,
                         seconds=tb, peak_mib=_peak(a.device), chunk=a.chunk, path_error_mev=0.0,
                         commensurate_error_mev=0.0, bloch_method=a.method, batch_size=a.batch_size,
                         lowest_mev=float(bloch[:, 0].min() * 1e3)))
        peak = rows[-1]["peak_mib"]
        memory = "unavailable" if peak is None else f"{peak:.0f} MiB"
        print(f"{name}: Bloch {len(q)} q-points {tb:.2f} s, peak {memory}, "
              f"lowest mode {rows[-1]['lowest_mev']:.2f} meV", flush=True)
        if a.commensurate:
            options = {} if a.max_atoms is None else dict(max_atoms=a.max_atoms)
            t0 = time.perf_counter()
            direct = CommensuratePhonons(model, delta=a.delta, symmetry=a.symmetry, **options).run(atoms, q)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize(a.device)
            elapsed = time.perf_counter() - t0
            if direct.energies.shape != bloch.shape or not np.isfinite(direct.energies).all():
                raise ValueError("invalid commensurate spectrum")
            samples = np.arange(len(q)) < (npath or len(q))
            worst = _worst(q, bloch, direct.energies, samples[:, None])
            probes = _worst(q, bloch, direct.energies, (np.arange(len(q)) >= npath)[:, None])
            rows.append(dict(structure=name, atoms=len(atoms), method="commensurate", supercell=None,
                             qpoints=len(q), mesh=a.mesh, seconds=elapsed, delta=a.delta, peak_mib=None,
                             evaluations=direct.evaluations, atoms_evaluated=direct.atoms_evaluated,
                             cells=[c.size for c in direct.supercells], hermitian_error=direct.hermitian_error,
                             path_error_mev=worst["error_mev"], commensurate_error_mev=probes["error_mev"],
                             worst=dict(path=worst, probes=probes), lowest_mev=float(direct.energies.min() * 1e3)))
            print(f"{name}: CommensuratePhonons {elapsed:.2f} s, {direct.atoms_evaluated} atoms evaluated, "
                  f"max |dE| {worst['error_mev']:.3f} meV", flush=True)
        for k, n in enumerate(a.supercells):
            t0 = time.perf_counter()
            res, stats = Phonons(model, supercell=(n, n, n), delta=a.delta, max_batch=a.max_batch,
                                 max_atoms=a.max_atoms, symmetry=a.symmetry, coloring=a.coloring,
                                 use_mean_minimum_images=a.mean_images).run(atoms, return_stats=True)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize(a.device)
            t1 = time.perf_counter()
            e = res.band_structure(q)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize(a.device)
            t2 = time.perf_counter()
            r = dict(structure=name, atoms=len(atoms), method="phonons", supercell=n, mean_images=a.mean_images,
                     qpoints=len(q), mesh=a.mesh, seconds=t2 - t0, displacement_seconds=t1 - t0, band_seconds=t2 - t1,
                     peak_mib=None, delta=a.delta, max_batch=a.max_batch,
                     evaluations=stats.evaluations, batches=stats.batches, rebuilt=stats.rebuilt,
                     colored_columns=stats.colored_columns, color_groups=stats.color_groups,
                     **_errors(q, bloch, e, npath, k, n))
            r["gamma_check"] = _gamma_check(res.get_force_constants(), atoms.get_masses(), r["worst"]["gamma"]["band"])
            rows.append(r)
            worst = r["worst"]["path"]
            print(f"{name}: Phonons {n}x{n}x{n} ({n ** 3 * len(atoms)} atoms) {t2 - t0:.2f} s, "
                  f"max |dE| {worst['error_mev']:.3f} meV at {worst['q']} band {worst['band']}, "
                  f"three probes {r['commensurate_error_mev']:.3f} meV", flush=True)
    if a.json:
        data = dict(device=a.device, torch=torch.__version__, ase=ase.__version__, model_sha256=digest,
                    precision="fp64", radial="exact", probes_only=a.probes_only, symmetry=a.symmetry,
                    coloring=a.coloring, max_atoms=a.max_atoms, rows=rows)
        Path(a.json).write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
