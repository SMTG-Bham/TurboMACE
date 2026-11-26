"""Shared argument handling of the path-integral examples."""

import argparse
import os
from pathlib import Path

DEFAULT_MODEL = Path.home() / ".cache" / "mace" / "MACE-OFF23_small.tmace"


def parser(description, steps):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="a .tmace model (default: MACE-OFF23 small)")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    p.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    p.add_argument("--steps", type=int, default=steps, help="MD steps")
    p.add_argument("--synthetic", action="store_true",
                   help="use a small random MACE model instead (needs mace-torch; a quick check of the workflow)")
    return p


def load_model(args):
    import torch

    import turbomace

    device = args.device or ("cuda" if torch.cuda.is_available() and turbomace._core.has_cuda else "cpu")
    if args.synthetic:
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        from turbomace._testing import make_model
        from turbomace.export.mace_export import export_model

        program = export_model(make_model(seed=1, zs=(1, 6, 8), r_max=4.5, num_interactions=2))
        return turbomace.load(program, device=device, precision=args.precision)
    if not Path(args.model).exists():
        raise SystemExit(f"model {args.model} not found: export one with turbomace-export, pass --model, "
                         "or run with --synthetic")
    return turbomace.load(args.model, device=device, precision=args.precision)


def water_box(model, n, temperature=298.15, seed=0, equilibration=4000):
    """``n`` randomly oriented water molecules at 1 g/cm^3 (O-O at least 2.6 A apart), relaxed by default with 2 ps of classical
    Langevin MD with ``model``."""
    import numpy as np
    from ase import Atoms
    from ase.build import molecule

    from turbomace.md import MD, NVT, Langevin

    L = (n * 18.01528 / 6.02214076e23 * 1e24) ** (1 / 3)
    rng = np.random.default_rng(seed)
    w = molecule("H2O")
    w.positions -= w.positions[0]
    centres, pos = [], []
    while len(centres) < n:
        c = rng.uniform(0, L, 3)
        d = np.array(centres) - c if centres else np.zeros((0, 3))
        if len(d) and np.linalg.norm(d - L * np.round(d / L), axis=1).min() < 2.6:
            continue
        centres.append(c)
        pos.append(w.positions @ np.linalg.qr(rng.normal(size=(3, 3)))[0].T + c)
    box = Atoms(numbers=np.tile(w.numbers, n), positions=np.concatenate(pos), cell=[L] * 3, pbc=True)
    return MD(model, ensemble=NVT(Langevin(friction=0.02)), timestep=0.5, seed=seed).run(
        [box], steps=equilibration, temperature=temperature)[0].atoms


def prepared_water(atoms):
    """Put the atoms of a periodic H2O structure in O,H,H order for intermolecular RDFs."""
    import numpy as np
    from ase.geometry import get_distances

    if not atoms.pbc.all() or atoms.cell.rank != 3 or atoms.get_volume() <= 0:
        raise ValueError("the prepared structure needs a fully periodic three-dimensional cell")
    oxygen = np.flatnonzero(atoms.numbers == 8)
    hydrogen = np.flatnonzero(atoms.numbers == 1)
    if len(oxygen) < 2 or 2 * len(oxygen) != len(hydrogen) or len(atoms) != 3 * len(oxygen):
        raise ValueError("the prepared structure needs at least two water molecules and only H and O")
    _, distances = get_distances(atoms.positions[hydrogen], atoms.positions[oxygen], atoms.cell, atoms.pbc)
    owner = distances.argmin(axis=1)
    if np.any(distances.min(axis=1) > 1.35) or np.any(np.bincount(owner, minlength=len(oxygen)) != 2):
        raise ValueError("each oxygen needs two hydrogens whose closest oxygen is within 1.35 Angstrom")
    order = [[o, *hydrogen[owner == i]] for i, o in enumerate(oxygen)]
    return atoms[np.ravel(order)]


def water_rdf_radius(cell):
    """Largest spherical RDF cutoff contained in the centred fractional cell (half its shortest height)."""
    import numpy as np

    return 0.5 / np.max(np.linalg.norm(np.linalg.inv(cell), axis=0))


def water_rdf(frames, a, b, length, edges):
    """Intermolecular g(r) (O,H,H order), for a cubic side length or a full periodic cell matrix."""
    import numpy as np

    cell = np.eye(3) * length if np.isscalar(length) else np.asarray(length)
    inverse = np.linalg.inv(cell)
    if edges[-1] > water_rdf_radius(cell) * (1 + 1e-12):
        raise ValueError("RDF radius exceeds half the shortest periodic cell height")
    slices = frames.reshape(-1, frames.shape[-2], 3)
    i, j = np.where(a[:, None] // 3 != b[None, :] // 3)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    for start in range(0, len(slices), 16):
        x = slices[start:start + 16]
        frac = (x[:, a[i]] - x[:, b[j]]) @ inverse
        # Every lattice image within the RDF cutoff lies inside this centred cell.
        delta = (frac - np.rint(frac)) @ cell
        counts += np.histogram(np.linalg.norm(delta, axis=-1), edges)[0]
    shell = 4 * np.pi / 3 * np.diff(edges ** 3)
    return counts * (abs(np.linalg.det(cell)) / (len(slices) * len(i))) / shell
