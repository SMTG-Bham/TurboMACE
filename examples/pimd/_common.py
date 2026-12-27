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


def _oxygen_site(rng, L, centres, draws):
    """Take the first unoccupied draw and leave the next draw for the orientation."""
    import numpy as np

    if not len(centres):
        return rng.uniform(0, L, 3)
    # A nearly full box can require over a million proposals. Bound temporary
    # storage by the number of pair distances and start with small batches.
    chunk = 8
    while draws > 0:
        count = min(draws, chunk, max(1, 32768 // len(centres)))
        before = rng.bit_generator.state
        candidates = rng.uniform(0, L, (count, 3))
        d = centres - candidates[:, None]
        distance = np.linalg.norm(d - L * np.round(d / L), axis=2)
        hits = np.flatnonzero(distance.min(axis=1) >= 2.6)
        if len(hits):
            # Consume no draws past the accepted site. This preserves seeded
            # orientations and subsequent sites from the original scalar loop.
            rng.bit_generator.state = before
            return rng.uniform(0, L, (hits[0] + 1, 3))[-1]
        draws -= count
        chunk *= 2
    return None


def _place_water(n, seed, *, attempts=16):
    """Restart if the accepted sites leave no room for the remaining waters."""
    import numpy as np
    from ase import Atoms
    from ase.build import molecule

    if n < 1:
        raise ValueError("need a positive number of waters")
    L = (n * 18.01528 / 6.02214076e23 * 1e24) ** (1 / 3)
    rng = np.random.default_rng(seed)
    w = molecule("H2O")
    w.positions -= w.positions[0]
    centres = np.empty((n, 3))
    for _ in range(attempts):
        pos = []
        for i in range(n):
            # Allow at least 16k proposals and about four million pair checks
            # for a difficult insertion (seed 0, n=3 takes 1,222,276 draws).
            c = _oxygen_site(rng, L, centres[:i], max(16384, 2**22 // max(1, i)))
            if c is None:
                # The remaining space can be empty (e.g. three waters, seed 52).
                # Start over, continuing the same random stream.
                break
            centres[i] = c
            pos.append(w.positions @ np.linalg.qr(rng.normal(size=(3, 3)))[0].T + c)
        else:
            return Atoms(numbers=np.tile(w.numbers, n), positions=np.concatenate(pos), cell=[L] * 3, pbc=True)
    raise RuntimeError(f"Could not place {n} waters 2.6 Å apart with seed {seed} (packing limit {attempts}). "
                       "Try another seed or supply a prepared box.")


def water_box(model, n, temperature=298.15, seed=0, equilibration=4000):
    """Place waters at 1 g/cm^3 (initial O-O at least 2.6 Å), then run classical Langevin MD."""
    from turbomace.md import MD, NVT, Langevin

    box = _place_water(n, seed)
    result = MD(model, ensemble=NVT(Langevin(friction=0.02)), timestep=0.5, seed=seed).run(
        [box], steps=equilibration, temperature=temperature)[0]
    if result.failed or result.steps != equilibration:
        raise RuntimeError(f"Water equilibration stopped after {result.steps} of {equilibration} steps with seed {seed}")
    return result.atoms


def save_water_report(path, report):
    """Replace the last completed water report only after writing the entire update."""
    import json
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, allow_nan=False)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / "report.json"
        candidate.write_text(text + "\n")
        candidate.replace(path)


def water_box_record(box):
    """Save the starting geometry in O,H,H order without momenta."""
    return dict(molecules=len(box) // 3, cell_A=box.cell.array.tolist(), positions_A=box.positions.tolist(),
                masses_u=box.get_masses().tolist())


def restore_generated_water(initial, molecules):
    """Restore a generated box. For a prepared structure reread its ASE inputs instead."""
    import numpy as np
    from ase import Atoms

    if initial["molecules"] != molecules:
        raise ValueError("saved water box has a different molecule count")
    box = Atoms(numbers=[8, 1, 1] * molecules, positions=initial["positions_A"],
                cell=initial["cell_A"], masses=initial["masses_u"], pbc=True)
    masses = box.get_masses()
    if not (np.isfinite(box.positions).all() and np.isfinite(box.cell.array).all() and box.cell.rank == 3
            and box.get_volume() > 0 and np.isfinite(masses).all() and (masses > 0).all()):
        raise ValueError("invalid saved water box")
    return box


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


def paired_water_comparisons(runs, reference_case="full", *, timing="ms_per_step", extra=()):
    """Compare mean energies and each RDF bin with the chosen case using independent walker pairs.

    Older reports stored walkers in increasing ID order without recording the ID.
    A single walker gives a mean difference and an unknown between-walker standard error.
    """
    import numpy as np

    def by_walker(run):
        samples = run["samples"]
        indexed = {sample.get("walker", i): sample for i, sample in enumerate(samples)}
        if not samples or len(indexed) != len(samples):
            raise ValueError("each run needs nonempty samples with unique walker IDs")
        return indexed

    def difference(values):
        values = np.asarray(values, dtype=float)
        sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else None
        return dict(mean=values.mean(axis=0).tolist(), sem=None if sem is None else sem.tolist())

    reference = by_walker(runs[reference_case])
    comparisons = {}
    for label, run in runs.items():
        if label == reference_case:
            continue
        candidate = by_walker(run)
        if candidate.keys() != reference.keys():
            raise ValueError(f"{label} and {reference_case} need the same walkers")
        pairs = [(sample, reference[i]) for i, sample in candidate.items()]
        baseline = runs[reference_case]
        summary = dict(walkers=len(pairs), speedup=baseline[timing] / run[timing])
        for key in ("potential_meV_per_molecule", "kinetic_cv_meV_per_molecule", *extra):
            summary[key] = difference([sample[key] - ref[key] for sample, ref in pairs])
        summary["rdf"] = {
            key: difference([np.subtract(sample["rdf"][key], ref["rdf"][key]) for sample, ref in pairs])
            for key in next(iter(reference.values()))["rdf"]
        }
        comparisons[label] = summary
    return comparisons
