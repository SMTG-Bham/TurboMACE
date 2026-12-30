"""Compare every displacement, symmetry reduction (#1061), grouping and truncated supports (#1060).

Use Phonons for crystals and Vibrations for one field-free molecule. Molecular comparisons project
translations and rotations out of the mass-weighted Hessian and retain signed internal mode energies.

``python -m bench.phonon_displacements MODEL.tmace [--device cuda] [--structures si mgo] [--supercells 2 4]``
``python -m bench.phonon_displacements MODEL.tmace --structure LARGE_CELL.extxyz --supercells 1 --strategies all hops2``

``python -m bench.phonon_displacements MODEL.tmace --molecule methane.xyz --nfree 4 --delta .003 --radial exact``

For each molecule or crystal supercell, the strategies run in turn ``--repeats`` times after one warm-up, in an order
that reverses every round. Reports the median and shortest wall time of the call (planning, forces and ASE's
analysis), the structures evaluated and, against the first strategy, the largest differences in force constants and in
phonon energies (at random wave vectors away from Gamma) and the change in the harmonic heat capacity.
Gamma is recorded separately so it does not change the sampled heat capacities. The signed squared
energy bound uses all assembled force constants. Mode and wave-vector indices are zero-based.
``coloring``
and ``hops`` group only the atoms of one large input cell. The peak memory of the process (``peak_rss_mib``) belongs to
a strategy when it runs alone. Use --no-acoustic to isolate the acoustic correction or --raw to disable
all three corrections. Use --rattle to check the sensitivity to the symmetry tolerance. Writes JSON with --json.
Use --audit-columns for an extra untimed comparison of each jointly displaced site against moving it alone.
"""

from __future__ import annotations

import argparse
from itertools import chain
import json
from pathlib import Path
import statistics
import time

import numpy as np

THRESHOLD = 5.e-5  # eV, exclude nearly zero translations
STRATEGIES = {"all": {}, "symmetry": dict(symmetry=True), "coloring": dict(coloring=True),
              "both": dict(symmetry=True, coloring=True), "hops3": dict(coloring=True, coloring_hops=3),
              "hops2": dict(coloring=True, coloring_hops=2)}


def structures():
    """Ideal crystals of the five types that #1061 counts, near the lattice constants of the MACE-MP models."""
    from ase import Atoms
    from ase.build import bulk
    from ase.spacegroup import crystal

    rutile = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136, cellpar=[4.65, 4.65, 2.97, 90, 90, 90])
    return {
        "si": bulk("Si", "diamond", a=5.46),
        "mgo": bulk("MgO", "rocksalt", a=4.25),
        "srtio3": Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                        cell=[3.94] * 3, pbc=True),
        "rutile": Atoms(rutile.numbers, positions=rutile.positions, cell=rutile.cell, pbc=True),
        "zno": bulk("ZnO", "wurtzite", a=3.28, c=5.28, u=0.379),
    }


def heat_capacity(energies, temperature=300.):
    """Harmonic heat capacity per mode in k_B, over the real modes above 0.05 meV (``energies`` in eV)."""
    from ase.units import kB

    x = energies[energies > THRESHOLD] / (kB * temperature)
    # The large-x tail vanishes even where sinh would overflow.
    return float(np.sum((x * np.exp(-x / 2) / -np.expm1(-x))**2)) / energies.size


def acoustic_error(blocks):
    """Largest net force component per unit displacement, summed over atoms and cells."""
    n = blocks.shape[-1] // 3
    return float(np.abs(blocks.reshape(-1, 3 * n, n, 3).sum(axis=(0, 2))).max())


def mode_errors(energies, exact):
    """Check stability separately from heat capacity, which omits imaginary modes."""
    threshold = THRESHOLD
    lost = (exact < -threshold) & (energies > threshold)
    gained = (exact > threshold) & (energies < -threshold)
    cv = {}
    for temperature in (30, 100, 300):
        reference = heat_capacity(exact, temperature)
        value = heat_capacity(energies, temperature)
        cv[str(temperature)] = value / reference - 1 if reference else None
    return dict(lowest_mev=float(1e3 * energies.min()), unstable_modes=int((energies < -threshold).sum()),
                stabilized=int(lost.sum()), destabilized=int(gained.sum()),
                lost_instabilities=np.argwhere((exact < -threshold) & (energies >= -threshold)).tolist(),
                gained_instabilities=np.argwhere((exact >= -threshold) & (energies < -threshold)).tolist(),
                energy_error_mev=float(1e3 * np.abs(energies - exact).max()),
                mean_energy_error_mev=float(1e3 * np.abs(energies - exact).mean()),
                heat_capacity_error=cv["300"], heat_capacity_errors=cv)


def _spectrum(energies, exact, bound, plain):
    """Compare ordered signed modes. Keep any excess over the exact-arithmetic bound visible."""
    square = energies * np.abs(energies)
    error = float(np.abs(square - exact * np.abs(exact)).max())
    uncertain = bound.uncertain(energies)
    counts = bound.instability_counts(energies, THRESHOLD)
    return dict(squared_energy_error_mev2=1.e6 * error,
                bound_excess_mev2=1.e6 * max(0., error - bound.squared_energy),
                reference_instability_range=np.stack(counts, axis=-1).tolist(),
                row_sum_uncertain_signs=int(plain.uncertain(energies).sum()),
                uncertain_signs=int(uncertain.sum()), uncertain_indices=np.argwhere(uncertain).tolist(),
                sampled_modes=int(energies.size), **mode_errors(energies, exact))


def _internal_basis(atoms):
    """Cartesian directions orthonormal in the mass metric, free of rigid motions."""
    from turbomace.pimd.rigid_partition import external_modes

    masses = atoms.get_masses()
    field = atoms.info.get("external_field")
    if (len(atoms) < 2 or atoms.pbc.any() or atoms.constraints or not np.isfinite(masses).all()
            or np.any(masses <= 0) or (field is not None and np.any(np.asarray(field, dtype=float)))):
        raise ValueError("expected a field-free isolated molecule with positive masses and no constraints")
    rigid, _ = external_modes(atoms.positions[None], masses, [np.arange(len(atoms))], 1.)
    if rigid.shape[1] not in (5, 6):
        raise ValueError("could not resolve the molecular rotation axes")
    complement = np.linalg.qr(rigid, mode="complete")[0][:, rigid.shape[1]:]
    return complement / np.repeat(np.sqrt(masses), 3)[:, None]


def _internal_energies(hessian, basis):
    """Signed hbar omega in eV, including unstable internal modes."""
    from turbomace import units

    values = np.linalg.eigvalsh(basis.T @ hessian @ basis)
    return units.hbar * np.sign(values) * np.sqrt(np.abs(values))


def _shape(supercell):
    """Repetitions along each input lattice vector, with scalar sizes for cubic repeats."""
    return (supercell,) * 3 if np.isscalar(supercell) else tuple(supercell)


def _column_audit(model, atoms, supercell, delta, max_batch, hops):
    """Measure dropped couplings and interference on retained force rows, before any ASE corrections.

    Stream joint and individual central differences together. This keeps only a batch and a pair
    of columns live, including for molecules where the public Hessian is already symmetrised.
    """
    from turbomace._displacement_coloring import checked_sites, plan
    from turbomace._displacement_evaluation import DisplacementJob, DisplacementStats, evaluate_displacements
    from turbomace._displacement_run import _phonon_geometries

    eq = atoms if supercell is None else next(_phonon_geometries(atoms, _shape(supercell), delta))[1]
    support = plan(model, eq, range(len(atoms)), delta, hops)
    if support is None:
        return dict(status="ungrouped", columns=0, evaluations=0, batches=0)
    masks, groups = support
    # A singleton returns all its forces, regardless of its mask.
    groups = [g for g in groups if len(g) > 1]
    sampled = set(checked_sites(eq, groups))

    def jobs():
        for group in groups:
            for axis in range(3):
                for sites in chain((group,), ([i] for i in group)):
                    for sign in (-1, 1):
                        image = eq.copy()
                        image.positions[sites, axis] += sign * delta
                        yield DisplacementJob(0, f"{sites[0]}-{len(sites)}-{axis}-{sign}", image)

    stats = DisplacementStats()
    stream = evaluate_displacements(model, jobs(), max_batch=max_batch, stats=stats)

    def column():
        _, em, fm = next(stream)
        _, ep, fp = next(stream)
        value = (fm - fp) / (2 * delta)
        if not (np.isfinite(em) and np.isfinite(ep) and np.isfinite(value).all()):
            raise RuntimeError("failed force evaluation in the raw column audit")
        return value

    retained = omitted = estimate = 0.
    for group in groups:
        for _ in range(3):
            joint = column()
            for site in group:
                single = column()
                bits = masks[site].to_bytes((len(eq) + 7) // 8, "little")
                keep = np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little", count=len(eq)).astype(bool)
                # The two equilibrium rows cancel in the central difference outside the mask.
                inside = float(np.abs(joint[keep] - single[keep]).max(initial=0.))
                outside = float(np.abs(single[~keep]).max(initial=0.))
                retained = max(retained, inside)
                omitted = max(omitted, outside)
                if site in sampled:
                    estimate = max(estimate, inside, outside)
    if next(stream, None) is not None:
        raise RuntimeError("unexpected extra force evaluation in the raw column audit")
    return dict(status="checked", columns=3 * sum(map(len, groups)), batches=stats.batches,
                evaluations=stats.evaluations, retained_error=retained, omitted_error=omitted,
                maximum_error=max(retained, omitted), sampled_error=estimate if hops is not None else None)


def compare(model, name, atoms, supercell, strategies, args):
    """One row per strategy; the first is the reference of the errors."""
    from turbomace.phonons import Phonons
    from turbomace.vibrations import Vibrations

    options = dict(delta=args.delta, max_batch=args.max_batch, symprec=args.symprec)
    molecular = supercell is None
    if molecular:
        if getattr(model, "is_polar", False):
            raise ValueError("the open polar model need not preserve molecular rotations")
        basis = _internal_basis(atoms)
        options["nfree"] = args.nfree
        driver = Vibrations
    else:
        options["supercell"] = _shape(supercell)
        if args.raw:
            options.update(method="standard", symmetrize=0, acoustic=False)
        elif getattr(args, "no_acoustic", False):
            options["acoustic"] = False
        driver = Phonons

    def constants(result):
        if molecular:
            return result.to_ase().get_hessian_2d()
        return result.get_force_constants()

    def sample(strategy, phase):
        started = time.perf_counter()
        result, stats = driver(model, **options, **STRATEGIES[strategy]).run(atoms, return_stats=True)
        elapsed = time.perf_counter() - started
        # A later repeat can succeed even after a failed batch. Never time
        # validation or let a short failed run enter the median.
        label = f"{name}, {strategy}, {phase}"
        if result.failed or stats.failed:
            raise RuntimeError(f"{label}: {result.error or 'failed displacement'}")
        if (not np.isfinite(result.energy) or not np.isfinite(constants(result)).all()
                or (result.coloring_error is not None and not np.isfinite(result.coloring_error))):
            raise RuntimeError(f"{label}: nonfinite displacement result")
        if not np.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f"{label}: invalid elapsed time")
        return elapsed, result, stats

    sample("symmetry" if "symmetry" in strategies else strategies[0], "warm-up")
    seconds, submissions, last = {s: [] for s in strategies}, {s: [] for s in strategies}, {}
    for r in range(args.repeats):
        for s in strategies if r % 2 == 0 else strategies[::-1]:
            elapsed, result, stats = sample(s, f"repeat {r + 1}")
            seconds[s].append(elapsed)
            submissions[s].append(dict(batches=stats.batches, evaluations=stats.evaluations,
                                       batch_sizes=stats.batch_sizes, batch_atoms=stats.batch_atoms,
                                       force_seconds=stats.wall))
            if r == args.repeats - 1:
                last[s] = result, stats
            del result

    if not molecular:
        q = np.random.default_rng(0).uniform(.1, .5, (args.qpoints, 3))
    rows = []
    for s in strategies:
        result, stats = last.pop(s)
        blocks = constants(result)
        if molecular:
            energies = _internal_energies(blocks, basis)
        else:
            bands = result.band_structure(np.vstack((np.zeros((1, 3)), q)))
            gamma, energies = bands[0], bands[1:]
        if not np.isfinite(energies).all() or (not molecular and not np.isfinite(gamma).all()):
            raise RuntimeError(f"{name}, {s}: nonfinite mode energies")
        if s == strategies[0]:
            reference, exact, reference_result = blocks, energies, result
            if not molecular:
                gamma_ref = gamma
        bound = result.mode_error_bound(reference_result)
        plain = result.mode_error_bound(reference_result, iterations=0)
        rows.append(dict(
            structure=name, atoms=len(atoms), supercell=supercell, strategy=s,
            seconds=statistics.median(seconds[s]), seconds_min=min(seconds[s]), evaluations=stats.evaluations,
            colored_columns=stats.colored_columns, color_groups=stats.color_groups, rebuilt=stats.rebuilt,
            samples_s=seconds[s], submissions=submissions[s], force_constant_error=float(np.abs(blocks - reference).max()),
            acoustic_error=acoustic_error(blocks), estimated_error=result.coloring_error,
            squared_energy_bound_mev2=1.e6 * bound.squared_energy,
            row_sum_bound_mev2=1.e6 * plain.squared_energy,
            **_spectrum(energies, exact, bound, plain)))
        if molecular:
            rows[-1]["internal_energies_mev"] = (1.e3 * energies).tolist()
        else:
            rows[-1].update(single_cell=_shape(supercell) == (1, 1, 1),
                            scaled_qpoints=q.tolist(), energies_mev=(1.e3 * energies).tolist(),
                            gamma=dict(energies_mev=(1.e3 * gamma).tolist(),
                                       **_spectrum(gamma, gamma_ref, bound, plain)))
        if getattr(args, "audit_columns", False) and STRATEGIES[s].get("coloring"):
            rows[-1]["raw_columns"] = _column_audit(model, atoms, supercell, args.delta, args.max_batch,
                                                    STRATEGIES[s].get("coloring_hops"))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    p.add_argument("--radial", choices=("exact", "spline"), default="spline")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--structures", nargs="+", choices=list(structures()), default=list(structures()))
    inputs.add_argument("--structure", help="an ASE-readable crystal, instead of the built-in ones")
    inputs.add_argument("--molecule", help="an ASE-readable isolated molecule for Vibrations")
    p.add_argument("--nfree", type=int, choices=(2, 4), help="molecular stencil size (default 2)")
    sizes = p.add_mutually_exclusive_group()
    sizes.add_argument("--supercells", type=int, nargs="+", help="N of each N x N x N supercell (default 2 4)")
    sizes.add_argument("--supercell-shape", type=int, nargs=3, metavar=("NX", "NY", "NZ"),
                       help="repetitions along each lattice vector for a non-cubic supercell")
    p.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=["all", "symmetry"])
    p.add_argument("--delta", type=float, default=.01, help="displacement in Angstrom")
    p.add_argument("--max-batch", type=int, help="displaced structures per compute call")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--qpoints", type=int, help="wave vectors of the energy differences (default 20)")
    corrections = p.add_mutually_exclusive_group()
    corrections.add_argument("--raw", action="store_true",
                             help="disable Frederiksen, symmetrisation and acoustic corrections")
    corrections.add_argument("--no-acoustic", action="store_true",
                             help="disable only the acoustic sum rule correction")
    p.add_argument("--audit-columns", action="store_true",
                   help="evaluate grouped and isolated columns again outside timing, without symmetry reduction")
    p.add_argument("--rattle", type=float, default=0., help="displacement standard deviation in Angstrom (seed 1)")
    p.add_argument("--symprec", type=float, default=1e-5, help="symmetry tolerance in Angstrom")
    p.add_argument("--json")
    args = p.parse_args(argv)
    if args.molecule:
        if args.raw or args.no_acoustic or args.qpoints is not None or args.supercells or args.supercell_shape:
            p.error("--molecule cannot take --raw, --no-acoustic, --qpoints, --supercells or --supercell-shape")
        args.nfree = args.nfree or 2
        if args.nfree == 4 and any(STRATEGIES[s].get("coloring") for s in args.strategies):
            p.error("four-point vibrations require the all or symmetry strategy")
        args.supercells = [None]
    else:
        if args.nfree is not None:
            p.error("--nfree requires --molecule")
        args.qpoints = 20 if args.qpoints is None else args.qpoints
        if min(args.qpoints, *(args.supercell_shape or args.supercells or [2, 4])) < 1:
            p.error("qpoints and supercells must be positive")
        args.supercells = [tuple(args.supercell_shape)] if args.supercell_shape else args.supercells or [2, 4]
    if args.repeats < 1:
        p.error("--repeats must be positive")
    if not np.isfinite(args.delta) or args.delta <= 0 or (args.max_batch is not None and args.max_batch < 1):
        p.error("--delta must be finite and positive and --max-batch must be positive")
    if not np.isfinite(args.rattle) or args.rattle < 0 or not np.isfinite(args.symprec) or args.symprec <= 0:
        p.error("--rattle must be nonnegative and --symprec positive")
    if len(set(args.strategies)) != len(args.strategies):
        p.error("each strategy must occur only once")
    grouped = {"coloring", "hops2", "hops3"}.intersection(args.strategies)
    if args.audit_columns and ("both" in args.strategies or not grouped):
        p.error("--audit-columns needs coloring, hops2 or hops3 and cannot audit symmetry-reduced groups (both)")
    from turbomace import load
    from bench.suite import _file_hash, _peak_rss_bytes

    path = args.molecule or args.structure
    if args.json:
        target = Path(args.json)
        if target.exists() and any(target.samefile(f) for f in (path, args.model) if f):
            p.error("--json must differ from the model and input structure")
        model_sha = _file_hash(args.model)
        input_sha = _file_hash(path) if path else None
    if path:
        from ase.io import read

        cases = {path: read(path)}
    else:
        cases = {name: structures()[name] for name in args.structures}
    model = load(args.model, device=args.device, precision=args.precision, radial=args.radial)
    rows = []
    for name, atoms in cases.items():
        if args.rattle:
            atoms.rattle(args.rattle, seed=1)
        for n in args.supercells:
            if n is not None and _shape(n) == (1, 1, 1):
                print("One cell has no inter-cell blocks. All sampled wave vectors reproduce Gamma up to roundoff.")
            for row in compare(model, name, atoms, n, args.strategies, args):
                rows.append(row)
                cv = row["heat_capacity_error"]
                label = "undefined" if cv is None else f"{100 * cv:+.2f}%"
                cell = "x".join(map(str, _shape(n))) if n is not None else f"{args.nfree}-pt"
                size = row["atoms"] * (int(np.prod(_shape(n))) if n is not None else 1)
                groups = ""
                if STRATEGIES[row["strategy"]].get("coloring"):
                    groups = f"{row['color_groups']} groups  " if row["color_groups"] else "ungrouped  "
                print(f"{name:8s} {cell} {size:5d} atoms  {row['strategy']:9s} "
                      f"{row['evaluations']:4d} structures  {groups}{row['seconds']:8.3f} s (min {row['seconds_min']:.3f})  "
                      f"dC {row['force_constant_error']:.1e} eV/A^2  dE {row['energy_error_mev']:.1e} meV  "
                      f"d(E|E|) bound {row['squared_energy_bound_mev2']:.2g} meV^2  "
                      f"uncertain signs {row['uncertain_signs']}/{row['sampled_modes']}  "
                      f"Cv(300 K) {label}  ASR {row['acoustic_error']:.2g} eV/A^2  "
                      f"stable to unstable {row['destabilized']}, reverse {row['stabilized']}", flush=True)
                audit = row.get("raw_columns")
                if audit and audit["status"] == "checked":
                    print(f"  raw audit of {audit['columns']} columns in {audit['evaluations']} extra evaluations  "
                          f"omitted {audit['omitted_error']:.3g}  retained {audit['retained_error']:.3g} eV/A^2")
    peak = _peak_rss_bytes()
    peak_mib = peak / (1 << 20) if peak is not None else None
    if peak_mib is not None:
        print(f"peak memory of this process: {peak_mib:.0f} MiB")
    if args.json:
        report = dict(model=args.model, model_sha256=model_sha, input_sha256=input_sha,
                      nfree=args.nfree, radial=args.radial, device=args.device, precision=args.precision,
                      delta=args.delta, repeats=args.repeats, qpoints=args.qpoints, max_batch=args.max_batch,
                      raw=args.raw, acoustic=None if args.molecule else not (args.raw or args.no_acoustic),
                      audit_columns=args.audit_columns, rattle=args.rattle, symprec=args.symprec,
                      reference=args.strategies[0], instability_threshold_mev=1.e3 * THRESHOLD,
                      rows=rows, peak_rss_mib=peak_mib)
        target.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
