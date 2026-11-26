"""check_energies.py SOURCE [SOURCE ...] [--tol EV_PER_ATOM] [--require 1,3,6,9] -- the domain-decomposition runs of
one structure must give the same potential energies on every GPU count (#120).

A SOURCE is a records file written by ``collect.py`` (``.jsonl``) or a job log (its ``DD`` lines). ``dd.py`` logs the
potential energy at every log step, and its Langevin noise is hashed from atom ids, so runs of the same structure
follow the same trajectory on any number of ranks, in any memory mode, up to summation order. Runs are grouped by
atom count (one SrTiO3 supercell each); each run's energy at every step it shares with the reference (the 1-GPU run
of that structure, else its smallest GPU count) may differ by at most ``--tol`` eV per atom. On the Sulis set
(sulis-dd-2026-11, MACE-OMAT-0 medium fp32, 40 MD steps) the largest difference over 1-30 GPUs and every mode is
3.0e-9 eV/atom (rounding); a halo or exchange error moves boundary atoms and shows as a far larger difference.

``--require 1,3,6,9``: also fail unless some structure has passing runs on every one of those GPU counts.
Exit status 1 when a check fails."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, however this is started
from bench.domain.collect import MARK, parse  # noqa: E402

DEFAULT_TOL = 1e-8  # eV/atom: 3x the largest rounding difference of the Sulis set


def load(sources):
    """The DD records with energies from records files and job logs: dicts with source, tag, gpus, atoms, energy."""
    runs = []
    for src in sources:
        path = Path(src)
        lines = path.read_text(errors="replace").splitlines()
        for line in lines:
            if path.suffix == ".jsonl":
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("kind") != "DD":
                    continue
                data, where = rec["data"], f"{rec.get('log', path.name)} (job {rec.get('job')})"
            else:
                m = MARK.search(line)
                if not m or m.group(1) != "DD":
                    continue
                data, where = parse(m.group(2)), path.name
            if "energy" not in data or "atoms" not in data:
                continue
            runs.append(dict(source=where, tag=data.get("tag", ""), gpus=int(data["gpus"]), atoms=int(data["atoms"]),
                             energy={int(s): float(e) for s, e, *_ in data["energy"]}))
    return runs


def check(runs, tol=DEFAULT_TOL):
    """Per structure (atom count): the reference run and, per GPU count, the largest energy difference per atom and
    the run that has it. Returns {atoms: {"ref": run, "gpus": {g: (worst, run)}}}."""
    by_atoms = defaultdict(list)
    for r in runs:
        by_atoms[r["atoms"]].append(r)
    out = {}
    for atoms, group in sorted(by_atoms.items()):
        ref = min(group, key=lambda r: (r["gpus"], r["source"], r["tag"]))
        per = {}
        for r in group:
            steps = set(r["energy"]) & set(ref["energy"])
            if not steps:
                continue
            d = max(abs(r["energy"][s] - ref["energy"][s]) for s in steps) / atoms
            if r["gpus"] not in per or d > per[r["gpus"]][0]:
                per[r["gpus"]] = (d, r)
        out[atoms] = dict(ref=ref, gpus=per)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", help="collect.py records (.jsonl) or job logs")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL, help="largest difference, eV per atom (default 1e-8)")
    ap.add_argument("--require", default="", help="GPU counts one structure must cover, e.g. 1,3,6,9")
    a = ap.parse_args(argv)
    need = {int(g) for g in a.require.split(",") if g}
    runs = load(a.sources)
    if not runs:
        print("no DD records with energies")
        return 1
    res = check(runs, a.tol)
    failed, covered = [], []
    print(f"{'atoms':>10}  reference          " + "  per GPU count: largest |dE| per atom (eV)")
    for atoms, r in res.items():
        cells = []
        for g, (d, run) in sorted(r["gpus"].items()):
            bad = d > a.tol
            cells.append(f"{g}: {d:.1e}{' FAIL' if bad else ''}")
            if bad:
                failed.append(f"{atoms:,} atoms, {g} GPUs: {d:.2e} eV/atom > {a.tol:.0e} ({run['tag']}, {run['source']})")
        ok = {g for g, (d, _) in r["gpus"].items() if d <= a.tol}
        if need and need <= ok:
            covered.append(atoms)
        print(f"{atoms:>10,}  {r['ref']['gpus']} GPU {r['ref']['tag']:<12} " + "  ".join(cells))
    if need:
        print(f"GPU counts {sorted(need)} all agree on: "
              + (", ".join(f"{a:,} atoms" for a in covered) if covered else "no structure"))
        if not covered:
            failed.append(f"no structure has agreeing runs on every one of {sorted(need)} GPUs")
    for f in failed:
        print("FAIL", f)
    print("ok" if not failed else f"{len(failed)} failure(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
