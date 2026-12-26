"""check_energies.py SOURCE [SOURCE ...] [--tol EV_PER_ATOM] [--require 1,3,6,9] -- the domain-decomposition runs of
one structure must give the same potential energies on every GPU count.

A SOURCE is a records file written by ``collect.py`` (``.jsonl``) or a job log (its ``DD`` lines). ``dd.py`` logs the
potential energy at every log step, and its Langevin noise is hashed from atom ids, so runs of the same structure
follow the same trajectory on any number of ranks, in any memory mode, up to summation order. Runs are grouped by
atom count (one SrTiO3 supercell each); each run's energy at every step it shares with the reference (the 1-GPU run
of that structure, else its smallest GPU count) may differ by at most ``--tol`` eV per atom. The expected
difference is summation-order rounding, far below the tolerance; a halo or exchange error moves boundary atoms and
shows as a far larger difference.

``--require 1,3,6,9``: also fail unless some structure has passing runs on every one of those GPU counts.
Exit status 1 when a check fails."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, however this is started
from bench.domain.collect import MARK, job_of, parse  # noqa: E402

DEFAULT_TOL = 1e-8  # eV/atom: well above the summation-order rounding difference


def records(sources):
    """Yield each DD record with its source, including older runs without an energy trace."""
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
                data, job, where = rec["data"], rec.get("job"), rec.get("log", path.name)
            else:
                m = MARK.search(line)
                if not m or m.group(1) != "DD":
                    continue
                data, where, job = parse(m.group(2)), path.name, job_of(path)
            if not isinstance(data, dict) or "raw" in data:
                raise ValueError(f"{where} contains an unreadable DD record")
            # Prefer the engine's job id to collect.py's filename guess.
            # A numeric suffix on a log can also be a timestamp.
            job = data.get("job") or job
            if job:
                data["job"] = str(job)
                where = f"{where} (job {job})"
            yield data, where


def energy_run(data, where):
    """Validate before reducing a trace. A duplicate step must never hide a bad energy."""
    for key in ("atoms", "gpus"):
        if type(data.get(key)) is not int or data[key] <= 0:
            raise ValueError(f"{where} needs a positive integer for {key}")
    trace = data.get("energy")
    if not isinstance(trace, list) or not trace:
        raise ValueError(f"{where} needs a nonempty energy trace")
    energy = {}
    for row in trace:
        if not isinstance(row, list) or len(row) < 2:
            raise ValueError(f"{where} contains an invalid energy row")
        step, value = row[:2]
        if type(step) is not int or step < 0 or step in energy:
            raise ValueError(f"{where} contains an invalid or duplicate energy step {step!r}")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{where} needs a finite energy at step {step}")
        energy[step] = float(value)
    return dict(source=where, tag=data.get("tag", ""), gpus=data["gpus"], atoms=data["atoms"], energy=energy)


def load(sources):
    """Read energy traces, skipping historical DD records that did not log energies."""
    return [energy_run(data, where) for data, where in records(sources) if "energy" in data]


def counts(text):
    try:
        result = tuple(int(g) for g in text.split(","))
    except ValueError:
        result = ()
    if not result or min(result) <= 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("expected distinct, positive GPU counts separated by commas")
    return result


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
                raise ValueError(f"{r['source']} and {ref['source']} share no energy steps for {atoms:,} atoms")
            d = max(abs(r["energy"][s] - ref["energy"][s]) for s in steps) / atoms
            if r["gpus"] not in per or d > per[r["gpus"]][0]:
                per[r["gpus"]] = (d, r)
        out[atoms] = dict(ref=ref, gpus=per)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sources", nargs="+", help="collect.py records (.jsonl) or job logs")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL, help="largest difference, eV per atom (default 1e-8)")
    ap.add_argument("--require", type=counts, default=(), help="GPU counts one structure must cover, e.g. 1,3,6,9")
    a = ap.parse_args(argv)
    if not math.isfinite(a.tol) or a.tol < 0:
        ap.error("--tol must be finite and nonnegative")
    need = set(a.require)
    try:
        runs = load(a.sources)
        res = check(runs, a.tol)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print("FAIL", exc)
        return 1
    if not runs:
        print("no DD records with energies")
        return 1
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
