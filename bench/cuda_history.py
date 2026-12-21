"""Repeat a fixed MgO case on either side of a changing element set."""
import argparse
import json
from pathlib import Path

if __package__:
    from .cuda_workloads import Case, case_run, errors, fixture, load_model, matrix, packed
else:
    from cuda_workloads import Case, case_run, errors, fixture, load_model, matrix, packed


def history():
    # First occurrence in the systems sweep. Label duplicate element sets too.
    seen = set()
    for c in matrix("systems"):
        if c.system not in seen:
            seen.add(c.system)
            yield c


def main():
    import turbomace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--budget-mib", type=int)
    args = parser.parse_args()
    model, meta = load_model(args.model, args.revision, __file__)
    if args.budget_mib is not None:
        if args.budget_mib < 1:
            parser.error("budget must be positive")
        model.engine.set_options(True, model.spline_tol, args.budget_mib << 20)
    budget = model.spline_mem_budget if args.budget_mib is None else args.budget_mib << 20
    meta["budget_B"] = budget
    print(json.dumps({"metadata": meta}), flush=True)
    oracle = turbomace.load(str(args.model), device="cpu", precision="fp64", radial="exact")
    probe = Case("MgO", 1000)
    a = fixture(probe)
    ref = packed(oracle.compute([a], forces=True, stress=True), probe, a)

    def measure(stage):
        row = case_run(model, probe, blocks=5)
        y = packed(model.compute([a], forces=True, stress=True, skin=0.), probe, a)
        row.update(section="history", stage=stage, notices=list(model.notices), cpu_max=errors(y, ref))
        print(json.dumps(row, allow_nan=False), flush=True)

    measure("initial")
    for c in history():
        # A single call is enough to introduce a new set of chemical elements.
        model.compute([fixture(c)], forces=True, stress=True, skin=0.)
        print(json.dumps(dict(introduce=c.system, notices=list(model.notices))), flush=True)
        if c.system in ("NiAl", "SrTiO3", "LiH", "sheet"):
            measure(c.system)
    measure("final")


if __name__ == "__main__":
    main()
