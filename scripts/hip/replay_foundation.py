#!/usr/bin/env python3
"""Replay archived fp32 exact graphs on CPU without a GPU or pickle checkpoint.

Use a local diagnostic report and its adjacent .tmace and .npz files from
qualify_foundation.py. This comparison cannot certify an accelerator.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import qualify_foundation as qualification
else:
    import qualify_foundation as qualification


def frames(coverage):
    from ase import Atoms

    cases = {}
    for row in coverage["geometries"]:
        name, geometry = row["name"], row["geometry"]
        if name in cases or qualification.json_hash(geometry) != row["sha256"]:
            raise ValueError(f"duplicate geometry or digest mismatch for {name}")
        atoms = Atoms(**geometry)
        if not len(atoms) or len(atoms) != row["n_atoms"]:
            raise ValueError(f"atom count mismatch for {name}")
        cases[name] = atoms
    if not cases:
        raise ValueError("no geometries in diagnostic report")
    return cases


def checked_graph(arrays, group, model, n_edges):
    """Require the recorded geometry and validate the native indices before dispatch."""
    from turbomace import Graph

    n = sum(len(atoms) for _, atoms in group)
    shapes = dict(positions=(n, 3), species=(n,), system=(n,), sender=(n_edges,),
                  receiver=(n_edges,), shifts=(n_edges, 3))
    if set(arrays) != set(shapes):
        raise ValueError("incomplete or unexpected graph inputs")
    for key, shape in shapes.items():
        expected = np.float64 if key in ("positions", "shifts") else np.int32
        if arrays[key].shape != shape or arrays[key].dtype != expected:
            raise ValueError(f"invalid layout for graph {key}")
    graph = Graph(**arrays, n_systems=len(group), version=-1)
    start = 0
    for i, (_, atoms) in enumerate(group):
        part = slice(start, start + len(atoms))
        if (not np.all(graph.system[part] == i)
                or not np.array_equal(graph.positions[part], atoms.positions)
                or not np.array_equal(graph.species[part], model.species_of(atoms.numbers))):
            raise ValueError("graph and geometry disagree")
        start += len(atoms)
    for indices in (graph.sender, graph.receiver):
        if np.any(indices < 0) or np.any(indices >= n):
            raise ValueError("invalid graph atom index")
    if np.any(graph.system[graph.sender] != graph.system[graph.receiver]):
        raise ValueError("edge joins different systems")
    return graph


def rounded_parameters(program):
    """Cast non-offset parameter tensors through fp32, leaving metadata and the source export intact."""
    offsets = {key for op in program.ops if op.op == "energy" for key in op.params.values()}
    names = {key for op in program.ops for key in op.params.values()} - offsets
    tensors = dict(program.tensors)
    changed, count, peak = 0, 0, 0.
    for name in sorted(names):
        x = tensors[name]
        if x.dtype != np.float64:
            continue
        with np.errstate(over="ignore"):
            rounded = x.astype(np.float32).astype(np.float64)
        if not np.isfinite(rounded).all():
            raise ValueError(f"nonfinite parameter after fp32 rounding: {name}")
        tensors[name] = rounded
        count += 1
        changed += int(np.count_nonzero(x != rounded))
        peak = max(peak, float(np.max(np.abs(x - rounded), initial=0.)))
    if not count:
        raise ValueError("expected fp64 parameters for the weight control")
    return replace(program, tensors=tensors), dict(tensors=count, changed_values=changed,
                                                  peak_cast_shift=peak, preserved=sorted(offsets))


def repeated_outputs(model, graph, row):
    first = {k: v.copy() for k, v in model.compute_graph(graph, node_energy=True).items()}
    repeat = model.compute_graph(graph, node_energy=True)
    if (set(first) != set(repeat) or set(first) != set(row["identical_repeat"])
            or not all(val is True for val in row["identical_repeat"].values())
            or not all(np.array_equal(v, repeat[k]) for k, v in first.items())):
        raise ValueError(f"missing or non-repeating graph outputs for {row['group']}")
    return first


def batch_result(values):
    """Restore the oracle's one-system batch dimension for a direct comparison."""
    return {k: np.asarray(v)[None] if k in ("energy", "stress") else v for k, v in values.items()}


def compare_group(directory, model, row, group, oracle, backend, arrays, controls):
    graph = checked_graph(arrays, group, model, row["n_edges"])
    recorded = qualification.load_arrays(directory, row["outputs"])
    cpu = repeated_outputs(model, graph, row)
    if set(cpu) != set(recorded):
        raise ValueError(f"missing or unexpected recorded arrays for {row['group']}")
    limits = qualification.LIMITS["fp32", "exact"]
    comparisons = []
    for data, replay, reported in zip(qualification.graph_cases(group, recorded),
                                      qualification.graph_cases(group, cpu), row["cases"], strict=True):
        name, atoms, saved = data
        _, _, observed = replay
        periodic = bool(atoms.pbc.all())
        reference = oracle[name]
        original = qualification.absolute_errors(reference, saved, len(atoms), periodic, backend)
        if (reported["name"] != name or original.keys() != reported["errors"].keys()
                or any(not np.isclose(v, reported["errors"][k], rtol=1e-10, atol=1e-14) for k, v in original.items())):
            raise ValueError(f"recorded errors disagree with the arrays for {name}")
        current = qualification.absolute_errors(reference, observed, len(atoms), periodic, "CPU")
        delta = qualification.absolute_errors(batch_result(saved), observed, len(atoms), periodic, "CPU")
        comparisons.append(dict(name=name, recorded_vs_oracle=original, cpu_vs_oracle=current,
                                cpu_vs_recorded=delta,
                                recorded_over_limit=[k for k, v in original.items() if v > limits[k]],
                                cpu_over_limit=[k for k, v in current.items() if v > limits[k]]))
    if controls:
        original_cases, rounded_cases = (qualification.graph_cases(group, repeated_outputs(m, graph, row))
                                         for m in controls)
        for case, (_, atoms, base), (_, _, test) in zip(comparisons, original_cases, rounded_cases, strict=True):
            periodic = bool(atoms.pbc.all())
            for label, values in (("fp64", base), ("rounded", test)):
                errors = qualification.absolute_errors(oracle[case["name"]], values, len(atoms), periodic, "CPU")
                case[label + "_vs_oracle"] = errors
                case[label + "_over_limit"] = [k for k, v in errors.items() if v > limits[k]]
            case["rounded_vs_fp64"] = qualification.absolute_errors(batch_result(base), test, len(atoms), periodic, "CPU")
    return dict(group=row["group"], order=row["order"], n_edges=graph.sender.size, graph_sha256=row["graph"]["sha256"],
                identical=all(np.array_equal(cpu[k], v) for k, v in recorded.items()), cases=comparisons)


def replay_head(directory, model, cases, oracle, rows, backend, controls):
    groups = [[name] for name in cases] + [list(cases)[:3]]
    if len(rows) != 2 * len(groups):
        raise ValueError("expected two orders for each single graph and the batch")
    results = []
    for i, names in enumerate(groups):
        group = [(name, cases[name]) for name in names]
        for order, row in zip(("native", "permuted"), rows[2*i:2*i+2]):
            if row["group"] != names or row["order"] != order:
                raise ValueError(f"expected {order} graph for {names}")
            arrays = qualification.load_arrays(directory, row["graph"])
            if order == "native":
                original = arrays
            else:
                perm = np.random.default_rng(202).permutation(len(original["sender"]))
                for key in ("sender", "receiver", "shifts"):
                    if not np.array_equal(original[key][perm], arrays[key]):
                        raise ValueError(f"incorrect edge permutation for {names}")
            results.append(compare_group(directory, model, row, group, oracle, backend, arrays, controls))
    return results


def replay(report_path, program_dir=None, *, weight_control=False):
    from turbomace import Program, _isa, load

    report = json.loads(report_path.read_text(encoding="utf-8"))
    backend = report["backend"]
    purposes = {"CPU": "cpu_control", "HIP": "hip_qualification"}
    if (report.get("schema_version") != 1 or not report.get("diagnostics")
            or backend not in purposes or report["purpose"] != purposes[backend]
            or report["status"] not in ("failed", "passed") or "finished" not in report):
        raise ValueError("expected a completed foundation report made with --diagnostics")
    cases = frames(report["coverage"])
    heads = report["coverage"]["heads"]
    if not heads or len(set(heads)) != len(heads) or heads != [p["head"] for p in report["programs"]]:
        raise ValueError("missing or ambiguous model heads")
    modes = [m for m in report["modes"] if (m["precision"], m["radial"]) == ("fp32", "exact")]
    if [m["head"] for m in modes] != heads:
        raise ValueError("expected one fp32 exact mode per head")
    directory = report_path.parent
    limits = qualification.LIMITS["fp32", "exact"]
    result = dict(schema_version=1, purpose="cpu_graph_replay", precision="fp32", radial="exact",
                  source_sha256=qualification.sha256(report_path), source_backend=backend, source_status=report["status"],
                  checkpoint_sha256=report["checkpoint"]["sha256"], cpu_isa=_isa.name,
                  cpu_extension_sha256=qualification.sha256(_isa.cpu.__file__),
                  cpu_compile_features=getattr(_isa.cpu, "cpu_compile_features", None),
                  units=qualification.UNITS, limits=limits, heads=[])
    for i, (program, mode) in enumerate(zip(report["programs"], modes, strict=True)):
        path = (program_dir or directory) / f"head-{i}.tmace"
        if qualification.sha256(path) != program["sha256"]:
            raise ValueError(f"program SHA256 mismatch for {path.name}")
        if mode["limits"] != limits or set(program["oracle"]) != set(cases):
            raise ValueError("expected the original fp32 limits and all oracle cases")
        oracle = {name: qualification.load_arrays(directory, record) for name, record in program["oracle"].items()}
        subject = Program.load(str(path))
        options = dict(device="cpu", radial="exact", elements=report["coverage"]["elements"])
        model = load(subject, precision="fp32", **options)
        qualification.check_engine(model, None, "fp32")
        head = dict(head=program["head"], program_sha256=program["sha256"])
        controls = []
        if weight_control:
            rounded, head["weight_control"] = rounded_parameters(subject)
            controls = [load(source, precision="fp64", **options) for source in (subject, rounded)]
            for control in controls:
                qualification.check_engine(control, None, "fp64")
        head["graphs"] = replay_head(directory, model, cases, oracle, mode["fixed_graphs"], backend, controls)
        for engine in (model, *controls):
            qualification.check_radial_path(engine, {"radial": "exact"})
        result["heads"].append(head)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="qualification.json or cpu-control.json from --diagnostics")
    parser.add_argument("--program-dir", type=Path, help="directory of matching head-N.tmace files (default: beside report)")
    parser.add_argument("--weight-control", action="store_true",
                        help="also run fp64 before and after rounding non-offset parameters through fp32")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file of per-graph differences")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    result = replay(args.report, args.program_dir, weight_control=args.weight_control)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
    print(f"Replayed {result['source_backend']} graphs on CPU, original report {result['source_status']}.")
    for head in result["heads"]:
        graphs = head["graphs"]
        same = sum(row["identical"] for row in graphs)
        print(f"{head['head']}: {same}/{len(graphs)} graphs reproduced every output exactly.")
        cases = [case for row in graphs for case in row["cases"]]
        recorded = sum(bool(case["recorded_over_limit"]) for case in cases)
        current = sum(bool(case["cpu_over_limit"]) for case in cases)
        print(f"  Over the oracle limits, counting each order and batch separately: "
              f"recorded {recorded}/{len(cases)}, CPU {current}/{len(cases)}.")
        labels = ["recorded_vs_oracle", "cpu_vs_oracle", "cpu_vs_recorded"]
        if args.weight_control:
            labels.extend(["fp64_vs_oracle", "rounded_vs_oracle", "rounded_vs_fp64"])
            for name in ("fp64", "rounded"):
                misses = sum(bool(case[name + "_over_limit"]) for case in cases)
                print(f"  {name} over fp32 limits: {misses}/{len(cases)}")
        for label in labels:
            errors = [case[label] for case in cases]
            maxima = {k: max(e[k] for e in errors if k in e) for k in result["limits"] if any(k in e for e in errors)}
            print(f"  {label}: " + ", ".join(f"{k} {v:.4g} {result['units'][k]}" for k, v in maxima.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
