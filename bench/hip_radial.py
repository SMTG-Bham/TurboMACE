"""Compare paired HIP exact and cubic radial runs from a completed bench.hip report.

Generate the source report with --radials exact spline --event-calls 5.
Time whole calls in the ordinary workers. Nested events measure work inside
those calls in separate processes. Neither includes a fused implementation.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench import suite


def _bytes(report, name):
    value = report[name]
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid capacity for {name}")
    return value


def _storage(report, exact):
    """Held capacities after the timing samples. The aggregate includes scratch exactly once."""
    providers = {k: v for k, v in report.items() if k.startswith("radial ")}
    mode = "exact" if exact else "cubic"
    if not providers or any(k.split()[-1] != mode or (_bytes(report, k) == 0) != exact for k in providers):
        raise ValueError(f"expected every HIP radial operator to use {mode}")
    if sum(providers.values()) != _bytes(report, "spline_tables"):
        raise ValueError("inconsistent spline table sizes")
    names = ("radial_graph_weights", "radial_graph_derivatives", "radial_view_weights",
             "radial_view_derivatives", "radial_exact_scratch")
    held = {name: _bytes(report, name) for name in names}
    if sum(held.values()) != _bytes(report, "radial_exact_held"):
        raise ValueError("inconsistent radial buffer sizes")
    if held["radial_view_weights"] or held["radial_view_derivatives"]:
        raise ValueError("this study requires graph-sized HIP weights, including with tiled receivers")
    if (held["radial_graph_weights"] > 0) != exact or (held["radial_graph_derivatives"] > 0) != exact:
        raise ValueError("unexpected materialised weights or derivatives")
    return dict(**held, spline_tables=report["spline_tables"], radial_exact_held=report["radial_exact_held"],
                radial_exact_planned=_bytes(report, "radial_exact_planned"))


def _times(profile, exact):
    """Sum nested events per call before taking medians. Preserve zeroes at profiler resolution."""
    samples = profile["samples"]
    if not samples or len(samples) != profile["calls"]:
        raise ValueError("missing HIP event samples")
    names = ("radial Wm", "radial dWm", "radial staged final")
    fields = ("direct_weights", "direct_derivatives", "staged_final")
    timings = []
    for sample in samples:
        if sample["engine_calls"] != 1:
            raise ValueError("expected one native evaluation per sample")
        parts = sample["parts_ms"]
        direct = names[0] in parts
        staged = names[2] in parts
        if direct != (names[1] in parts) or (direct or staged) != exact:
            raise ValueError("missing or unexpected final-layer events")
        values = {key: parts.get(name, 0.) for key, name in zip(fields, names)}
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("invalid final-layer timing")
        values["final_total"] = sum(values.values())
        timings.append(values)
    return {k: median(t[k] for t in timings) for k in timings[0]}


def _measure(row):
    case = row["case"]
    if (row["status"] != "success" or row["case_id"] != suite.case_id(case)
            or case["scope"] not in ("graph", "resident") or not case["device"].startswith("hip")
            or case["outputs"] != "efs" or case["radial"] not in ("spline", "exact")):
        raise ValueError("expected successful HIP graph or resident energy, force and stress cases")
    problem = suite._provenance_problem(row)
    if problem:
        raise ValueError(problem)
    accuracy = row["accuracy"]
    errors = accuracy["max_absolute_error"]
    if (accuracy["passed"] is not True or case.get("tolerances") or not accuracy["oracle"]
            or accuracy["absolute_tolerances"] != suite._accuracy_limits(case)
            or any(not 0 <= errors[k] <= accuracy["absolute_tolerances"][k]
                   for k in ("energy_per_atom", "forces", "stress"))):
        raise ValueError("expected passed oracle checks at the default tolerances")
    memory = row["memory"]
    report = memory["hip_engine_memory_report"]
    profile = row["hip_event_profile"]
    if (report["n_edges"] <= 0 or report["n_nodes"] != row["atoms"]
            or profile["radial_layout"] != suite._hip_radial_layout(report)):
        raise ValueError("timed and profiled radial layouts must match on a nonempty graph")
    exact = case["radial"] == "exact"
    timing = row["timing"]
    stats = suite.timing_stats(timing["samples_seconds"], row["atoms"], row["systems"])
    if stats["median_seconds"] != timing["median_seconds"]:
        raise ValueError("inconsistent whole-call timing samples")
    return dict(case_id=row["case_id"], tile_rows=report["tile_rows_active"],
                wall_ms=1000 * stats["median_seconds"], atom_steps_per_second=stats["atoms_per_second"],
                owned_device_peak_bytes=memory["hip_owned_device"]["peak_bytes"],
                process_peak_rss_bytes=memory["process_peak_rss_before_validation_bytes"],
                buffers_bytes=_storage(report, exact), final_layer_ms=_times(profile, exact))


def summarize(report):
    rows = report["results"]
    ids = [row["case_id"] for row in rows]
    if (report["schema_version"] != suite.SCHEMA_VERSION or len(set(ids)) != len(ids)
            or suite._completion_problem(report, ids)):
        raise ValueError("expected a complete, successful HIP benchmark manifest")
    pairs = {}
    for row in rows:
        if problem := suite._timing_problem(report, row):
            raise ValueError(problem)
        case = row["case"]
        key = suite._digest({k: v for k, v in case.items() if k not in ("name", "radial")})
        group = pairs.setdefault(key, {})
        if case["radial"] in group:
            raise ValueError("duplicate radial case")
        group[case["radial"]] = row
    results = []
    for group in pairs.values():
        if set(group) != {"exact", "spline"}:
            raise ValueError("each workload needs one exact and one spline case")
        a, b = group["exact"], group["spline"]
        exact, spline = _measure(a), _measure(b)
        runtime = a["provenance"]["runtime"]
        edges = a["memory"]["hip_engine_memory_report"]["n_edges"]
        if (suite._comparable_provenance(a) != suite._comparable_provenance(b)
                or a["hip_event_profile"]["calls"] != b["hip_event_profile"]["calls"]
                or runtime["hip_extension_sha256"] != b["provenance"]["runtime"]["hip_extension_sha256"]
                or a["atoms"] != b["atoms"] or a["systems"] != b["systems"]
                or edges != b["memory"]["hip_engine_memory_report"]["n_edges"]
                or a["accuracy"]["oracle"] != b["accuracy"]["oracle"]):
            raise ValueError("radial comparison changed the fixture, graph, oracle, binary or runtime")
        results.append(dict(precision=a["case"]["precision"], scope=a["case"]["scope"],
                            atoms=a["atoms"], edges=edges, architecture=runtime["gpu"]["architecture"],
                            model_sha256=a["provenance"]["program_sha256"], exact=exact, spline=spline,
                            exact_over_spline_wall=exact["wall_ms"] / spline["wall_ms"]))
    return {"pairs": results, "note": "Event medians are nested diagnostics. Device peaks cover owned buffers "
            "through timing. Verify exclusive use separately before making a performance claim."}


def estimate(path, repeats, batch):
    """Use the benchmark's CPU neighbour graphs to size the two full-graph buffers."""
    from turbomace import Program, load
    from turbomace.neighbors import build_graph

    if batch < 1 or any(r < 1 for r in repeats):
        raise ValueError("repeat and batch must be positive")
    program = Program.load(str(path))
    widths = {op.output: int(op.attrs["n_out"]) for op in program.ops if op.op == "radial"}
    if not widths or min(widths.values()) < 1 or program.meta.get("embedding"):
        raise ValueError("need a radial model without additional graph inputs")
    model = load(program, device="cpu", radial="exact")
    rows = []
    for repeat in repeats:
        case = {"structure": {"kind": "bulk", "repeat": repeat, "seed": 1}, "batch": batch}
        atoms = suite._structures(case, program.meta["atomic_numbers"])
        graph, _, _ = build_graph(atoms, model.r_max, model.species_of, backend="native")
        edges = len(graph.sender)
        elements = edges * sum(widths.values())
        rows.append(dict(repeat=repeat, atoms=sum(map(len, atoms)), edges=edges,
                         fp32_weight_and_derivative_bytes=2 * 4 * elements,
                         fp64_weight_and_derivative_bytes=2 * 8 * elements))
    return dict(model_sha256=suite._program_hash(program), widths=widths, batch=batch, estimates=rows,
                note="Logical graph weight and derivative bytes for the exact HIP path. Excludes scratch, "
                     "other model state, allocator rounding, graph buffers and any skin edges.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("report", type=Path, nargs="?")
    source.add_argument("--estimate", type=Path, metavar="MODEL.tmace",
                        help="estimate graph weight and derivative bytes on CPU before booking a GPU")
    parser.add_argument("--repeats", type=int, nargs="+", help="bulk repeats for --estimate")
    parser.add_argument("--batch", type=int, help="structures per case for --estimate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.report or args.estimate).resolve() == args.output.resolve():
        parser.error("keep the original input")
    if args.report and (args.repeats or args.batch is not None):
        parser.error("--repeats and --batch require --estimate")
    try:
        if args.estimate:
            result = estimate(args.estimate, args.repeats or [1, 2], args.batch if args.batch is not None else 1)
        else:
            result = summarize(json.loads(args.report.read_text(encoding="utf-8")))
            result["report_sha256"] = suite._file_hash(args.report)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
