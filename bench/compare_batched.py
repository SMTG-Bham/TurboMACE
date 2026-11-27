"""Batching: mace-torch through torch-sim vs TurboMACE, over a series of cell sizes and batch sizes.

``B`` independent rattled cells of ``N`` atoms are evaluated per call (energy + forces + stress) after a
small random displacement. For every cell size and batch size the tools are:

* ``mace-serial``        mace-torch ASE calculator, one cell per call, looped over the batch
* ``mace-torchsim``      mace-torch through torch-sim's ``MaceTorchSimModel``, the whole batch in one call
* ``turbomace-serial``   TurboMACE ASE calculators (one per cell), looped
* ``turbomace-torchsim`` TurboMACE ``TorchSimModel``, the whole batch in one call
* ``turbomace-batch``    TurboMACE's native ``compute([atoms, ...])`` (one batched graph, no torch-sim)

The baseline is ``mace-torchsim`` (batched mace-torch): speedups are multiples of it. Results are also
given as throughput in atom-steps/s (``B * N`` atoms per call). Both views are printed unless ``--metric``
selects one.

Examples::

    python -m bench.compare_batched                      # synthetic 128-channel model, CPU (+ GPU if present)
    python -m bench.compare_batched --sizes 64,216 --batches 1,4,16,64 --device gpu \\
        --metric atom-steps --output bench/results/batched.json
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ALL_TOOLS = ["mace-serial", "mace-torchsim", "turbomace-serial", "turbomace-torchsim", "turbomace-batch"]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:large",
                   help="path of a pickled mace-torch model, or synthetic:small|medium|large (default)")
    p.add_argument("--sizes", default="8,64,216", help="comma-separated atoms per cell (a series of cell sizes)")
    p.add_argument("--batches", default="1,2,4,8,16,32", help="comma-separated batch sizes (cells per call)")
    p.add_argument("--tools", default=",".join(ALL_TOOLS),
                   help="comma-separated name[:device[:precision]] from " + ", ".join(ALL_TOOLS) +
                        "; e.g. mace-torchsim:cpu,turbomace-torchsim:gpu")
    p.add_argument("--device", choices=["cpu", "gpu", "auto"], default="auto",
                   help="default device of the tools: gpu = CUDA if available, else the Apple GPU (fp32, not "
                        "supported by mace-torch: its tools fall back to the CPU); auto = gpu if there is one")
    p.add_argument("--precision", choices=["fp64", "fp32"], default=None,
                   help="default fp64 on cpu/cuda, fp32 on the Apple GPU")
    p.add_argument("--metric", choices=["both", "speedup", "atom-steps"], default="both")
    p.add_argument("--baseline", default="mace-torchsim",
                   help="tool (or label) whose speedup column is the reference: a multiple of batched mace-torch "
                        "by default; use mace-serial for a multiple of serial mace-torch")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--jitter", type=float, default=0.002)
    p.add_argument("--threads", type=int, default=None, help="CPU threads (OMP_NUM_THREADS and torch)")
    p.add_argument("--max-atoms", type=int, default=200_000,
                   help="skip combinations with more than this many atoms per call")
    p.add_argument("--max-seconds", type=float, default=300.0,
                   help="skip larger batches of a tool once one call takes longer than this")
    p.add_argument("--plot", default=None, help="write a PNG of the metric against batch size (needs matplotlib)")
    p.add_argument("--output", default=None, help="write the results as JSON")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import copy

    import numpy as np
    import torch

    from bench import compare_common as cc

    if args.threads:
        torch.set_num_threads(args.threads)
    default_device = args.device if args.device != "auto" else ("gpu" if cc.gpu_kind() else "cpu")
    try:
        import torch_sim as ts
    except ImportError:
        ts = None
        print("torch-sim not installed: skipping the torch-sim tools", file=sys.stderr)
    specs = []  # one entry per tool and device
    for token in [t for t in args.tools.split(",") if t]:
        name = token.split(":")[0]
        if name not in ALL_TOOLS:
            raise SystemExit(f"unknown tool {name!r}; choose from {ALL_TOOLS}")
        if ts is None and "torchsim" in name:
            continue
        try:
            spec = cc.parse_tool(token, default_device, args.precision)
        except (RuntimeError, ValueError) as exc:
            print(f"skipping {token}: {exc}", file=sys.stderr)
            continue
        if name.startswith("mace") and spec["kind"] == "mps":
            print(f"{token}: mace-torch cannot run on the Apple GPU; using the CPU (fp64) for it", file=sys.stderr)
            spec = cc.parse_tool(f"{name}:cpu", "cpu", None)
        spec = dict(spec, tool=name, label=f"{name}@{spec['kind']}" + ("" if spec["precision"] == "fp64" else "-fp32"))
        if all(spec["label"] != x["label"] for x in specs):
            specs.append(spec)
    if not specs:
        raise SystemExit("no runnable tools")
    baseline = next((x["label"] for x in specs if x["tool"] == args.baseline or x["label"] == args.baseline), None)

    model = cc.load_mace_model(args.model)
    elements = cc.model_elements(model)
    torch.set_default_dtype(torch.float64)
    resources = {}
    state_cache = {}

    def resource(spec):
        """Model objects shared by all sizes: the mace-torch copy per (device, precision) and one TurboMACE
        model, hence one engine, per tool. Sharing an engine is safe (graph versions come from one process-wide
        counter) but would make the tools evict each other's cached graph and distort the timings."""
        key = (spec["kind"], spec["precision"])
        if key not in resources:
            fp32 = spec["precision"] == "fp32"
            resources[key] = {"mace_model": copy.deepcopy(model).float() if fp32 else copy.deepcopy(model).double(),
                              "dtype": torch.float32 if fp32 else torch.float64,
                              "dev": torch.device(cc.torch_device_name(spec))}
        r = dict(resources[key])
        if spec["tool"].startswith("turbomace"):
            if spec["label"] not in resources:
                resources[spec["label"]] = cc.turbomace_model(model, spec)
            r["tm"] = resources[spec["label"]]
        return r

    def syncer(spec):
        def sync():
            if spec["kind"] == "cuda":
                torch.cuda.synchronize()
            elif spec["kind"] == "mps":
                torch.mps.synchronize()
        return sync

    rows, dead = [], {}
    batch_sizes = [int(b) for b in args.batches.split(",")]
    for size in [int(s) for s in args.sizes.split(",")]:
        for batch in batch_sizes:
            systems = cc.make_structures(size, batch, elements)
            n = len(systems[0])
            total = n * batch
            print(f"\n== {n} atoms x batch {batch} ({total} atoms per call) ==", flush=True)
            if total > args.max_atoms:
                print("  skipped (--max-atoms)")
                continue
            outputs, group = {}, []
            for spec in specs:
                tool = spec["label"]
                row = {"tool": tool, "atoms": n, "batch": batch, "atoms_per_call": total, "status": "ok"}
                if tool in dead:
                    row["status"] = dead[tool]
                    group.append(row)
                    continue
                try:
                    res = resource(spec)
                    run, read = make_runner(spec, systems, args, locals_=dict(
                        cc=cc, torch=torch, np=np, ts=ts, spec=spec, torch_dev=res["dev"], dtype=res["dtype"],
                        sync=syncer(spec), tm=res.get("tm"), mace_model=res["mace_model"], state_cache=state_cache))
                    t0 = time.perf_counter()
                    first = run(perturb_first=False)
                    row["first_call_s"] = round(time.perf_counter() - t0, 2)
                    output = read(first, n)
                    for key, expected in (("energy", (batch,)), ("forces", (total, 3)), ("stress", (batch, 3, 3))):
                        if output[key].shape != expected or not np.isfinite(output[key]).all():
                            raise ValueError(f"{key} must be finite with shape {expected}, got {output[key].shape}")
                    outputs[tool] = output
                    for _ in range(args.warmup):
                        run()
                    times = []
                    for _ in range(args.steps):
                        run.perturb()  # the displacements are drawn outside the timed call (#108)
                        t0 = time.perf_counter()
                        run(perturb_first=False)
                        times.append(time.perf_counter() - t0)
                    row.update(cc.summarize(times))
                    row["atom_steps_per_s"] = total / row["median_s"]
                except Exception as exc:
                    row["status"] = f"failed: {type(exc).__name__}: {str(exc)[:80]}"
                group.append(row)
                if row["status"] == "ok" and row["median_s"] > args.max_seconds:
                    dead[tool] = f"skipped (a call took {row['median_s']:.0f} s)"
                print(f"  {tool:<20s} {row.get('median_s', float('nan')) * 1e3:10.1f} ms/call  {row['status']}",
                      flush=True)
            base = next((r for r in group if r["tool"] == baseline and r["status"] == "ok"), None)
            ref = outputs[baseline] if base is not None else None
            for r in group:
                r["agreement_reference"] = None
                if base is not None and r["status"] == "ok":
                    r["speedup_vs_baseline"] = base["median_s"] / r["median_s"]
                    r["agreement_reference"] = baseline
                    r["max_abs_force"] = float(np.max(np.abs(outputs[r["tool"]]["forces"] - ref["forces"])))
                    r["max_abs_stress"] = float(np.max(np.abs(outputs[r["tool"]]["stress"] - ref["stress"])))
                    r["max_abs_energy_per_atom"] = float(
                        np.max(np.abs(outputs[r["tool"]]["energy"] - ref["energy"])) / n)
            rows += group

    ok = [r for r in rows if r["status"] == "ok"]
    label = lambda r: f"{r['atoms']}x{r['batch']}"  # noqa: E731
    cell = lambda r, f: f(r) if r["status"] == "ok" else r["status"].split(":")[0]  # noqa: E731
    have_base = any(r["tool"] == baseline and r["status"] == "ok" for r in rows)
    if args.metric in ("both", "speedup") and have_base:
        print(f"\nSpeedup over {baseline} (x; rows are atoms-per-cell x batch)")
        print(cc.pivot(rows, label, lambda r: r["tool"],
                       lambda r: cell(r, lambda q: f"{q['speedup_vs_baseline']:.1f}x" if "speedup_vs_baseline" in q else "-"),
                       "atoms x batch"))
    if args.metric in ("both", "atom-steps"):
        print("\nThroughput (atom-steps/s; energy + forces + stress)")
        print(cc.pivot(rows, label, lambda r: r["tool"], lambda r: cell(r, lambda q: f"{q['atom_steps_per_s']:,.0f}"),
                       "atoms x batch"))
    if rows:
        print(f"\nAgreement with {baseline or args.baseline}: max |dF| (eV/A) on the unperturbed batch")
        print(cc.pivot(rows, label, lambda r: r["tool"],
                       lambda r: f"{r['max_abs_force']:.1e}" if "max_abs_force" in r else "unavailable", "atoms x batch"))
    print(f"\nbaseline: {baseline}; median of {args.steps} calls after {args.warmup} warm-up calls; "
          "tools are labelled name@device[-fp32]")
    if args.plot and ok:
        if args.metric == "atom-steps" or not have_base:
            cc.maybe_plot(args.plot, ok, lambda r: r["batch"], lambda r: f"{r['tool']} ({r['atoms']} atoms)",
                          lambda r: r["atom_steps_per_s"], "atom-steps/s", "throughput vs batch size")
        else:
            cc.maybe_plot(args.plot, ok, lambda r: r["batch"], lambda r: f"{r['tool']} ({r['atoms']} atoms)",
                          lambda r: r.get("speedup_vs_baseline"), f"speedup over {baseline} (x)",
                          "speedup vs batch size")
    payload = {"benchmark": "compare_batched", "model": args.model, "baseline": baseline, "requested_baseline": args.baseline,
               "tools": [x["label"] for x in specs], "steps": args.steps,
               "environment": cc.environment(), "results": rows}
    if args.output:
        print("wrote", cc.write_json(args.output, payload))
    return payload



def make_runner(spec, systems, args, locals_):
    """Return ``(run, read)``: ``run(perturb_first=True)`` displaces the batch (``run.perturb``, which the timed loop
    calls before starting its clock) and evaluates it once; ``read(result, n)`` turns its output into numpy
    ``energy`` (B,), ``forces`` (B*N, 3) and ``stress`` (B, 3, 3) for the agreement check."""
    cc, torch, np, ts = locals_["cc"], locals_["torch"], locals_["np"], locals_["ts"]
    dev, dtype, sync = locals_["torch_dev"], locals_["dtype"], locals_["sync"]
    tool = spec["tool"]
    rng = np.random.default_rng(0)
    jitter = args.jitter
    batch = len(systems)

    if tool in ("mace-serial", "turbomace-serial"):
        atoms = [a.copy() for a in systems]
        if tool == "mace-serial":
            state_cache = locals_["state_cache"]
            calc = state_cache.get(("mace-calc", spec["label"]))
            if calc is None:
                from mace.calculators import MACECalculator

                cc.check_mace_device(spec)
                torch.set_default_dtype(dtype)
                calc = state_cache[("mace-calc", spec["label"])] = MACECalculator(
                    models=locals_["mace_model"], device=cc.torch_device_name(spec),
                    default_dtype="float32" if dtype == torch.float32 else "float64")
            for a in atoms:
                a.calc = calc
        else:
            from turbomace.ase import TurboMACECalculator

            for a in atoms:
                a.calc = TurboMACECalculator(locals_["tm"])

        def perturb():
            for a in atoms:
                a.positions += jitter * rng.normal(size=a.positions.shape)

        def run(perturb_first=True):
            if perturb_first:
                perturb()
            if tool == "mace-serial":
                torch.set_default_dtype(dtype)
            out = []
            for a in atoms:
                out.append((a.get_potential_energy(), a.get_forces(), a.get_stress()))
            return out

        def read(result, n):
            from ase.stress import voigt_6_to_full_3x3_stress

            return {"energy": np.array([r[0] for r in result]), "forces": np.concatenate([r[1] for r in result]),
                    "stress": voigt_6_to_full_3x3_stress(np.array([r[2] for r in result]))}

        run.perturb = perturb
        return run, read

    if tool == "turbomace-batch":
        atoms = [a.copy() for a in systems]

        def perturb():
            for a in atoms:
                a.positions += jitter * rng.normal(size=a.positions.shape)

        def run(perturb_first=True):
            if perturb_first:
                perturb()
            return locals_["tm"].compute(atoms, forces=True, stress=True)

        def read(result, n):
            return {key: np.asarray(result[key]) for key in ("energy", "forces", "stress")}

        run.perturb = perturb
        return run, read

    # torch-sim tools: one batched state
    state = ts.io.atoms_to_state([a.copy() for a in systems], device=dev, dtype=dtype)
    if tool == "mace-torchsim":
        from mace.calculators.mace_torchsim import MaceTorchSimModel

        torch.set_default_dtype(dtype)
        model = MaceTorchSimModel(locals_["mace_model"], device=dev, dtype=dtype)
    else:
        from turbomace.torchsim import TorchSimModel

        model = TorchSimModel(locals_["tm"], device=dev, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(0)

    def perturb():
        noise = jitter * torch.randn(state.positions.shape, generator=gen, dtype=torch.float64)
        state.positions = state.positions + noise.to(device=dev, dtype=dtype)
        sync()

    def run(perturb_first=True):
        if perturb_first:
            perturb()
        out = model(state)
        res = {k: out[k].detach().cpu().numpy() for k in ("energy", "forces", "stress")}
        sync()
        return res

    def read(result, n):
        return result

    run.perturb = perturb
    return run, read


if __name__ == "__main__":
    main()
