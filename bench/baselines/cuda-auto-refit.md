# CUDA spline table history after neighbour reuse

**Reject automatic refitting on the sixteenth list hit.** This screen
measured how quickly the model repays refitting costs after seeing
several element sets. Refitting can remove large per-edge weight
buffers and restore cubic interpolation within the original budget.
That improves warm timings substantially. Later calls can then
reintroduce evicted elements, and fitting again can cost more than
the saved work. No automatic eviction or budget change ships.

## Switching materials

The [full timing and memory rows](cuda-auto-refit.csv) include the
first 32 and all 192 calls per material, together with medians over
the remaining five blocks. Warm the model first with one tight search
each on MgO, Si, Cu, NiAl, SrTiO₃, LiH and a carbon sheet, then run
MgO, SrTiO₃, MgO and Si in that order. Use the first size of each
system in the [systems sweep](../cuda_workloads.py) for priming,
except for 1,000 atoms of MgO. Reset the automatic list and probe
before each measurement. Time synchronised 32-frame smooth cycles.

The B200 MPA-0 silicon block at 216 atoms improved from 0.355 to
0.183 ms once warm. Including the first 32 calls it went from 0.369
to 0.499 ms per step across all 192 calls. OMAT-0 went from 0.365 to
0.538 ms. On the A100 the same MPA-0 switch went from 0.714 to
2.887 ms including the refit.
On the RTX 3060 that silicon block rose from 1.862 to 11.684 ms even
though the initial MgO block fell from 15.037 to 10.230 ms.
The trial would have to regain its lost time on
later calls that may never arrive. Compare complete material sequences
before deciding whether to change the current policy. For known long
runs on one composition, measure a separate model instance for that
composition, including startup. See also the [budget sweep](cuda-workloads.md).

## Steady state after priming

These are paired `bench.suite compare` results for static MgO at 768 MiB,
one host thread, one structure, CUDA fp32 spline energy, forces and
stress. The table shows old → trial. RSS is the process peak before
validation. Device snapshots in the CSV include native memory but can
miss transient peaks. PyTorch peaks exclude native allocations.
The small fixed budget reproduces the desktop fallback on the clusters.
It is below their default. Each worker primed the same elements
through SrTiO₃ and excluded setup and warm-up from timing.

| GPU | Model | Case | ms/step | Atom-steps/s | Peak RSS, MiB | Saved |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 216 | 3.218 → 1.361 | 67,123 → 158,657 | 5,077.8 → 5,079.4 | 57.7% |
| RTX 3060 | MPA-0 | 1000 | 14.465 → 5.541 | 69,134 → 180,467 | 5,069.5 → 5,074.6 | 61.7% |
| RTX 3060 | OMAT-0 | 216 | 3.197 → 1.340 | 67,572 → 161,221 | 4,789.9 → 4,790.3 | 58.1% |
| RTX 3060 | OMAT-0 | 1000 | 14.620 → 5.483 | 68,398 → 182,395 | 4,790.6 → 4,791.0 | 62.5% |
| A100 | MPA-0 | 216 | 1.099 → 0.493 | 196,461 → 438,128 | 1,708.2 → 1,708.9 | 55.2% |
| A100 | MPA-0 | 1000 | 4.213 → 1.514 | 237,386 → 660,369 | 1,707.5 → 1,702.3 | 64.1% |
| A100 | OMAT-0 | 216 | 1.097 → 0.495 | 196,861 → 436,166 | 1,424.1 → 1,420.2 | 54.9% |
| A100 | OMAT-0 | 1000 | 4.216 → 1.509 | 237,176 → 662,754 | 1,419.5 → 1,420.5 | 64.2% |
| B200 | MPA-0 | 216 | 0.563 → 0.249 | 383,622 → 868,265 | 1,005.5 → 1,006.2 | 55.8% |
| B200 | MPA-0 | 1000 | 1.851 → 0.609 | 540,166 → 1,643,316 | 1,009.9 → 1,011.6 | 67.1% |
| B200 | OMAT-0 | 216 | 0.562 → 0.247 | 384,100 → 873,230 | 1,009.3 → 1,006.8 | 56.0% |
| B200 | OMAT-0 | 1000 | 1.841 → 0.607 | 543,103 → 1,647,452 | 1,015.1 → 1,015.8 | 67.0% |

Maximum differences in eV/atom, eV/Å and eV/Å³

- Warm gate against CPU exact radial, 1.475e-07 / 2.494e-06 / 1.461e-08.
- Last frame of each switching block against a fresh search after that stage, 2.435e-08 / 8.304e-07 / 2.741e-09.

The candidate used the ordinary fitter and validation at the original
budget. Replacing a quintic table with a cubic one can change interpolated
values and derivatives. There is no exact-arithmetic equality claim.

## Reproduction

- Parent `ba24f2b62c58d56da15a0e2068e262a7b5aa890b` with identical native binaries. Trial-only SHA-256 for `python/turbomace/model.py` is `a9a537261bd849ba5b8cf7f673a9f68bf8202cb86fb1231ee0f9db1a0edb68cd` and for `python/turbomace/_auto_skin.py` is `d36ec51600b02dd062d94c5898309c78fc4b7047544b16dde37d913d01250b81`. The discarded trial permitted a refit only for an automatic fp32 spline model without pinned elements, a positive budget, no explicit quintic override and a materialised radial plan. On hit 16 it called `set_present_elements` with sorted unique species from the verified reference. No supported API changed.
- RTX 3060 WSL `rtx-refit`, A100 job 65140783, B200 job 1023909. Switching driver SHA-256 `7b9e2d550e4d2dd42ba0f4c41ed41eb1b732e0212b40332cb66e524242220f80`. The separate `sx.jsonl` files in these runs benchmark the unmodified parent, before applying the refit trial.
- Copy `bench/cuda_workloads.py` to `limits_fixture.py` at the root of a benchmark copy, and use this identical priming patch in both arms. Staged runner SHA-256 `1ebba5a31d2118f128079b20fafde616fb83432fc4ef56c123e7503c5a0dbb77`.

```diff
--- a/bench/suite.py
+++ b/bench/suite.py
@@ -662,11 +662,15 @@
         raise UnsupportedCase("checkpoint requires graph features; feature fixtures are not yet supported")
     atoms = _structures(case, program.meta["atomic_numbers"])
     model = turbomace.load(program, device=device, radial=case["radial"],
-                          precision=case["precision"], spline_tol=case["spline_tol"])
+                          precision=case["precision"], spline_tol=case["spline_tol"], spline_mem_budget=768 << 20)
+    from limits_fixture import Case, fixture
+    prefix = [fixture(Case(k, n)) for k, n in [("MgO", 1000), ("Si", 8), ("Cu", 32), ("NiAl", 32), ("SrTiO3", 40)]]
+    for prior in prefix:
+        model.compute([prior], forces=True, stress=True, skin=0.)
     graph, cells, pbcs = build_graph(atoms, model.r_max, model.species_of,
                                     backend=case["neighbor_backend"])
     graph.version = 1 if case["cache"] else -1
-    fixture_arrays = {}
+    fixture_arrays = {f"pre{i}": v.positions for i, v in enumerate(prefix)}
     for i, at in enumerate(atoms):
         fixture_arrays.update({f"{i}.positions": at.positions, f"{i}.numbers": at.numbers,
                                f"{i}.cell": at.cell.array, f"{i}.pbc": at.pbc})
```

Save as `refit.json` and run `python -m bench.suite run --config refit.json --model MODEL.tmace --require-all --output REPORT.json` for each arm. Compare using `python -m bench.suite compare BASE.json TRIAL.json`.

```json
{
  "schema_version": 1,
  "name": "cuda-element-history",
  "defaults": {
    "device": "cuda",
    "threads": 1,
    "scope": "e2e",
    "outputs": "efs",
    "radial": "spline",
    "precision": "fp32",
    "warmup": 64,
    "samples": 9,
    "iterations": 32,
    "structure": {
      "kind": "mgo",
      "seed": 13
    }
  },
  "cases": [
    {
      "name": "history-216",
      "structure": {
        "repeat": 3
      }
    },
    {
      "name": "history-1000",
      "structure": {
        "repeat": 5
      }
    }
  ]
}
```
