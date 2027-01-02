# CUDA spline padding for bounded motion

19 December 2026. Two cases repeatedly paid for new neighbours on fixed
cells. First, a jump outside the usual initial probe could still fit in
a moderately wider list. Second, a 0.64 Å list could expire after 12–19
hits and keep being rebuilt at the same width. Both now try 0.8 Å on
the portable path. The first case requires 216–1,024 atoms, full
periodicity, unchanged cell and sampled displacement below 0.4 Å.
The second applies to the existing 128–1,024 atom fixed-cell growth
rule for widths from 0.64 Å up to but excluding 0.8 Å.

Neither decision permits reuse. The old full-geometry test still controls
every hit. The [Lean checks](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) show that common
translation cancels and that two endpoint bounds with sum below the
skin suffice given the triangle-inequality bound. The runtime computes
centred residuals and uses floating-point margins. Atoms outside the
sample can invalidate the whole list. Fitting, validation, the physical
cutoff and explicit skins are unchanged.

## Matched gate

Native one-item sequences, MgO, 1,000 atoms, energy, forces and stress
with CUDA fp32 splines. Median wall time over nine 32-step samples after
64 warm-up calls. Peak process RSS excludes the CPU validation pass.
Arrows compare the prior and new defaults on the same device and export.
See the [additional trajectories](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-motion.csv) for Si, sheared
MgO, unrelated displacements and changing cells. Those rows also give
PyTorch allocation peaks and device snapshots. Neither measures peak
native CUDA allocations.

| GPU | Model | Case | ms/step | Atom-steps/s | Peak RSS, MiB | Saved |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | jump | 11.012 → 9.053 | 90,810 → 110,466 | 4,456.4 → 4,456.5 | 17.8% |
| RTX 3060 | MPA-0 | fast | 8.253 → 8.213 | 121,170 → 121,751 | 4,455.5 → 4,460.5 | 0.5% |
| RTX 3060 | OMAT-0 | jump | 10.450 → 8.384 | 95,696 → 119,273 | 4,481.4 → 4,478.9 | 19.8% |
| RTX 3060 | OMAT-0 | fast | 7.597 → 7.514 | 131,628 → 133,082 | 4,474.1 → 4,473.3 | 1.1% |
| A100 | MPA-0 | jump | 2.481 → 1.664 | 403,033 → 600,946 | 1,042.7 → 1,043.4 | 32.9% |
| A100 | MPA-0 | fast | 1.746 → 1.670 | 572,717 → 598,971 | 1,040.0 → 1,037.9 | 4.4% |
| A100 | OMAT-0 | jump | 2.394 → 1.670 | 417,775 → 598,706 | 1,063.0 → 1,058.8 | 30.2% |
| A100 | OMAT-0 | fast | 1.728 → 1.680 | 578,609 → 595,194 | 1,057.6 → 1,060.4 | 2.8% |
| B200 | MPA-0 | jump | 1.251 → 0.720 | 799,307 → 1,389,353 | 988.8 → 987.5 | 42.5% |
| B200 | MPA-0 | fast | 0.764 → 0.723 | 1,308,113 → 1,382,763 | 989.5 → 990.4 | 5.4% |
| B200 | OMAT-0 | jump | 1.259 → 0.717 | 794,504 → 1,395,593 | 987.9 → 989.9 | 43.1% |
| B200 | OMAT-0 | fast | 0.764 → 0.722 | 1,308,239 → 1,385,927 | 989.2 → 986.6 | 5.6% |

All 12 comparisons passed the 3% gate. Small fast-case savings on the
desktop (0.5–1.1%) are within ordinary timing variation. The additional
unrelated and strain controls include swings up to 1.13% slower.
Neither exercises the new width on these inputs.

The jump inputs are independent offsets of up to 0.12 Å per component
around **one reference**. They can share a neighbour list. Each pair
of frames differs by at most 0.24√3 Å per site. Symmetrix 0.3.1 already
has a 1 Å default skin. A default comparison does not isolate fresh
neighbour searches. For a discontinuity control we added a 0.9 Å
x translation to every other jump frame. The fast case uses a smooth
sinusoid scaled by 0.09 Å. See [the fixture generator](../cuda_workloads.py).

In a separate 32-call B200 jump profile, the baseline visited
`_compute_chunk_cuda_once` 32 times. The trial submitted a prepared graph
32 times. For the additional trajectories discard two cycles then take
the median of five with device synchronisation at cycle boundaries.
Replay the entire cycle outside the timer to compare each output to a
fresh search. Maximum absolute errors in eV/atom, eV/Å and eV/Å³

- All motion controls against `skin=0`, 7.172e-08 / 1.138e-06 / 7.924e-09.
- Final gate geometries against CPU exact radial, 1.156e-07 / 2.438e-06 / 7.47e-09.

## Provenance

- Parent `9bcd4c312a1a45b3adb3190ecb547c804d589e73`. The staged baseline used the [size extension](cuda-auto-limits.md). The only inference change is `python/turbomace/_auto_skin.py`, SHA-256 `571b26b4e3da23e53f865370ab95dc95a2e124de98f47f96d56ca29cc8ce1f17` → `6ccf76d370fb0566bc5d0ce3aad8e8b5788add811cff62d9944154be2ffc9243`. Native binaries are identical within each pair.
- RTX 3060 WSL run `rtx-motion`, BlueBEAR A100 job 65140624 and Baskerville B200 job 1023908. Additional moving driver `motion_calls.py` SHA-256 `c83f1d67e3b9d8ec10b8633f1a2cbd23c3af65875c3246345ad6943534a0a4b2`.
- Run [`lean proofs/Verlet.lean`](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) and `python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py -k portable` with all three exported model paths set. An initial test on the B200 incorrectly required a rebuild at 0.6 Å. The two largest centred residuals still fit. The corrected test covers both a valid 0.6 Å displacement and an invalid 0.9 Å displacement. B200 job 1023909 reran it on the identical engine. All 51 selected tests passed on each GPU.

## Reproduce the motion gate

In an isolated benchmark tree copy `bench/cuda_workloads.py` to
`limits_fixture.py` at the project root and apply the following change to
the **same** benchmark runner in both arms. The fixture hash includes all
32 frames. Freeze the final frame for CPU validation. The staged
`bench/suite.py` has SHA-256 `cf1cf38190f78cf664db199a2b73976a0cd1032e9a77a0e1be671dff917878da`.

```diff
--- a/bench/suite.py
+++ b/bench/suite.py
@@ -701,7 +701,15 @@
     elif scope == "e2e":
         if case["neighbor_backend"] != "native":
             raise UnsupportedCase("compute(atoms) uses the native neighbor backend")
-        run = lambda: model.compute(atoms, forces=force, stress=stress)
+        from limits_fixture import frames
+        from itertools import cycle
+        xyz = frames(atoms[0], case["name"].split("-")[-1])[0]
+        provenance["fixture_sha256"] = _array_hash({**fixture_arrays, "frames": xyz})
+        replay = cycle(xyz)
+        def run():
+            if replay is not None:
+                atoms[0].positions[:] = next(replay)
+            return model.compute(atoms, forces=force, stress=stress)
         scope_description = "compute(atoms): neighbor construction, engine and host transfers included"
     elif scope == "ase":
         from turbomace.ase import TurboMACECalculator
@@ -784,6 +792,7 @@
                                      "excludes hipBLAS workspace, runtime/driver, pinned host and external allocations")
     memory["process_peak_rss_before_validation_bytes"] = _peak_rss_bytes()
     profile = _profile_pass(model, run, sync, int(os.environ.get("TM_BENCH_PROFILE_CALLS", "3")))
+    replay = None  # freeze the last timed geometry for validation and repeats
     # Validation happens after timings so the oracle cannot inflate warmed caches,
     # allocator state or the timed GPU memory snapshots.
     if scope == "neighbors":
```

Save this as `motion.json`. Run `python -m bench.suite run --config motion.json --model MODEL.tmace --require-all --output REPORT.json`
on each build and `python -m bench.suite compare BASE.json TRIAL.json`.

```json
{
  "schema_version": 1,
  "name": "cuda-auto-motion",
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
      "name": "mgo-jump",
      "structure": {
        "repeat": 5
      }
    },
    {
      "name": "mgo-fast",
      "structure": {
        "repeat": 5
      }
    }
  ]
}
```
