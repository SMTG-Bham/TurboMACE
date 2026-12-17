# Independent umbrella windows in classical MD

The same fp64 MP-0 medium model advanced each silicon window at 300 K with
a 0.5 fs Langevin step. Each trajectory had its own harmonic distance
restraint. The reference ran one window at a time. The packed run used
one call with the same initial structures, stream IDs, seed and parameters.
Both use the same build and GPU within each comparison. The gain reflects
batching independent trajectories. Single-model latency is a separate measurement.

The times are medians of three runs in alternating order after warmup, including
MD setup, graph capture, logging every eight steps and result collection.
They exclude model loading and file output. Divide total elapsed time by the
window count to get the time per window. Throughput counts all windows.
The sync counts cover the driver's reported host synchronisations. Chunks
count packed CUDA graph chunks. Measurements used shared nodes.

## Eight atoms per window

| Device | Steps | Windows | Separate ms/window | Packed ms/window | Packed windows/s | Packed atom-steps/s | Syncs | Chunks | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 64 | 1 | 674.54 | 674.55 | 1.48 | 759 | 65 → 65 | 0 | 1.00× |
| CPU | 64 | 8 | 674.40 | 605.06 | 1.65 | 846 | 520 → 65 | 0 | 1.11× |
| CPU | 64 | 32 | 675.62 | 589.99 | 1.69 | 868 | 2080 → 65 | 0 | 1.15× |
| B200 | 64 | 1 | 33.45 | 33.49 | 29.86 | 15,289 | 6 → 6 | 4 | 1.00× |
| B200 | 64 | 8 | 34.04 | 4.65 | 215.04 | 110,101 | 48 → 6 | 4 | 7.32× |
| B200 | 64 | 32 | 35.05 | 1.70 | 589.26 | 301,699 | 192 → 6 | 4 | 20.65× |
| B200 | 512 | 1 | 226.70 | 226.03 | 4.42 | 18,122 | 34 → 34 | 32 | 1.00× |
| B200 | 512 | 8 | 223.17 | 30.83 | 32.44 | 132,856 | 272 → 34 | 32 | 7.24× |
| B200 | 512 | 32 | 223.40 | 10.24 | 97.66 | 400,003 | 1088 → 34 | 32 | 21.82× |
| A100 | 64 | 1 | 48.11 | 50.41 | 19.84 | 10,157 | 6 → 6 | 4 | 0.95× |
| A100 | 64 | 8 | 46.99 | 7.20 | 138.91 | 71,121 | 48 → 6 | 4 | 6.53× |
| A100 | 64 | 32 | 45.93 | 2.84 | 352.02 | 180,235 | 192 → 6 | 4 | 16.17× |

## Larger B200 windows

The median gain from batching 32 windows fell as each model evaluation did more
work. These 64-step runs used the same settings with larger replicated cells.

| Atoms | Windows | Separate ms/window | Packed ms/window | Packed atom-steps/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 38.21 | 37.27 | 109,909 | 1.03× |
| 64 | 8 | 37.95 | 7.78 | 526,787 | 4.88× |
| 64 | 32 | 38.69 | 3.86 | 1,062,255 | 10.03× |
| 512 | 1 | 60.51 | 60.49 | 541,706 | 1.00× |
| 512 | 8 | 60.78 | 21.53 | 1,522,108 | 2.82× |
| 512 | 32 | 63.10 | 17.10 | 1,916,039 | 3.69× |

For 64 atoms and one window, the separate times were 37.17, 38.21 and 38.60 ms.
At 512 atoms and 32 windows one separate run took 79.96 ms per window.
On the A100 the 32-window batches took 84.06–130.59 ms in total. Timing stalls
are included. The largest process RSS observed per experiment was 925 MiB
on CPU, 1,789 MiB on B200 and 1,269 MiB on A100. Peak PyTorch allocations were
56.5 MiB and 268.7 MiB on B200 and A100 respectively. These exclude engine
allocations outside PyTorch.

## Reproduction

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m bench.umbrella_md --model mp0_medium.tmace --device cpu
python -m bench.umbrella_md --model mp0_medium.tmace --device cuda
python -m bench.umbrella_md --model mp0_medium.tmace --device cuda --steps 512
python -m bench.umbrella_md --model mp0_medium.tmace --device cuda --repeat-cell 2
python -m bench.umbrella_md --model mp0_medium.tmace --device cuda --repeat-cell 4
```

The driver and tests were at `d102e244` with the unchanged native engine from
`b6dea549`. All runs used MP-0 medium with SHA-256
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.

- CPU 1020432, B200 1020430 and A100 64982388 used the initial 64-step script
  with SHA-256 `76df09f64b94aeb24c4b3e202edacb87cf3d9512b86cc849931186ff9db75001`.
  It checked every repeat but printed the final position difference only for
  the last one. Each 8-atom case reported at most 8.89 × 10⁻¹⁶ Å.
- B200 1020449 ran 512 steps at `9b0e2ed9`, reporting the worst deviation
  over all three repeats. B200 1020458 used `6d59b6d7` for the larger cells.
  Their respective maximum final position differences were 2.67 × 10⁻¹⁵ Å
  and 7.11 × 10⁻¹⁵ Å. Every comparison required agreement in logged distance
  and bias energy to 10⁻⁹ Å and 10⁻⁹ eV.

## Singleton dispatch and allocator check

The first A100 result for one window was 4.8% slower with a one-element
vector. The three vector times were 50.41, 64.13 and 49.78 ms. Revision
`5cfb0734` binds a single packed row to the same scalar arithmetic as an
explicit scalar. This also avoids extra parameter uploads at the tail of
a split batch. The multi-window dispatch is unchanged.

After this change 15 alternating pairs on B200 (1020460) took a median
36.87 ms for scalar input and 36.82 ms for vector input. Five more paired
runs at each window count (1020462) gave 1.003× for one, 7.33× for eight
and 20.48× for 32. The stand-alone check used `--windows 1 --repeats 15`.
A separate run with `--windows 1 --repeats 10 --memory-check` reads the
Torch live allocation counter before and after Python garbage collection
outside each timed call. On B200 (PyTorch 2.15.0) all 20 readings were zero
both before and after collection.

On BlueBEAR A100-SXM4-80GB (PyTorch 2.7.1, 64983088, `5cfb0734`) the
15-pair repeat gave 47.51 ms for scalar input and 47.34 ms for one-element
vectors. Peak Torch allocations rose in both paths, reaching 268.164 MiB
on the 20th call and staying there through the 30th. In the separate
20-call diagnostic, live Torch allocations climbed from 56.875 to 268.125 MiB.
Each reading was unchanged by garbage collection. This shows bounded peak
usage over the measured calls only. The two platforms used different
PyTorch versions, so the comparison cannot isolate a hardware effect.

## Correctness

On B200, 1020437 passed 454 MD tests with 31 skips and 15 deselected slow
tests. A separate run including the slow PMF test, graph replay and
out-of-memory retries passed 32 with five optional PLUMED skips (1020431).
The same focused tests passed 32 with five optional skips on A100 (64982390).
The final singleton check raised this to 33 passes with five skips on both
B200 and A100 (1020460 and 64983088).
The harmonic PMF test ran 200 replicas at five interleaved centres and
reconstructed the profile with WHAM and MBAR using the COLVAR files.
The requeue test found an omitted initial row when a failed structure left
a survivor beside fresh inputs. The driver now separates these cases at
step zero. Strict documentation builds produced the same 38 warnings in
the base and candidate (1020457).
