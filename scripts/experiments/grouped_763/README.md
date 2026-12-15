# Grouped FP64 linears on CUDA

Use both MP-0 medium and MPA-0 programs. Each process runs rattled Si 512,
4096 and 32768 followed by BaTiO₃ 20480 on the same engine. Timings cover
a native energy, forces and strain-derivative call including the position
update on an existing graph. Every measured frame moves all atoms. The
neighbour list and resident graph are built once per case outside the timer.

```sh
run() { python -m scripts.experiments.grouped_763.run "$model" "$@"; }
for model in mp0_medium.tmace mpa0.tmace; do
    unset TM_LIN_SMALL TM_LIN_BIG
    run --save "$model-grouped"
    TM_LIN_SMALL=0 TM_LIN_BIG=0 run --save "$model-blas"
    TM_LIN_SMALL=0 TM_LIN_BIG=0 run
    run
    run --profile
    TM_LIN_SMALL=0 TM_LIN_BIG=0 run --profile
done
```

Average the two process medians per setting (36 samples after 750 ms and
30 more warmups). Separate traces sum matrix kernels across ten calls,
including fused work done by those kernels. Inspect the emitted names
before relying on launch counts on other CUDA releases. The reference
is the engine's per-path cuBLAS fallback. Comparing these routes measures
grouping, orientation and fusion as well as matrix multiplication.
Device usage is a snapshot. Peak RSS covers the process lifetime.

## Baskerville B200

Before the four-stage experiment, the combined branch already reduced
FP64 matrix launches and time against the per-path fallback. The table
shows GPU matrix time and whole-call wall time in ms from Slurm job
1010112. The oxide follows Si, so the engine has seen four species.

|Model|Cell|Launches grouped / cuBLAS|Matrix ms grouped / cuBLAS|Wall ms grouped / cuBLAS|
|---|---|---:|---:|---:|
|MP-0|Si 512|8 / 34|0.105 / 0.168|0.462 / 0.526|
|MP-0|Si 4096|8 / 34|0.487 / 0.645|2.563 / 2.720|
|MP-0|Si 32768|8 / 34|3.489 / 4.028|18.784 / 19.360|
|MP-0|BaTiO₃|8 / 38|3.176 / 3.563|18.802 / 19.160|
|MPA-0|Si 512|8 / 34|0.105 / 0.169|0.480 / 0.552|
|MPA-0|Si 4096|8 / 34|0.499 / 0.645|2.623 / 2.809|
|MPA-0|Si 32768|8 / 34|3.562 / 4.030|19.261 / 20.082|
|MPA-0|BaTiO₃|8 / 54|3.219 / 3.673|19.355 / 19.975|

Maximum first-frame differences against the fallback across both models
were 8.9e-16 eV/atom in energy, 4.8e-15 eV/Å in force components and
1.5e-17 eV/Å³ in stress components. These are shared-node B200 results.
The original A100 comparison needs its own run.

The SM100 specialization for one complete 128×128 term now unrolls eight
K chunks over four shared-memory stages (75,776 bytes per block, previously
56,832). The order of accumulation stays the same. In job 1010153 the
affected kernels on both models fell from 1.573 to 1.529 ms on Si 32768
and from 0.993 to 0.965 ms on BaTiO₃. Whole-call wall time fell 0.22% on
Si 32768 for both. On BaTiO₃ it fell 0.12% for MPA-0 and rose 0.17% for
MP-0. The shared node limits confidence in sub-percent changes. A separate
MPA-0 trace (1010160) measured all matrix kernels at 3.523 vs 4.026 ms
for cuBLAS on Si 32768 and 3.191 vs 3.670 ms on BaTiO₃.

The six-case bench.suite comparison (1010155) passed on the B200.
MPA-0 FP64 graph timings and memory for that comparison follow.
Peak RSS includes the accuracy oracle. Device samples were unchanged.

|Atoms|Wall ms before / after|Atom-steps/s before / after|Peak RSS MiB before / after|Device MiB|
|---|---:|---:|---:|---:|
|4096|2.750 / 2.743|1,489,612 / 1,493,175|1961 / 1964|1892|
|20480|18.666 / 18.641|1,097,163 / 1,098,671|6983 / 6980|4352|

In job 1010176 all 40 deterministic replay frames agreed byte for byte on
energy, forces and strain derivative between builds. Both models ran four
frames each on the four cells above and BaTiO₃ with one missing oxygen
(6654 atoms). The default atomic backward path still has last-bit noise.
