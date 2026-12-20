# Compact RFO and trust-region Hessians on longer variable-cell relaxations (#1026, following #961)

Baskerville NCR, 19 December 2026, Slurm job 1024000. One NVIDIA B200, which the job had to itself, with 8 pinned
Xeon 8568Y+ cores. The engine is main `d18b9766`. The benchmark is `bench/relax_subspace_convergence.py` with the
new `--cell frechet --strain 0.03 --steps 600` options. The model is MACE-OMAT-0 medium in fp64: the program
whose SHA-256 is `3a099c99…`, as in [#961](relax-compact-961.md).

## Protocol

- **Structures:** diamond Si, 2³, 3³ and 4³ conventional cells (64, 216 and 512 atoms). Each is rattled by
  0.055 Å (seed i). Each cell is then strained by a seeded random symmetric strain with components up to ±3%
  (seed 1026 + i), with the atoms scaled with it.
- **Relaxation:** `Relaxation(model, optimizer=..., cell=FrechetCell())` at zero pressure, to `fmax` 0.01 on
  atoms and cell, with at most 600 steps.
- **Arms:**
  - `TM_RELAX_SUBSPACE=1`: projected steps with dense Hessian storage;
  - `compact`: projected steps with compact storage;
  - L-BFGS, as a reference.
- **Timing:** three complete batched relaxations per arm in one process, after a model evaluation. The table gives
  the median wall time.
- **Memory:** "peak PyTorch" is `torch.cuda.max_memory_allocated` over the timed runs. "Sampled process" comes from a
  separate run sampled with `nvidia-smi` every 20 ms, and includes the CUDA context and the native engine.

## Results

| Batch | Method | Storage | Wall ms (median of 3) | Batched evaluations | Steps per structure (min–max) | Peak PyTorch MiB | Sampled process MiB | Energies match default |
|---|---|---|---:|---:|---|---:|---:|---|
| 4 × 512 | lbfgs | dense (=1) | 540.2 | 137 | 98–136 | 43.2 | 1542 | — |
| 4 × 512 | rfo | dense (=1) | 1,305.0 | 178 | 155–177 | 353.2 | 2176 | — |
| 4 × 512 | rfo | compact | 1,222.4 | 178 | 155–177 | 65.7 | 1820 | yes |
| 4 × 512 | trust | dense (=1) | 2,621.7 | 198 | 166–197 | 353.3 | 2178 | — |
| 4 × 512 | trust | compact | 2,619.4 | 198 | 166–197 | 65.7 | 1822 | yes |
| 8 × 216 | lbfgs | dense (=1) | 298.5 | 70 | 52–69 | 37.9 | 1464 | — |
| 8 × 216 | rfo | dense (=1) | 1,004.1 | 115 | 101–114 | 143.8 | 1856 | — |
| 8 × 216 | rfo | compact | 987.1 | 115 | 101–114 | 45.6 | 1746 | yes |
| 8 × 216 | trust | dense (=1) | 1,678.2 | 116 | 102–115 | 143.9 | 1854 | — |
| 8 × 216 | trust | compact | 1,701.3 | 116 | 102–115 | 45.2 | 1746 | yes |
| 12 × 512 | lbfgs | dense (=1) | 788.8 | 137 | 84–136 | 81.2 | 2116 | — |
| 12 × 512 | rfo | dense (=1) | 2,894.1 | 182 | 151–181 | 1,011.6 | 3496 | — |
| 12 × 512 | rfo | compact | 2,753.6 | 182 | 151–181 | 142.3 | 2464 | yes |
| 12 × 512 | trust | dense (=1) | 4,353.0 | 198 | 154–197 | 1,011.9 | 3494 | — |
| 12 × 512 | trust | compact | 4,245.6 | 198 | 154–197 | 141.6 | 2464 | yes |

## What it shows

- **Longer runs.** With the cell free and strained, the batches take 115–198 batched evaluations for RFO and trust,
  and 70–137 for L-BFGS. The fixed-cell runs of #961 took 24–34. That is the longer history the #961 follow-up
  asked about.
- **Identical results.** Compact storage gives the same steps per structure and the same printed energies
  (8 decimals) as dense storage, at every shape and for both methods.
- **Time.** RFO saves 1.7% (8 × 216), 6.3% (4 × 512) and 4.9% (12 × 512). Trust moves −1.4%, +0.1% and +2.5%.
  These are single medians of three on one node, so differences of 1–2% are not conclusive.
- **Memory.** Compact storage cuts the PyTorch peak from 144 to 46 MiB (8 × 216), from 353 to 66 MiB (4 × 512) and
  from 1,012 to 142 MiB (12 × 512). The sampled process footprint drops by 108, 356 and 1,032 MiB respectively.
- **Automatic selection.** With the cell free, the matrix size is d = 3N + 9. The rule (d ≥ 1,536 and n·d²·8 bytes
  ≥ 144 MiB) gives:
  - 12 × 512 (219 MiB): compact;
  - 4 × 512 (73 MiB): dense, although compact was 6.3% faster for RFO there, used 5× less PyTorch memory and gave
    identical results. #961 saw the same at fixed cell: 103.2 against 110.6 ms;
  - 8 × 216 (d = 657): dense. Compact is within ±2% there.

  These results support lowering the 144 MiB admission threshold for d ≥ 1,536, for example to 64 MiB. They give
  no reason to extend compact storage below d = 1,536. The default is unchanged here; that's a separate decision.
- **L-BFGS** still finishes first at every shape: 299, 540 and 789 ms, against 987, 1,222 and 2,754 ms for compact
  RFO. It needs fewer evaluations (70, 137 and 137, against 115, 178 and 182).

Per-run data: [relax-variable-cell-1026.csv](relax-variable-cell-1026.csv) (all three wall times, RSS, steps and energies per structure).

## Optimiser state (compact, `--trace`)

A separate traced run of each compact case records the optimiser tensors after every step (CSV columns `rank`,
`slots` and `peak_state_bytes`).

| Batch | Method | Largest rank | Basis columns | Peak compact state | Dense `B` alone (n·d²·8) |
|---|---|---:|---:|---:|---:|
| 4 × 512 | RFO | 177 | 256 | 14.2 MiB | 72.8 MiB |
| 4 × 512 | trust | 197 | 256 | 14.3 MiB | 72.8 MiB |
| 12 × 512 | RFO | 181 | 256 | 42.5 MiB | 218.5 MiB |
| 12 × 512 | trust | 197 | 256 | 42.8 MiB | 218.5 MiB |

- **Rank.** It grows by about one per step, to 177–197, against 33 in the fixed-cell runs of #961.
- **Capacity.** The basis doubles as the rank grows (16, 32, … 256 columns here), up to d/2 = 772 columns. Past
  that the state falls back to dense storage. At about one direction per step, compact storage keeps saving memory
  for about 770 steps.
- **Footprint.** Even at this rank the compact state is a fifth of the dense matrix. The state shrinks as
  structures converge and leave the batch.

## Reproduction

```sh
python bench/relax_subspace_convergence.py --count 12 --size 4 --cell frechet --strain 0.03 --steps 600 \
    cuda rfo compact omat-0-medium.tmace
```

Use `rfo` or `trust` with `1` or `compact`, and `lbfgs 1`. `--count 8 --size 3` and `--count 4 --size 4` give the
other shapes. Add `--trace` for the optimiser state by rank in a separate run.

**Not covered:** A100, CPU and runs across nodes.
