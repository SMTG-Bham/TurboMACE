# Selective stretch check on larger batches and physical variable-cell trajectories (#1025, following #960)

The #1025 entry is: "Measure the selective stretch check on larger periodic batches and real variable-cell
trajectories before expanding its eligibility."

**Results.**
- **Within its limits.** The check is eligible for at most 8 systems and 2,048 atoms. At 8 structures and 1,280
  atoms it saves 57% under imposed rotation, 54% under imposed translation and 9% for drifting NVE solids. It costs
  0.4% or less otherwise.
- **Physical variable-cell trajectories.** A 5 GPa compression and a 1,200 K anneal never trigger it, and cost
  within ±1.2%.
- **Larger batches.** 16 × 512 and 32 × 216 atoms are excluded by the Python watch and also by the native kernel,
  which takes 2,048 atoms and 8 systems at most. Imposed motion there costs 2.3× the fixed-cell time, so there is
  room for the same ~55% gain. Getting it needs a multi-block `cuda_md_stretch`. Widening the Python limit alone
  makes the native call throw and drops the step graph for the whole run.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200 and 8 pinned cores.
- **Software and model:** engine main `d18b9766`, MP-0 medium fp64 (`elements=[14]`), as in
  [skin-stretch-960](skin-stretch-960.md).
- **Driver:** `bench/skin_stretch_driver.py`, extended here with three options:
  - `--batch N` runs N rattled Si structures per call, cycling through `--reps`;
  - two cases without imposed motion: `compress` (CRescale at 5 GPa, tau 100 fs, 350 K) and `anneal` (CRescale at
    0 GPa, 1,200 K);
  - `--widen` lifts the Python watch limits, for measurement only.
- **Timing:** each pair runs `TM_MD_STRETCH=0` and the default in alternating order for 192 steps, including setup
  and capture.
- **Audit:** an untimed 48-step pass records whether the alternate graph ran ("switched"). It compares final
  positions and fresh zero-skin outputs between the arms.
- **Rounds:** 6 for the two original structures, 4 for the batches.

## The two original structures (2 × Si: 256 and 64 atoms)

| Case | Structures | Atoms | Wall ms off → on | List builds off → on | Undo off → on | Switched (audit) | Time saved (median paired) | Wins | Max |Δ| E eV, F eV/Å, x Å |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| compress | 2 | 320 | 103.0 → 101.8 | 9 → 9 | 0 → 0 | no | +1.07% | 5/6 | 5.7e-14, 3.4e-14, 3.6e-15 |
| anneal | 2 | 320 | 110.8 → 111.2 | 16 → 16 | 0 → 0 | no | -1.19% | 1/6 | 0.0e+00, 3.1e-14, 3.6e-15 |

The imposed-motion rows for these structures are in [skin-stretch-960](skin-stretch-960.md).

## 8 structures (4 × 256 and 4 × 64 atoms)

| Case | Structures | Atoms | Wall ms off → on | List builds off → on | Undo off → on | Switched (audit) | Time saved (median paired) | Wins | Max |Δ| E eV, F eV/Å, x Å |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| fixed | 8 | 1,280 | 169.9 → 170.2 | 8 → 8 | 0 → 0 | no | -0.05% | 1/4 | 5.7e-14, 3.1e-14, 3.6e-15 |
| npt | 8 | 1,280 | 202.6 → 201.8 | 9 → 9 | 1 → 1 | no | +0.38% | 4/4 | 2.3e-13, 3.0e-14, 3.6e-15 |
| rotation | 8 | 1,280 | 501.8 → 215.1 | 39 → 9 | 38 → 2 | yes | +57.18% | 4/4 | 4.5e-13, 6.5e-14, 7.1e-15 |
| translation | 8 | 1,280 | 455.2 → 211.4 | 37 → 9 | 36 → 2 | yes | +53.57% | 4/4 | 2.3e-13, 3.3e-14, 3.6e-15 |
| drift | 8 | 1,280 | 191.0 → 173.9 | 33 → 9 | 0 → 0 | yes | +8.96% | 4/4 | 5.7e-14, 2.9e-14, 3.6e-15 |
| compress | 8 | 1,280 | 199.3 → 199.8 | 10 → 10 | 0 → 0 | no | -0.26% | 0/4 | 2.3e-13, 3.8e-14, 3.6e-15 |
| anneal | 8 | 1,280 | 205.6 → 206.1 | 18 → 18 | 0 → 0 | no | -0.35% | 1/4 | 0.0e+00, 2.9e-14, 3.6e-15 |

## 32 × 216 atoms (beyond the 8-system and 2,048-atom limits)

| Case | Structures | Atoms | Wall ms off → on | List builds off → on | Undo off → on | Switched (audit) | Time saved (median paired) | Wins | Max |Δ| E eV, F eV/Å, x Å |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| fixed | 32 | 6,912 | 603.0 → 603.2 | 9 → 9 | 0 → 0 | no | +0.00% | 2/4 | 2.3e-13, 4.1e-14, 3.6e-15 |
| npt | 32 | 6,912 | 636.5 → 636.2 | 10 → 10 | 0 → 0 | no | +0.06% | 4/4 | 2.3e-13, 3.0e-14, 3.6e-15 |
| rotation | 32 | 6,912 | 1392.7 → 1394.1 | 39 → 39 | 38 → 38 | no | +0.03% | 2/4 | 2.3e-13, 5.3e-14, 3.6e-15 |
| translation | 32 | 6,912 | 1393.1 → 1392.8 | 39 → 39 | 38 → 38 | no | +0.07% | 3/4 | 2.3e-13, 3.3e-14, 3.6e-15 |
| drift | 32 | 6,912 | 627.3 → 627.2 | 33 → 33 | 0 → 0 | no | -0.01% | 1/4 | 2.3e-13, 2.8e-14, 3.6e-15 |
| compress | 32 | 6,912 | 648.1 → 648.3 | 11 → 11 | 0 → 0 | no | +0.03% | 3/4 | 2.3e-13, 3.8e-14, 3.6e-15 |
| anneal | 32 | 6,912 | 639.4 → 639.7 | 19 → 19 | 0 → 0 | no | -0.01% | 2/4 | 2.3e-13, 4.9e-14, 3.6e-15 |

Under imposed rotation or translation the batch rebuilds 39 times and rolls back 38 times. Each call takes 2.3× as
long as the fixed-cell run.

### With the Python watch widened (`--widen`)

| Case | Structures | Atoms | Wall ms off → on | List builds off → on | Undo off → on | Switched (audit) | Time saved (median paired) | Wins | Max |Δ| E eV, F eV/Å, x Å |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| fixed | 32 | 6,912 | 603.5 → 609.6 | 9 → 9 | 0 → 0 | no | -1.06% | 0/4 | 2.3e-13, 4.5e-14, 5.3e-15 |
| npt | 32 | 6,912 | 636.7 → 636.2 | 10 → 10 | 0 → 0 | no | +0.07% | 3/4 | 2.3e-13, 3.0e-14, 3.6e-15 |
| rotation | 32 | 6,912 | 1390.9 → 1471.3 | 39 → 39 | 38 → 39 | no | -5.39% | 0/4 | 4.5e-13, 5.0e-14, 3.6e-15 |
| translation | 32 | 6,912 | 1393.2 → 1466.3 | 39 → 39 | 38 → 39 | no | -5.24% | 0/4 | 2.3e-13, 4.3e-14, 3.6e-15 |
| drift | 32 | 6,912 | 627.5 → 636.9 | 33 → 33 | 0 → 0 | no | -1.45% | 0/4 | 2.3e-13, 2.8e-14, 3.6e-15 |
| compress | 32 | 6,912 | 648.8 → 647.8 | 11 → 11 | 0 → 0 | no | +0.09% | 4/4 | 2.3e-13, 3.4e-14, 3.6e-15 |
| anneal | 32 | 6,912 | 639.8 → 639.5 | 19 → 19 | 0 → 0 | no | +0.04% | 3/4 | 2.3e-13, 3.3e-14, 5.3e-15 |

### 16 × 512 atoms, widened

| Case | Structures | Atoms | Wall ms off → on | List builds off → on | Undo off → on | Switched (audit) | Time saved (median paired) | Wins | Max |Δ| E eV, F eV/Å, x Å |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| fixed | 16 | 8,192 | 704.4 → 704.0 | 9 → 9 | 0 → 0 | no | +0.07% | 3/4 | 9.1e-13, 5.9e-14, 5.3e-15 |
| npt | 16 | 8,192 | 742.8 → 742.6 | 11 → 11 | 0 → 0 | no | +0.04% | 4/4 | 4.5e-13, 6.8e-14, 7.1e-15 |
| rotation | 16 | 8,192 | 1586.1 → 1670.2 | 39 → 39 | 38 → 39 | no | -4.96% | 0/4 | 4.5e-13, 4.6e-14, 7.1e-15 |
| translation | 16 | 8,192 | 1582.4 → 1667.3 | 39 → 39 | 38 → 39 | no | -5.37% | 0/4 | 0.0e+00, 3.5e-14, 3.6e-15 |
| drift | 16 | 8,192 | 730.8 → 739.8 | 33 → 33 | 0 → 0 | no | -1.21% | 0/4 | 4.5e-13, 5.6e-14, 3.6e-15 |

- **The check never switches on.** Native `cuda_md_stretch` (`cpp/src/cuda/cuda_md.cu`) rejects more than 2,048
  atoms or 8 systems with `std::invalid_argument`, which reaches Python as `ValueError`.
- **The whole step graph is lost.** `_try_stretch` catches only `RuntimeError` from the capture, so the error
  disables the MD step graph for the rest of the run ("MD step graph not used"). That costs 5% under rotation and
  translation.
- **No effect on default runs.** The default Python limits match the native ones. Catching `ValueError` as well
  would make the fallback safe if the limits ever diverge.

## Accuracy

In every audit the two arms agree to 9.1e-13 eV in total energy, 6.8e-14 eV/Å in forces and 7.1e-15 Å in positions
(fp64, fresh zero-skin evaluation).

## What expanding eligibility would need

- A multi-block bound (or a per-system loop) in `cuda_md_stretch` for more than 8 systems or 2,048 atoms.
- The rollback signal itself is cheap. At 32 × 216 atoms, imposed rotation or translation costs about 790 ms per
  192 steps more than the fixed cell, which is what the check removes at 8 structures.
- Physical NPT runs gave no reason to expect activation. Compression at 5 GPa and annealing at 1,200 K rebuilt 9–19
  times per 192 steps without rollbacks.

## Reproduction

```sh
python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 6 --cases compress anneal
python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 4 --batch 8 --cases fixed npt rotation translation drift compress anneal
python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 4 --batch 32 --reps 3,3,3 [--widen] --cases ...
python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 4 --batch 16 --reps 4,4,4 --widen --cases fixed npt rotation translation drift
```

Every timed run: [b200-stretch-batches-1025.csv](b200-stretch-batches-1025.csv).
