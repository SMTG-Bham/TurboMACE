# Diamond force response on CPU, 27 December 2026

## What the check measures

For [#1021](https://github.com/SMTG-Bham/TurboMACE/issues/1021), the public
`QuarticNVE` driver still accepts the [qualified 4,096-atom MPA-0
setup](b200-quartic-nve-780.md). Before testing other models on CUDA,
check whether the harmonic response reconstructed by the fast Fourier
transform (FFT) agrees with the full model on each cell.

The reconstruction uses the 24 force derivatives from the first 8-atom
cell. I tested it with two new directions. One moves the last site.
The other moves all sites with zero mean displacement. For each direction,
compare against the central difference of the two full force vectors at
±1e-4 Å maximum displacement. Divide the Euclidean error norm by the
reference norm. The limit was 1e-5 for each direction.

The last column measures the RMS force difference between the full model
and the harmonic approximation on another configuration with independent
Gaussian displacements of standard deviation 0.035 Å per component.
It includes physical anharmonicity. There is no pass threshold for that column.

## Measurements

At [4b642253](https://github.com/SMTG-Bham/TurboMACE/tree/4b642253),
AMD EPYC 9V74, one pinned CPU core, fp64, exact radial MLPs, seed 124.
All 18 derivatives passed.

| Model | Element | Atoms | Last site | Collective | Harmonic residual (eV/Å) |
| --- | --- | ---: | ---: | ---: | ---: |
| MP-0b2 small | Si | 216 | 9.14e-9 | 5.07e-8 | 0.08836 |
| MP-0b2 small | Ge | 512 | 9.66e-9 | 1.07e-8 | 0.05529 |
| MP-0b2 small | Si | 1,000 | 9.12e-9 | 3.20e-8 | 0.09457 |
| MPA-0 medium | Si | 216 | 2.24e-8 | 6.65e-8 | 0.08156 |
| MPA-0 medium | Ge | 512 | 1.39e-8 | 1.81e-8 | 0.05336 |
| MPA-0 medium | Si | 1,000 | 2.24e-8 | 4.14e-8 | 0.07125 |
| OMAT-0 medium | Si | 216 | 1.27e-8 | 1.35e-8 | 0.07634 |
| OMAT-0 medium | Ge | 512 | 1.10e-8 | 1.04e-8 | 0.05814 |
| OMAT-0 medium | Si | 1,000 | 1.26e-8 | 1.06e-8 | 0.07023 |

The models use different fitted potentials. The two elements have
different lattice parameters. Use the derivative checks to detect
implementation errors. These rows cannot rank potentials, predict the
quality of a quartic fit or establish NVE stability.

| Export | SHA-256 of the .tmace file |
| --- | --- |
| MP-0b2 small | `923523bc977d6c7f9912ebcc9003cf653f3ad0db15ea6f4f08539a95c3c892c2` |
| MPA-0 medium | `234e50ea992623ee548f59d47b1a82a8978026f18ac45be457288b21b586e00b` |
| OMAT-0 medium | `299edc46a57377780c7a2597fc10b49fc9112fdf484df222fc2e4a0bc0538e18` |

The program fingerprint of this MPA-0 export differs from that of the
qualified driver. Keep its results in the experimental group.

## Reproduction

Set `MODEL` to an export from the table. Select an available CPU core.
Repeat with Ge and 4 repeats, then Si and 5 repeats. Use a separate
output path per model and geometry.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list "$CORE" python -m bench.quartic_validation --cpu-response \
    --model "$MODEL" --element Si --repeat 3 --seed 124 --output response.json
```

## Independent CUDA validation

Use `--experimental` only for a study of an unqualified cell or export.
This accepts unstrained ASE cubic diamond Si and Ge, three or more
repeats per axis, with local two-layer single-head ScaleShiftMACE
potentials of cutoff 5 or 6 Å. It uses the same four-cell training
repeat, fp64 splines and final force and stress checks as the public driver.
It compares 8/1 fs splitting with full-force 1 fs and 2 fs Verlet and
times the native control separately. The quartic timing includes fitting
and capture. Loading and the shared equilibration are outside these timers.

```bash
python -m bench.quartic_validation --experimental --model "$MODEL" \
    --element Si --repeat 5 --temperature 300 --ps 48 --seed 13201 --output trial.json
```

Start with seeds 13201 and 13202 on each model and cell. Compare several
starts at 300 K before moving to 600 K. Keep the [original six
limits](b200-quartic-nve-780.md) and the same observation times. Report
every rejection and require the full-force reference to pass. An early
energy or displacement stop writes its diagnostic to `--output` and exits
with an error. Check per-run atom-femtoseconds per second, process RSS,
peak PyTorch allocation and full wall times on an otherwise idle device.
Do not use a short successful run to expand public support.
