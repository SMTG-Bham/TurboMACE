# Conditional force noise in three waters, 26 December 2026

This small [#534](https://github.com/SMTG-Bham/TurboMACE/issues/534) check asks how much the force label
changes when the ring changes and its target coordinate stays fixed.
The centroid and bead zero define different conditional distributions.
Only the last four rows estimate the same force.

| Target | Label | Seed 534 | Seed 535 | Paired mean ± SE |
|---|---|---:|---:|---:|
| Centroid | Mean physical force | 0.0452 | 0.0568 | 0.0510 ± 0.0039 |
| Bead zero | Mean physical force | 0.8996 | 0.8586 | 0.8791 ± 0.0250 |
| Bead zero | Only bead zero, including springs | 2.6465 | 2.9809 | 2.8137 ± 0.1140 |
| Bead zero | Fitted bead weights | 0.5329 | 0.5733 | 0.5531 ± 0.0167 |
| Bead zero | Harmonic mode weights | 0.0272 | 0.0253 | 0.0263 ± 0.0023 |

Each entry is a variance per Cartesian force component in (eV/Å)².
For each target, pair four independent measurement chains as (0, 2)
and (1, 3). Average half the squared label difference over the 400 retained
steps, atoms and components, then over the two pairs. Rejections count as
repeated samples. Average the two sampling runs for each geometry before
computing a standard error across the **four** independently prepared
geometries. The 400 successive steps of a chain are correlated.

At bead zero the harmonic labels had the lowest measured variance in
every run at every geometry. Fitted weights used two separate training
chains for each target and seed. The Hessian used central differences with
a 0.001 Å displacement at the fixed bead only, with negative curvatures
treated as flat. This costs 54 displaced force evaluations per target
and a dense eigendecomposition.

## Limits of this check

Acceptance over all proposals ranged from 46.5% to 66.0%. Each chain
moved on at least 186 of the 399 retained transitions. Neither figure
establishes mixing. The RMS difference between the harmonic and plain
bead-conditioned sample means across all 108 target components was 0.153
and 0.157 eV/Å in the two runs. The largest differences were 0.452 and
0.699 eV/Å. The component error estimates use just four independent
chain means.

The two short runs do not establish convergence of the conditional
means, equilibrium properties of bulk water or the accuracy of a
learned correction. Use more independent equilibrium geometries, longer
chains and burn-in checks before interpreting a variance reduction as a
training advantage. Use centroid targets for the Te-PIGS comparison.

## Reproduction

The CPU runs used one thread on an AMD EPYC 9V74 and an fp64 load of
MACE-OFF23 small. The exported model SHA-256 was
`4324e5ee1631e99d58033e92e2fe34493f50d5198d8d415ba647c6cd11ebe820`.
Prepare the four starting boxes at approximately 1 g/cm³ with 800 steps
of classical Langevin MD at 600 K and a 0.5 fs timestep.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WATER_TMACE=/path/to/off23-small.tmace
PYTHONPATH=examples/pimd python - <<'PY'
import os
from ase.io import write
from _common import water_box
from turbomace import load

model = load(os.environ["WATER_TMACE"], device="cpu", precision="fp64")
frames = []
for seed in (1800, 1900, 2000, 2100):
    frame = water_box(model, 3, 600., seed=seed, equilibration=800)
    frame.set_momenta(None)
    frame.calc = None
    frames.append(frame)
write("starts.xyz", frames, format="extxyz")
PY
```

Each box starts a separate eight-bead Trotter trajectory with PILE-L
(100 fs), 1,024 steps of 0.25 fs and classical initialization. Use the
last centroid and the last bead-zero geometry as targets. The primary
seed fixes those trajectories. The two sampling seeds below change
only the conditional proposals and accept/reject draws.

```bash
for sample in 534 535; do
    python -m bench.conditional_force --model "$WATER_TMACE" --starts starts.xyz \
        --temperature 600 --beads 8 --walkers 4 --fit-walkers 2 \
        --equilibration 1024 --timestep 0.25 --steps 600 --discard 200 \
        --centroid-refresh 0.24 --bead-refresh 0.16 --seed 534 \
        --sampling-seed "$sample" --output "conditional-$sample.json" || exit 1
done
```

The original runs used identical starting bytes
(`6e5ec3d2982bd326c5b7587d0e4d3987770fad540fbc4b35d8afb8dbb8748827`).
Check `complete` and equality of both target coordinate arrays between
runs before combining results. A fresh preparation on a different build
can give different final coordinates.

## A small centroid fit and held-out force check

The 27 December run used the [water example](https://github.com/SMTG-Bham/TurboMACE/blob/a0e50304/examples/pimd/tepigs_water.py)
to test the rest of the workflow. This separate experiment **uses centroid
labels** for the correction. The table above measures conditional noise.

With MACE-OFF23 small, fp64 and one CPU thread, start three independent
boxes of three waters at 600 K. Use the same exported file as above.
Each path had four beads, 128 equilibration steps and 128 production
steps at 0.25 fs after 512 classical box steps. The 33 saved frames
include step 128. Use the complete trajectory at seed 17 for fitting,
81 for checkpoint selection and 117 for a held-out check.

```bash
for seed in 17 81 117
do
    python examples/pimd/tepigs_water.py --model "$WATER_TMACE" --device cpu \
        --seed "$seed" --labels "water-$seed.xyz" --molecules 3 --beads 4 \
        --steps 128 --equilibration 128 --box-equilibration 512
done
mace_run_train --name=water-correction --train_file=water-17.xyz --valid_file=water-81.xyz \
    --loss=forces_only --forces_key=REF_forces --E0s='{1:0.0,8:0.0}' \
    --model=MACE --hidden_irreps='32x0e + 32x1o' --r_max=4.5 \
    --device=cpu --num_workers=0 --max_num_epochs=4 --batch_size=11 --valid_batch_size=11 \
    --plot=False --seed=534
turbomace-export water-correction.model -o water-correction.tmace
python examples/pimd/tepigs_water.py --model "$WATER_TMACE" --device cpu \
    --correction water-correction.tmace --check-labels water-81.xyz water-117.xyz
```

The force-only fit used mace-torch 0.3.16 with Torch 2.8.0+cpu and ASE
3.30.0. It selected epoch 2 (counting from zero) out of four epochs.
Against the saved bead-average physical forces, the root mean square
error per Cartesian component in meV/Å was

| Trajectory | Physical | Physical + correction | H physical | H corrected | O physical | O corrected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 251.96 | 240.25 | 223.68 | 209.45 | 300.64 | 292.29 |
| Validation | 276.30 | 256.34 | 243.21 | 221.00 | 332.76 | 315.35 |
| Held out | 218.45 | 215.20 | 194.55 | 188.73 | 259.73 | 260.18 |

Recomputing the baseline on the rounded XYZ coordinates reproduced the
saved subtraction within 5.86 × 10⁻⁷ eV/Å. The exported correction's
forces agreed with the original MACE checkpoint within 3.06 × 10⁻¹⁶
eV/Å using exact radial evaluation and 2.20 × 10⁻⁸ eV/Å using splines
across the 99 frames. The summed force matched the sum of the separate
spline evaluations exactly.

```bash
python examples/pimd/tepigs_water.py --model "$WATER_TMACE" --correction water-correction.tmace \
    --compare-trpmd --spectrum spectrum.txt --seed 119 --temperature 298.15 \
    --steps 512 --beads 4 --molecules 3 --device cpu --equilibration 128 \
    --box-equilibration 512 --trajectories 2
```

Both paths produced finite spectra and standard errors on the same
1,025-point grid. Both maxima fell in the 3,518 cm⁻¹ bin. The maximum
lag was only 63.75 fs, giving about 523 cm⁻¹ resolution despite the
65 cm⁻¹ spacing after zero padding. This checks the pipeline. The
short correlated trajectory cannot establish a training benefit, the
held-out oxygen error increased slightly and these spectra cannot
resolve a meaningful shift. Use multiple independent test paths and
converge the bead count, time grid, spectra, kinetic estimators and
radial distributions before using a correction.
