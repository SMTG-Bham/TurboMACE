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
