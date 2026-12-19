# Vector and harmonic projection reuse on CUDA (#773)

Set `TM_CG_REUSE=1` before loading a model to try the experimental shortcut.
The default remains off. For a vector feature, the generated forward kernel
retains the scalar and lower-degree projections before radial weighting.
For L = 1, 2 the higher projection is

```text
T(L,L+1) = sqrt((2L+1)/(L+1)) T(0,1) Y_L − sqrt(L/(L+1)) T(L,L−1).
```

The reverse kernels differentiate this expression with respect to the
feature, radial weights and harmonics. It holds on the unit sphere, so
the Cartesian displacement derivative is the relevant check. Independent
variations of harmonic components can produce different adjoints.

The generator checks the signs, magnitudes and sparse coordinates of every
coefficient and requires the same input block and both earlier projections
in the same path group. A missing prerequisite leaves the original path
in place. Alchemical scaling and alternate harmonic frames bypass the
shortcut. The CUDA test covers both staged and unstaged forward kernels
and deterministic backward passes with spline and materialized weights.

## Reproduction

Use a CUDA build, PyTorch, ASE, CUDA's cuobjdump and an exported
MACE-OMAT-0 medium checkpoint. The synthetic 64-channel model also needs
mace-torch. Run from the repository root using fresh cache directories.

```bash
python -c 'from bench.cg_reuse import synthetic; synthetic("64.tmace")'
for model in mace-omat-0-medium 64; do
    for precision in fp64 fp32; do
        out="$model-$precision"
        python -m bench.cg_reuse "$model.tmace" "$precision" "$out" --calls 100
        python -m bench.cg_reuse_sass "$out/cache0" "$out/cache1"
    done
done
python -m pytest tests/native/test_cg_reuse.py tests/backends/cuda/test_cuda_cg_reuse.py
```

The timing case is a rattled 4,096-atom diamond carbon cell. The graph
stays resident on the device. Each call changes coordinates before timing
energy, forces and virial together with CUDA synchronization. Each of four
fresh processes warms up ten calls and measures 100. The order is baseline,
reuse, reuse, baseline. The reported time is the median of the two process
medians. The numerical checks use a separate 64-atom cell and include a
rotation, a reflection, and centered fp64 differences with a 10⁻⁵ Å
displacement and a 10⁻⁵ relative strain.

## CUDA resource use

Job 65133034 generated the cubins for sm_80 with CUDA 12.6. Each entry
below gives baseline → reuse as static instruction count / registers
per thread. The columns cover the main forward, atomic receiver and
standalone sender symbols. A launch uses the kernels selected by the
scheduler. These static counts include NOPs and do not measure executed
instructions.

| Channels | Precision | Forward | Atomic receiver | Sender |
|---:|---|---|---|---|
| 128 | fp64 | 1368/238 → 1328/202 | 1160/248 → 1256/255 | 1280/178 → 1296/176 |
| 128 | fp32 | 1072/125 → 1040/127 | 1112/128 → 1120/128 | 1104/139 → 1120/142 |
| 64 | fp64 | 1344/238 → 1304/214 | 1256/255 → 1256/255 | 1216/176 → 1232/174 |
| 64 | fp32 | 1056/125 → 1032/127 | 1112/128 or 1120/130 → 1120/128 | 1104/139 → 1120/142 |

The 64-channel fp32 baseline produced two cached variants with the same
symbol names. Both atomic receiver counts are listed. The 64-channel
fp64 atomic receiver used 32 → 8 stack bytes, 8 → 5 local loads and
5 → 2 local stores, consistent with less spilling. All other kernels
in this table had zero stack bytes and no local loads or stores. The
reported static local allocation was zero throughout.

## Whole-call times

Job 65133375 used an A100-SXM4-80GB, driver 620.70.10, the same compiled
kernels, default scheduling and no debug logging. The FP32 radial spline
check on MACE-OMAT reported 3.11 × 10⁻⁷ against a tolerance of 10⁻⁷ and
kept the same tables for both settings.

| Model | Precision | Baseline ms | Reuse ms | Time change |
|---|---|---:|---:|---:|
| MACE-OMAT-0 medium, 128 channels | fp64 | 13.866 | 14.468 | +4.34% |
| MACE-OMAT-0 medium, 128 channels | fp32 | 7.748 | 8.067 | +4.12% |
| Synthetic, 64 channels | fp64 | 4.527 | 4.450 | −1.72% |
| Synthetic, 64 channels | fp32 | 2.615 | 2.411 | −7.83% |

The 40-call diagnostic runs with debug logging in job 65133034 gave
+4.76%, +1.87%, +2.71% and −5.73% respectively. Only the synthetic fp32
case improved consistently. The 64-channel fp64 result changed sign.
These data support leaving reuse disabled by default.

Across both model shapes and both cell sizes in the 100-call run, the
largest absolute change in a force component was 3.56 × 10⁻¹⁵ eV/Å or
less in fp64 and 1.27 × 10⁻⁶ eV/Å or less in fp32. Rotation and reflection
errors in the transformed forces were below 5 × 10⁻¹⁴ and 1.34 × 10⁻⁶
eV/Å respectively for fp64 and fp32. The largest fp64 finite difference
errors were 2.79 × 10⁻⁹ eV/Å for the force and 8.17 × 10⁻⁷ eV for the
strain derivative.
