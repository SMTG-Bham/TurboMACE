# Device collective variables on CPU and A100 (#728)

The coordination sum over 10,000 pairs took 0.177 ms on A100 graph replay. An optimal-superposition RMSD over 1,000 atoms took 0.256 ms. A resident MACE-OFF23 small energy, force and virial evaluation on the same 1,002-atom periodic water box took 0.758 ms. These are individual evaluations. Whole-trajectory timings for specific restraints are a separate measurement.

| Evaluation | CPU, 1 thread (ms) | A100 eager (ms) | A100 graph replay (ms) |
|---|---:|---:|---:|
| Periodic coordination sum, two disjoint groups of 100 atoms | 4.431 | 0.826 | 0.177 |
| Aligned RMSD, 1,000 atoms with an open-coordinate reference | 0.757 | 0.557 | 0.256 |
| MACE-OFF23 small, resident energy + forces + virial | 183.454 | 0.758 | — |

Each CV evaluation includes the value, the Cartesian gradient for the entire packed system and the strain derivative. The CV uses float64 and the model uses fp32 features. Each row is a median of 30 timed calls after five warm-ups. CUDA synchronizes before and after each timed call. Setup, capture and neighbour-list construction are excluded. The coordination value was 47.93573238545 and the RMSD was 0.17649814162 Å.

## Reproduce

Use an Ice Lake CPU or an NVIDIA A100-SXM4-80GB. This run used PyTorch 2.13.0, the CUDA 12.6 native build, and one OpenMP and BLAS thread.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m bench.collective_variables --device cpu --model off23-small.tmace
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m bench.collective_variables --device cuda --model off23-small.tmace
```

The packed CV tests compare open and triclinic periodic configurations to PLUMED 2.10.2, with values and forces checked at absolute and relative tolerances of 10⁻¹⁰. Independent central differences apply Cartesian displacements and homogeneous cell strains. The graph test changes coordinates after capture and checks CPU agreement and bitwise invariance under batching on the device.
