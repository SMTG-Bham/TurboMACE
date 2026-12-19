# Shared OPES walkers on one A100

Run `python -m bench.shared_walkers --model /path/to/off23-small.tmace` from the repository root. Measurements use an NVIDIA A100-SXM4-80GB, PyTorch 2.13.0+cu130 and fp32 MACE-OFF23 small.

Each walker starts with ASE's isolated water geometry. Langevin NVT uses 300 K, a 0.5 fs step and friction 0.05/fs. A single OPES history biases the first O–H distance with initial width 0.02 Å, bias factor 5, barrier 0.15 eV and pace 20. Compression is off. History capacity equals the number of deposits in each run.

Exchanging hydrogen labels interchanges the events in which bond 1 or bond 2 is longer. Their equilibrium free-energy difference is exactly zero. Pool the walkers and take the log ratio of the two sums of exp(bias / kBT), using every step after initialization and excluding ties. The reported error is the root mean square of this dimensionless gap over seeds 1, 2 and 3.

Each entry pairs the median elapsed seconds with the error in kBT. Runs start fresh at each length. Times include MD setup, logging and trajectory collection with CUDA synchronization at both ends. They exclude model loading, a 40-step warmup per walker count and analysis.

| Walkers | 100 steps | 400 steps | 1600 steps |
| ---: | ---: | ---: | ---: |
| 1 | 0.091 / 1.243 | 0.282 / 0.447 | 1.061 / 0.068 |
| 4 | 0.099 / 0.186 | 0.318 / 0.137 | 1.213 / 0.031 |
| 16 | 0.164 / 0.068 | 0.449 / 0.030 | 1.576 / 0.026 |

Using a descriptive cutoff of 0.10 kBT, the first sampled length below the cutoff was 1600 steps for W=1 and W=4 (1.061 s and 1.213 s), and 100 steps for W=16 (0.164 s). Job 65132309 used the walker implementation at `bbcee793`. The model reported a sampled radial spline table error of 1.1 × 10⁻⁷ against a tolerance of 1.0 × 10⁻⁷ and retained the fp32 tables.

This short symmetry check includes the initial transient. Three seeds give a noisy estimate, and the threshold crossing depends on the sampled lengths. This system tests a local bond fluctuation and gives limited information about rare-event convergence or larger systems.

## Independent checks

For the MPI tests, set `PLUMED_MPI_DRIVER` to an executable wrapper that runs `exec mpirun -np 2 plumed driver "$@"` with a matching MPI-enabled PLUMED and OPES module. Run `pytest tests/md/test_walker_oracle.py`. The wrapper can unset `PLUMED_KERNEL` if the Python environment selects a different library.

PLUMED 2.9.3 with two ranks replayed 33 frames per rank. Tests compare all HILLS/KERNELS columns and both per-walker traces. METAD and OPES with specified initial widths each deposit 32 records. Adaptive OPES and OPES Explore deposit 28 each, starting at step six. The compressed cases check that the final active kernel count falls below the number deposited. CPU tests also cover interleaved groups, singleton equivalence, per-walker COLVAR output and a NaN energy at the second deposition.
