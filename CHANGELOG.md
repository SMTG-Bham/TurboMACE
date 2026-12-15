# Changelog

## Unreleased

### Simulation drivers

- MD and PIMD accept trusted PLUMED files with `PlumedBias(..., mode="passthrough")`. Both
  drivers support fixed charges. `ENERGY` uses physical model derivatives in MD and one-bead
  PIMD. Managed inputs remain the default and retain coordinated PIMD checkpoint recovery
  (#846, #850, #853, #854).
- Added optional native PLUMED batches and CUDA overlap, with a benchmark for end-to-end
  timings, transfer overlap and METAD grid accuracy (#851, #852, #855).
- Added opt-in PIMD replica groups for MPI METAD, OPES state and two-rank GREX with fixed
  restraints (#856).

### Fixes

- Fixed zero-skin PIMD rebuilds, invalid model and strain checks, sparse PLUMED output on
  restart and stale continuation records on fresh runs (#847, #848).
- Umbrella analysis now verifies the sampled harmonic bias and common coordinate against the
  saved input files before reporting a PMF (#849).

### Performance

- ASE calculator on CUDA: about 0.1 ms less host time per call on small structures (15% at 64 atoms, 7% at 512 on an
  A100), with the same results (#749).
- CUDA: density normalisation is folded into the linear layer before it, and several small kernels are merged or
  faster (add backward, virial sums, dE/dY loads), with the same bits. fp32 linears switch to the TF32 kernel from
  768 atoms instead of 1280 (about 6% faster at 1000 atoms); fp32 energies in that range then carry the TF32
  kernel's error, about 4e-7 eV per atom against fp64 (`TM_LIN_SMALL_N=1280` restores the old choice) (#751).
- CUDA: the symmetric contraction evaluates coupling trees, 1.9x faster (BaTiO3 20,480 atoms: 1.44 -> 0.75 ms fp32);
  `TM_SYMCON_TREE=0` keeps the monomial walk (#752).

## 0.1.1 (2026-12-12)

### Fixes

- CUDA 13 wheel: the engine now finds the NVRTC library of PyPI's PyTorch, instead of falling back to its generic
  kernels (about 5x slower). `turbomace doctor --require-smoke` fails on that fallback (#724).

## 0.1.0 (2026-12-11)

First public release, published on PyPI as `turbomace`. The wheels cover CPython 3.10–3.14 on Linux x86_64 (CPU, and
CUDA 13 on compute capability 8.0 or newer) and on Apple Silicon with macOS 15 or newer (CPU and Metal). The CUDA 12
engine, for a CUDA 12 build of PyTorch, is the `turbomace-cuda12` add-on (`pip install "turbomace[cuda12]"`). The
LAMMPS library in the wheels is CPU-only, and the experimental HIP engine needs a build from source. The README's
Features table lists what this release supports, and the paper is
[arXiv:2612.15932](https://arxiv.org/abs/2612.15932).
