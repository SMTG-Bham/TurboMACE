# Changelog

## Unreleased

### Features

- MACEField models run over domains (`md`/`relax` with `domains=`) and in LAMMPS (`pair_style turbomace`) on CUDA,
  with the structure's field applied on every rank; polar models still refuse a nonzero field under `domains=` (#641).

### Performance

- CUDA domain decomposition stores each rank's edges instead of a counts-only graph when every rank has room
  (between 2^20 and 2^21 rows per rank), which is 2–3% faster per step at 1M atoms per GPU on 2–8 B200 GPUs (#120).
  `TM_DD_COUNTS=0/1` still forces either graph.
- ASE calculator on CUDA: about 0.1 ms less host time per call on small structures (15% at 64 atoms, 7% at 512 on an
  A100), with the same results (#749).
- CUDA: density normalisation is folded into the linear layer before it, and several small kernels are merged or
  faster (add backward, virial sums, dE/dY loads), with the same bits. fp32 linears switch to the TF32 kernel from
  768 atoms instead of 1280 (about 6% faster at 1000 atoms); fp32 energies in that range then carry the TF32
  kernel's error, about 4e-7 eV per atom against fp64 (`TM_LIN_SMALL_N=1280` restores the old choice) (#751).
- CUDA: the symmetric contraction evaluates coupling trees, 1.9x faster (BaTiO3 20,480 atoms: 1.44 -> 0.75 ms fp32);
  `TM_SYMCON_TREE=0` keeps the monomial walk (#752).

### Documentation

- Quantum thermal bath guide: a liquid-water check against path integrals, with when QTB and adQTB drift and how to
  set the adaptation's segment length for liquids (#532).

### Tests

- Tests that compare the CPU ISA modules run one case per module this machine loads (base, v3, v4), chosen by the
  loader's own CPU checks (`tests/support/isa_helpers.py`). They no longer run an `auto` case that repeated the newest
  module's case (with AVX-512 the v4 module ran under the name `auto`), and a module that does not load is skipped
  before its subprocess starts. CONTRIBUTING.md now states the rules for subprocess A/B tests, ISA modules, slow
  statistical tests and where new tests go (#739).
- The CPU A/B bit-identity tests run one child process per environment setting, with every model and both precisions
  in it, instead of one per (model, precision, setting): models are exported once in the test process, and runs that
  several tests use are shared within a worker (`tests/support/ab_runner.py`). Children in the 11 ported files go from
  about 600 to about 200; each port gives the old children's bytes (#740).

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
