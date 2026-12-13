# Changelog

## Unreleased

### Changed

- CUDA fp32: the layer-2 backward adds dE/dH with atomics by default, about 2 ms faster per call at 20,000 atoms;
  results then vary in the last bits between runs. `TM_DETERMINISTIC=1` restores identical runs; fp64 unchanged
  (#757).

### Performance

- ASE calculator on CUDA: a neighbour-list rebuild keeps the GPU list on the device instead of copying it to the host
  and back, about 4 ms instead of 42-50 ms per rebuild at 20,000-33,000 atoms (Langevin MD at 1000 K on an A100:
  10-14% faster in fp32, 4-7% in fp64), with the same results (#762).
- ASE calculator on CUDA: about 0.1 ms less host time per call on small structures (15% at 64 atoms, 7% at 512 on an
  A100), with the same results (#749).
- CUDA: density normalisation is folded into the linear layer before it, and several small kernels are merged or
  faster (add backward, virial sums, dE/dY loads), with the same bits. fp32 linears switch to the TF32 kernel from
  768 atoms instead of 1280 (about 6% faster at 1000 atoms); fp32 energies in that range then carry the TF32
  kernel's error, about 4e-7 eV per atom against fp64 (`TM_LIN_SMALL_N=1280` restores the old choice) (#751).
- CUDA: the symmetric contraction evaluates coupling trees, 1.9x faster (BaTiO3 20,480 atoms: 1.44 -> 0.75 ms fp32);
  `TM_SYMCON_TREE=0` keeps the monomial walk (#752).
- CUDA fp32: the layer-2 backward receiver pass is about 25% faster (K-form contraction, staged edge records, 128
  registers, dE/dr reduced in the dE/dY_00 slot, whose terms only alchemical calls keep, in a variant compiled on
  first use); fp64 unchanged and bit-identical (#748).
- CUDA fp64: the first interaction layer sums the radial MLP's hidden layer over each atom's edges and finishes
  with dense products that include the following linear, about 13% off a 32 768-atom Si call (MACE-MP-0 medium
  83.6 to 72.4 ms, MACE-MPA-0 91.5 to 79.8 ms; A100); `TM_CONV_BASIS=0` turns it off, `1` on in fp32 (40.2 and
  43.7 ms against 46.4 and 50.4), where it can cost accuracy; used from 200 atoms in fp64, 1000 in fp32
  (`TM_CONV_BASIS_MIN`) (#747).
- CUDA: geometry and dE/dvec skip the skin-list slots past the cutoff, a one-system graph's virial is summed in the
  dE/dvec kernel, and two small launches are gone (BaTiO3 20,480 atoms: these kernels 0.98 -> 0.73 ms fp64, 0.68 ->
  0.56 ms fp32; 48 -> 46 kernels per call at 64 atoms). Same bits, except the stress (1e-15 relative) (#756).

### Fixes

- ASE calculator on CUDA: asking for per-atom stresses or energies between ordinary calls on the same neighbour
  list no longer crashes the process with an illegal memory access (#762).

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
