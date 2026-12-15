# Exact SM100 subperiods and local environments

Jobs 1014526–1014531 ran on shared Baskerville B200 nodes. The comparison
uses ordinary single-structure `model.compute(atoms)` calls returning energy,
forces and stress. The control sets `TM_CRYSTAL_AUTO=0`. Both arms retain the
ordinary automatic neighbour-list policy. Medians include MP-0 medium and
MPA-0 in fp32, mixed and fp64. The speedup column is the median of paired
ratios. Each system is measured separately.

| Case | Atoms | Control ms | Automatic ms | Speedup |
|---|---:|---:|---:|---:|
| Si 12 × 8 × 8 | 6,144 | 1.758 | 0.277 | 6.47× |
| Si slab | 6,144 | 1.659 | 0.286 | 5.60× |
| Repeating Si vacancy | 13,230 | 3.825 | 0.363 | 9.80× |
| Partially ordered Si/C | 9,216 | 2.668 | 0.313 | 8.72× |
| Isolated Si vacancy | 32,767 | 9.175 | 2.488 | 3.60× |
| Rattled Si | 4,096 | 1.267 | 1.295 | 0.98× |
| Moving atom in vacancy cell | 32,767 | 9.173 | 9.204 | 1.00× |
| Static disordered Si | 32,768 | 8.526 | 8.560 | 1.00× |

## What is checked

Complete motifs must match every coordinate in ASE repeat order and every
atomic number. A repeated axis must be periodic. The additional layouts
require at least 32 copies, a basis of at most 128 sites and the original
cell conditioning, coordinate, cutoff and neighbour-count guards. Periodic
flags are part of the cached basis identity, including for slabs. Uniform
strain can reuse an exact verified reference. Changed inputs are checked
again before any new result is placed in atom order.

On eligible calls with the default skin, a separate path can reduce static
point defects. It considers automatic lists of 24,576 to 131,072 atoms on
fully periodic axis-aligned cells. It compares all coordinates, species,
periodicity and cell values with the stored geometry on two consecutive
list hits. On the third hit it attempts a single resident classification,
requiring exact lattice reconstruction and at least fourfold compression
of both site and edge counts. An edit or failed attempt disables this
plan on that list. All predictions are recomputed. A changed structure
keeps the ordinary validated list or triggers the usual rebuild.

A single vacancy in 32,767-atom silicon used 6,350 representatives in
fp64 and 6,555 in fp32 or mixed. The classification call (fifth overall)
took 15.11 ms at the median, compared with a warm 9.18 ms control call.
For each pair, use the measured fifth call minus the warm control time
as the extra cost, then divide by the warm per-call saving and round
up to estimate the additional calls needed. The resulting crossover
was call six or seven, assuming equal costs for the first four calls.
Time across all 55 observations gave a 2.74× median speedup here.
Shared-node scheduling and lazy initialisation can affect first calls.

## Errors

The table reports maximum absolute differences across all cases. For
each arm check the first and last frame against the same full frame.
Also compare to a fresh `skin=0` search with crystal reduction disabled
on each starting structure. CUDA tests cover per-site energies, in-place
edits, a change of slab periodicity, collective motion, cache invalidation
and a one-ULP symmetry violation. Job 1014501 passed all 123 tests in
`tests/native/test_crystal_repeat.py` and
`tests/backends/cuda/test_cuda_repeated.py`.

| Precision | Energy eV/atom | Force eV/Å | Stress eV/Å³ |
|---|---:|---:|---:|
| fp32 | 5.238e-07 | 1.199e-06 | 2.109e-08 |
| mixed | 3.689e-07 | 1.274e-06 | 3.616e-08 |
| fp64 | 1.243e-14 | 1.19e-13 | 6.722e-15 |

## Reproduction

Start with a 5.43 Å cubic eight-site diamond Si basis. Repeat 12 × 8 × 8
for the first case. Build the slab from three layers of conventional
cells, 4.5 Å vacuum on either side, open z, then repeat 16 × 16 × 1.
Delete index 15 from a 2 × 2 × 2 basis and repeat 5 × 6 × 7 for periodic
vacancies. Substitute C at indices 1, 4, 13 and 21 of a 2 × 2 × 1 basis,
rattle its sites by 0.01 Å with seed 3 and repeat 8 × 6 × 6. For the
isolated defect, delete the middle site of a 16 × 16 × 16 structure.
The moving variant advances the last site by 0.00001 Å in z per step
beginning with the unchanged reference. The 4,096-atom and 32,768-atom
negative controls have an independent 0.02 Å Gaussian displacement per
coordinate with seeds 42 and 19.

Run four blocks per case in control, automatic, automatic, control order.
Reset the two list caches between blocks. Discard the first 15 calls of
each block for warm timings. Average the two medians of 40 subsequent
synchronised calls per arm. No model import or loading is included.
The CSV contains per-pair wall times, atom-steps/s, shared process peak
RSS and PyTorch allocation peaks. Device usage is a snapshot. These
memory observations span both implementations. PyTorch's peak excludes
direct engine allocations.
