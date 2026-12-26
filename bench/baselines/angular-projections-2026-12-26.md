# Angular projection checks on eight exports

26 December 2026, issue #1024. The earlier [B200 study](b200-projection-929.md)
found a removable projection in MP-0 medium. This CPU check asks which
other exports have the same structure and weights. Only MP-0 medium
qualified in this set. There are no new GPU timings.

## Which columns survive

For every convolution immediately followed by its output linear, take
the linear paths to blocks of angular degree above zero. Count a column
once if any of its weights in any such path rounds to nonzero fp32.
The columns are counted before the engine's optional parameter flushing.
Entries follow the order of the convolutions. Different models have
different counts of these pairs.

| Export | Program SHA-256 prefix | Output columns | Live columns by projection |
|---|---|---:|---|
| OFF23 small | `4324e5ee1631` | 96 | 96, 96 |
| MP-0 medium | `0d86f552fc69` | 128 | 38, 0 |
| MP-0b2 small | `923523bc977d` | 128 | 128, 112 |
| MPA-0 medium | `234e50ea9926` | 128 | 128, 127 |
| OMAT-0 medium | `299edc46a573` | 128 | 128, 128 |
| POLAR-1 S | `59d05ca6402b` | 512 | 512 |
| POLAR-1 M | `ed98fc72c628` | 512 | 512, 512 |
| POLAR-1 L | `1f2edcdcc4fe` | 512 | 512, 512, 512 |

Column counts alone cannot authorise pruning. The rewrite requires a
single consumer of each intermediate value, matching convolution and
projection paths and a scalar symmetric contraction. The loader also
excludes models with extra system inputs, including POLAR.

All 131,072 nonscalar weights of the second MP-0 medium projection were
nonzero in float64 and rounded to zero in fp32. Seven entries in the
first projection and 117 in the second MP-0b2 small projection rounded
to fp32 subnormals. On these exports both pruning and channel packing
made the same choices with host denormal flushing enabled and disabled.
In a synthetic projection, the single weight `2^-149` distinguishes the
policies. A host cast followed by a comparison can report zero with
flushing enabled. The new test checks the magnitude against the exact
rounding midpoint `2^-150` and reads stored fp32 bits directly.

## CPU checks on MP-0 medium

Apply each private rewrite explicitly, then load both the full and
rewritten programs on CPU in fp32. Use 64-atom diamond Si at lattice
constants 5.43 and 4.20 Å. Repeat after replacing every other atom by
oxygen. Rattle with standard deviation 0.02 Å and seed 17. Evaluate
energy, site energies, forces and strain derivatives on the full graph
at the model cutoff. Repeat with `TM_FLUSH_SUBNORMAL` set to 0 and 1.

| Rewrite | Checks | Peak energy (eV/atom) | Peak site (eV) | Peak force (eV/Å) | Peak stress (eV/Å³) |
|---|---:|---:|---:|---:|---:|
| Prune, exact and spline | 16 | 0 | 0 | 0 | 0 |
| Prune and trim radial suffix, exact only | 8 | 0 | 0 | 0 | 0 |
| Prune and pack channels, exact and spline | 16 | 4.79e-7 | 5.37e-6 | 1.78e-5 | 5.97e-7 |

Errors are maximum absolute differences from the full CPU fp32 program
with the same radial mode and parameter policy. Stress divides each
strain derivative by that cell's volume. The largest force difference
under packing occurred for compressed Si/O with splines. A sampled
spline error of 1.1e-7 exceeded the 1e-7 tolerance in this screen.
Packing changes the summation order. Keep it opt-in and repeat on the
intended device before using these cases for a performance decision.

For the CUDA check set `TM_REPEATED_MP0` to a trusted export and run
`python -m pytest -q -rs tests/backends/cuda/test_zero_projection.py`.
Compare automatic and packed runs on an SM100 device. Use the same
graph, radial mode and precision on both sides and check the actual
kernel choices before timing.
