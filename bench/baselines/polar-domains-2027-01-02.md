# Fewer reductions in CPU charge equilibration

On two CPU ranks, MACE-POLAR-1-S now makes **16 long-range all-reduces
per force call**, down from 22. This counts the reductions requested by
the long-range operators. It excludes halo exchanges, setup and assembly
of the final energy and stress.

## What can be combined?

For each spin channel the forward pass needs both the sum of learned
weights and the sum of trial charges. Those determine the denominator
and charge residual. Both sums can be formed during the same walk over
owned atoms. The resulting four columns use a single rank reduction.

The reverse pass also needs two sums per spin. With incoming gradient
`g`, normalized weight `w` and residual `R`, accumulate `g * w` and
`(g * R) * w` side by side. The
[projection and its transpose](https://github.com/osoulas/mace-lean/blob/509959271a5b1938d902640c9f2d8ce1b5ae1bbb/MaceLean/ChargeSensitivity.lean)
explain why the same weighted sum appears twice in real arithmetic
with nonzero weight sum. Deriving the second from the rounded first
would change the order of floating-point operations. Keep both sums,
the zero-denominator branch and the original order within each column.

The three charge corrections now require six reductions of four doubles
in total. Previously they needed twelve of two doubles. The ten larger
reductions have identical widths and order. At two ranks all output
hashes matched. A collective library may use a different summation order
on larger communicators.

## What changed in the results?

The [raw records and verifier](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/e9aee10c639bbd730b98c3bc6b44a80242c95681/bench/baselines/polar-domains-2027-01-02)
compare the parent and packed builds at both precisions. All eight fields
matched byte for byte on the [495 precision cases](polar-stages-2027-01-02.md)
and on eight synthetic batch pairs. The latter use 8,128 or 8,256 atoms,
either side of the first multi-chunk sum, with one or two CPU threads.
This preserves the existing fp32 accuracy limits on compressed cells.

The two-rank test used 48 atoms of periodic water, exact radials and
Gloo on loopback. Each process owned 24 atoms, with 41 and 42 ghosts.
Against a single process the largest scaled energy, force and stress
errors were 2.54e-11, 1.53e-7 and 2.84e-9 in fp32, and 0, 8.23e-16
and 6.94e-18 in fp64. The control and packed builds had identical errors.

## Wall time on a shared CPU host

One pinned AMD EPYC 9V74 core per rank. For each of 20 alternating ABBA
and BAAB groups, each block times three calls on the prepared graph.
Use the slower rank in each block and average the two blocks per build.
RSS is the largest process high-water mark including setup. Other CPU
tests ran on separate cores under the same CPU quota.

| Precision | Median ms per call | Atom-steps/s | Peak MiB per process | Median paired old/new, middle half |
|---|---:|---:|---:|---:|
| fp32 | 225.33 → 216.45 | 213.0 → 221.8 | 473.4 → 473.8 | 1.120, 0.869–1.338 |
| fp64 | 246.63 → 243.35 | 194.6 → 197.2 | 543.1 → 543.4 | 0.952, 0.881–1.107 |

The median paired fp64 ratio was below one despite the separate medians
favouring the packed version. It won 9 of 20 groups in fp64 and 13 of
20 in fp32. Both intervals span parity. These measurements establish
the reduction count. Full socket and multi-node timings remain open.
