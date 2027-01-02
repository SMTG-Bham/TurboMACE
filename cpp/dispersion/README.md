# Integrated dispersion

This directory contains the D3(BJ), D4/EEQ and ATM implementation migrated from
Vanderfast 1.1.2. TurboMACE compiles and links it directly into `_core`; neither
the `vanderfast` Python package nor a sibling checkout is used at runtime or
build time. The original `vanderfast` C++ namespace is retained to make provenance
clear and keep numerical code separate from MACE operators.

`UPSTREAM.json` records the source revision and original upstream file hashes,
before migration edits. It also maps the relocated parameter and fixture files
back to their upstream paths; those hashes do not describe modified native files.
`src/` and `include/` preserve the original layout. The two reference binaries
are in `data/` and embedded at build time. Functional parameter JSON tables are
in `python/turbomace/data/dispersion/` at the repository root. Independent
simple-dftd3 1.6.0 and dftd4 4.2.0 fixtures are in `tests/fixtures/dispersion/`.

The source code is MIT. The scientific reference tables and parameters carry
the provenance described in `THIRD_PARTY_NOTICES.md`; complete licence texts
are retained in `data/licenses/` and included in installed packages.

D4 differs from upstream (and from dftd4 4.2.0) for partially periodic cells (TurboMACE #428): the
neighbour lattice of the coordination numbers, pair and three-body sums keeps the input's periodicity, so a slab
or wire has no images across its vacuum. The EEQ Ewald sum still treats any periodic cell as periodic in all
three directions, as multicharge does. Fully periodic and nonperiodic inputs are unchanged.

TurboMACE adds resident device interfaces to both contexts, shared strain-aware
neighbour caching, and `bridge.cu` for GPU coordinate conversion, gathering,
output conversion and accumulation. Public TurboMACE quantities use Å/eV;
the numerical dispersion kernels retain bohr/hartree and positive gradients.
The synchronous native `evaluate` interface remains available as an independent
integration baseline. All paths evaluate the same dispersion model and cutoffs.

The device cache returns one small validity/rebuild decision to the host per
system. It downloads coordinates only on a rebuild. D4 also retains convergence
checks for its charge solver and updates cell-dependent Ewald data when needed.
These paths cannot currently be captured in an external CUDA graph. MACE's own
internal CUDA graph replay remains available.

Cache reuse accounts for both atomic motion and cell strain. With row-vector
coordinates and cell matrices, let `F = H_ref^-1 H`,
`u = max_i ||x_i - x_ref,i F||`, and `epsilon = ||F - I||_F`. The cache preserves
each edge's integer image shift and requires `2u + epsilon R < skin`, where
`R = max(cutoff + skin)` over its neighbour lists. For a list with cutoff `c`
and reference radius `R_c = c + skin`, an omitted edge has reference length
`r >= R_c`. Its current length is at least
`(1 - epsilon)r - 2u >= R_c - epsilon R_c - 2u > c` under the shared bound.
Thus an omitted edge cannot enter any active cutoff before a rebuild, including
under shear or compression. The Frobenius norm bounds the deformation's operator
norm.
Coordinate wrapping is checked as an actual lattice-vector jump rather than a
minimum-image displacement, conservatively triggering a rebuild; reuse is also
disabled when the skin could conceal such a jump.

On the host, the pair term and coordination numbers of D3 with rational damping
use no neighbour list in a periodic cell (`src/host/host_image_sums.hpp`). The C6
coefficient of an atom pair is the same for all its images, so the geometry
enters through a few sums over the lattice translations per pair. The pair's
displacement `b` is folded into the cell, and the cell is divided into bins of
about 3.5 Å. With `m` the centre of the bin of `b`, a translation `T` can matter
only if `|m + T| <= c + |b - m|`, so each bin has a list of translations ordered
by `|m + T|` that serves its pairs as a prefix. The lists
(`src/core/image_table.hpp`) are kept while the cell deforms, with the strain
bound above. Only one vector per pair is stored, for the forces through the
coordination numbers. The threads take the pairs in up to 528 tiles of two blocks
of atoms. Each tile sums into its own small buffer for these atoms, and the
buffers are added in a fixed order, so the results are the same for any number of
threads. The work of a pair grows with the spread of the lists, so from 900 atoms
(1,600 without AVX-512) the sums over columns below are faster.
They also serve molecules, cells with few images within the cutoff, and DFT-D2
and zero damping. D4 takes its pair term from the same sums, with the derivative
by the charges, and its coordination numbers from the columns: its counting
function `erfc(7.5 (r / rc - 1)) / 2` is below 1e-19 from 1.853 `rc`, so few sites
take part.

These sums sort the atoms instead of listing neighbours
(`src/host/host_columns.hpp`). The cross-section of the box along its longest
direction `w` is divided into columns, and in each the atoms of one species are
stored in the order of `w`, with the periodic copies that an atom can reach. For
an atom at the distance `h` from a column's cross-section, the sites within the
cutoff `c` lie in a chord of the length `2 sqrt(c^2 - h^2)` along `w`, which is
one run of neighbouring sites. The loops over a run load whole vectors, and every
constant of the two species is the same for all of it. An atom sums over all of
its sites, so each pair is evaluated from both ends, no thread writes what
another reads, and the results are the same for any number of threads. The
positions are rounded to multiples of `2^-42` bohr or so, such that differences
of sites are exact and both ends agree on whether a pair is within the cutoff.
The columns are made anew in every evaluation, which takes about 0.1 us per
atom against 40 to 60 for the sums. Cells so thin that an atom would reach more
than 2^20 columns use the neighbour lists, which report their own limits.

The three-body term takes its triangles from the same columns
(`src/host/host_triangles.hpp`), each at the first of its atoms in their order. The
sites around this centre are copied into arrays with the factors of their sides:
`1/r^2`, `sqrt(C6)/r^3` and `(r0/r)^(16/3)`, which are powers of `t = r^(-1/3)`. A
triangle is then products of the factors of its three sides, and only the side
between the two sites u and v needs a root. With `a`, `b` and `c` the squares of the
sides, the energy is

    E = s9 sqrt(C6_ab C6_ac C6_bc) / (r_ab r_ac r_bc)^3 (1 + angle) / (1 + 6 prod (r0/r)^(16/3)),
    angle = 3/8 (a - b + c)(a + b - c)(-a + b + c) / (a b c).

The gradient of a side is a number times its vector. The sites collect these numbers
and the products of the third side's number with the vector of the other site, in
the arrays of the centre, and the gradient and virial follow from them at the end.
The loop over v goes through blocks that fit in the first caches, and through each
triangle in short steps over 16 vectors: one long chain of dependent operations per
vector would leave the processor waiting. With `HostOptions::single_triangles` these
loops take floats, twice as many per vector, from a copy of the arrays. Their sums
over a block are added to those in double. Weights below `1e-18` count as zero there,
because products of smaller ones would be subnormal numbers, which are very slow. What a centre adds to the atoms is rounded
to multiples of `2^-60` atomic units (a larger power for the virial of more than 63
atoms), so the sums are integers and their order does not matter.

The charge model of D4 needs the sum of `(erf(g r) - erf(a r)) / r` over the images
of every pair of atoms, where `a` is the Ewald parameter and `g` follows from the
two elements, and its derivative (`src/host/host_charge_sums.hpp`). `erf(x) / x` is
a smooth function of `x^2`: from the squared distance, sixteen polynomials give it
below `x^2 = 7.75`, and sixteen others what it lacks to `1 / x` up to 37.7, where
nothing is lacking in double precision (`src/host/host_error_function.hpp`). Most
images need only one polynomial of the eighth degree, without a root. The pairs
of a tile of two blocks of atoms are first moved to their nearest images, or to all
images within the tolerance of dftd4, and whole vectors of them then run through the
translations in the order of their lengths. The reciprocal sum of a tile is a product
of two matrices of phase factors. In the gradient the reciprocal sums of all pairs
follow from the structure factors of the charges and of their adjoint, in a time
that grows with the number of atoms alone.

Below 12,288 atoms (6,144 without AVX-512) the charge equations are solved by a Cholesky factorisation of
the lower triangle of the matrix (`src/host/host_cholesky.hpp`), in blocks of 64
rows and products of tiles that stay in registers. It starts at the last row, so
every step runs along rows. The adjoint equations of the gradient use it again. Larger
systems take MINRES, whose time grows with the square of the number of atoms.

Without the constraint on the total charge the matrix of a dense crystal can be
singular for a uniform charge, or not positive definite. The factorisation therefore
takes the matrix with one constant added to all its elements. The constraint makes
this constant irrelevant for the charges, and it moves the eigenvalue of a uniform
charge away from zero. A dense LU of the equations with their constraint remains for
crystals with less than some 3 Å³ per atom, where the constant does not suffice.

`batch.cu` evaluates the same sums for all systems of a CUDA batch in one set of
kernels (`turbomace::DispersionBatch`). Nothing in a call waits for the device:
the tables follow from the cells, which the host knows. Coincident sites and
positions that are not finite are reported by the next call or `check()`.
Systems of more than 2,048 atoms, the three-body term, the other dampings and D4
use a `DispersionContext` per system.

The table generators and their shared standard-library helper are retained in
`tools/`. With Python 3.11 or newer, run these commands from the repository root
to verify the binaries, parameters and provenance manifests byte for byte:

```bash
python -I cpp/dispersion/tools/generate_d3_data.py --check
python -I cpp/dispersion/tools/generate_d4_data.py --check
```

Each generator verifies the source commits and SHA-256 pins in `data/sources*.toml`.
It reads hash-checked local sources with `--source-dir NAME=DIR`, or uses the
shared `~/.cache/vanderfast/upstream` cache and downloads missing files from the
pinned commits. `--cache DIR` selects another cache. Omitting `--check` regenerates
the artifacts at their migrated locations; `--output-dir DIR` instead writes or
checks all three outputs together in a staging directory. No compiled scientific
library, Python dispersion package, CUDA runtime, or sibling checkout is needed
for regeneration. See [data provenance](docs/data-provenance.md) for the exact
layout, numerical conventions and optional compiled-reference verification.
