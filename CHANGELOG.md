# Changelog

## Unreleased

- Cells that do not fit on an NVIDIA GPU in tiles no longer stop with an out-of-memory error. From 131,072 atoms the
  call cuts the cell into boxes ("bricks"), evaluates them one after another with the atoms around each, and keeps
  everything else in host memory. Results agree with an ordinary call to rounding. On a 183 GB B200 with MACE-MPA-0
  medium, energy, forces and stress of 253 million SrTiO₃ atoms take 153 s in fp32 with 16 GiB of host memory. 43.7
  million atoms take 19.5 s with 5 GiB, and 27.9 s with 91 GiB in tiles. `compute`, the ASE calculator, `MD` and
  `Relaxation` switch by themselves. `model.bricks` turns this off or on for any cell, on the CPU too. Models with
  dispersion or long-range terms still need the whole cell on the GPU.

- Linear layers in fp32 use the tensor-core instruction of data-centre Blackwell cards (`tcgen05.mma`) from 512 atoms,
  on B200, GB200, B300 and GB300. On a B200, MACE-MPA-0 and MACE-OMAT-0 medium take 7 to 16% less time for 625 to
  40,000 atoms of SrTiO₃, with 70 to 78 MiB more GPU memory, and MACE-OFF23 small 8 to 16% less for 1,029 to 5,184
  atoms of water. Forces are closer to fp64 than before. The other three cards were not tested. Results change by
  rounding, and `TM_LIN_TC5=0` returns to the earlier kernels.

- LAMMPS on several GPUs of one machine copies the halo from GPU to GPU, also without a GPU-aware MPI, instead of
  through host memory. On two B200s a step with MACE-MPA-0 medium takes 24 to 48% less time in fp32 and 31 to 57% less
  in fp64 for 5,000 to 320,000 atoms, and from 40,000 atoms two GPUs are 1.4 to 1.55 times as fast as one. Results are
  unchanged beyond rounding. Set `TM_LAMMPS_PEER=0` for the exchange through host memory.

- CUDA LAMMPS runs of any size find their neighbours on the GPU, not only from 2^21 atoms per rank, and LAMMPS builds
  no neighbour list on the CPU. On one B200 with a new list every 20 steps, a step with MACE-MPA-0 medium takes 19 to
  37% less time in fp32 and 13 to 25% less in fp64 for 320 to 40,000 atoms, and 4 to 9% less beside eight CPU cores.
  The arrays of the search stay on the GPU between two lists (about 90 bytes per atom, up to 2^20 atoms per rank).
  Rounding can change. Set `TM_LAMMPS_SEARCH=0` for the LAMMPS list. `pair_style turbomace/kk` keeps the list of
  KOKKOS, which is built on the GPU.

- `FixInternals`, and `FixBondLengths` with more than eight connected bonds (more than three on CUDA), are solved in one
  native loop on the CPU and one kernel on CUDA instead of thousands of tensor operations per MD step. On one CPU core a
  step of 13 atoms with a fixed bond and angle takes 0.4 ms instead of 7.8, and with 12 connected bonds 0.4 ms instead
  of 47. Results agree within the tolerance. Set `TM_BONDS_FUSED=0` to compare.
- MD on CUDA with `FixInternals`, `FixCom`, `Hookean` or `ExternalForce` and with any number of fixed bonds replays its
  steps as CUDA graphs, at fixed cells and with a barostat. On a B200 with MACE-MPA-0 medium in fp32 an NVT step of 40
  atoms with a fixed bond and angle takes 0.23 ms instead of 24, one with 12 connected bonds 0.24 ms instead of 45, and
  one with `FixCom` 0.29 ms instead of 0.88.

- Nudged elastic bands stay on the GPU during `run_fire`, `run_anderson` and `AutoNEB`. Two or three CUDA kernels take
  the step instead of NumPy, and the neighbour list is kept between steps. On a B200 with MACE-MPA-0 medium a step of 7
  images takes 37 to 64% less time in fp32 and 32 to 56% less in fp64 for 40 to 5,000 atoms per image. Results change by
  rounding. Set `TM_NEB_FUSED=0` for the steps on the host.
- A step of `Dimer` takes 9 to 27% less time on a B200 for structures from a CIF file or with a space group in `info`. A
  displaced probe shares everything but its positions with the centre, instead of a full copy of the `Atoms` object.
  Results are unchanged, also for `MinimumModeFollowing`.
- CUDA relaxations with `BFGS`, `CellAwareBFGS`, `MDMin`, `GradientDescent`, `ConjugateGradient`, `LBFGSLineSearch` and
  `BFGSLineSearch`, and with any of the other first-order optimisers and a `UnitCell` or `StrainCell`, replay each step
  as one CUDA graph instead of launching 100 to over 1,000 small kernels. On a B200 with MACE-MPA-0 medium a step takes
  17 to 78% less time in fp32 and 8 to 77% less in fp64 for 40 to 640 atoms. The results are those of the launched steps.
  Set `TM_RELAX_GRAPH=0` to compare.
- `PreconLBFGS`, `GPMin` and `TrustRegionQuasiNewton` spend less time beside the model on CUDA. The two-loop recursion
  of the first and `GPMin`'s minimisation of its surrogate replay as CUDA graphs instead of hundreds to thousands of
  launches per step, with the same bits. The iterations for the trust-region shift run on the host and stop once they
  repeat, so those steps can change by rounding. On a B200 with MACE-MPA-0 medium a step takes 13 to 40%, 74 to 78% and
  48 to 59% less time. `TM_PY_GRAPH=0` turns the graphs off.

- CUDA calls of one structure that search their neighbours anew (`skin=0`, or a structure that changes) take less time
  again. Since 0.1.1 the engine had counted the pairs of lists that PyTorch searched, above 4,096 atoms, although all
  lie within the cutoff, and the stress of a single structure took the longer path of batches.

- MACE-MP-0 small and medium need less time and memory on CUDA in fp64, and in LAMMPS with CUDA. On a B200 the medium
  model runs 1.8 to 2.5 times as fast in fp64 for 320 to 40,000 atoms, and the GPU memory at 40,000 atoms falls from
  5,228 to 4,082 MiB. In LAMMPS it runs 1.9 to 2.3 times as fast in fp32 and fp64 with 5 to 12% less GPU memory. The
  last layer's angular channels, whose weights are below 1e-96, are left out there too, as in Python in fp32.
- CPU convolutions read the radial table in an order that finds more of it in the cache: atoms of one element that lie
  near each other take turns, eight neighbours at a time. On all cores of two Xeon 8568Y+ or 8360Y, MACE-MPA-0 medium
  takes about 3% less time in fp64, and 6 to 7% less for 648 atoms of water. Energies are unchanged, and forces change by
  rounding.
- CPUs without AVX-512 form the radial weights of a neighbour once for each path of a convolution, instead of in each of
  its kernels. With AVX2, MACE-MPA-0 medium takes 6 to 7% less time on all cores of two Xeon 8568Y+ or 8360Y, and 5 to
  10% less on one core. Results are unchanged.
- B-spline radial tables meet `spline_tol` again after a run moves to structures with fewer elements. Relaxations, MD
  and path integrals with one loaded model kept rows that were searched for larger column scales: with MACE-OMAT-0 in
  fp64, relaxing O₂ after MgO left an error of 1.1e-7 in the tables instead of 1e-8, and of 1.6e-8 eV/Å in the forces.
  Models with a table for each element pair were affected. Tables of calls to `compute` were not.

- An A100 computes fp32 linear layers above 1,024 atoms from
  [split fp16 products](docs/accuracy.md#split-fp16-linear-layers). With MACE-MPA-0 and 1,080 to 40,000 atoms of SrTiO₃
  it takes 9 to 10% less time per call, and the errors against fp64 are as a mean smaller than before, though not in
  every system. Results change by rounding. `TM_LIN_TC=0` turns the products off. Mixed precision is as before.
  `TM_LIN_TC=3`, which asked for these products on a B200 before, no longer pulls its results towards zero.

- Force calls in fp64 take 10 to 22% less time on B200 for 512 to 20,480 atoms (MACE-OMAT-0 and MACE-MPA-0 medium).
  The receiver that forms both gradients in one pass had been left out because its kernel keeps 8 bytes of local
  memory. Results are unchanged.

- Calls and MD steps on small systems take less time outside the engine. An ASE call for the forces and the stress of a
  water molecule with MACE-OFF23 small takes 219 instead of 242 µs on one core. The test of whether the neighbour list
  still holds is compiled at any size now, and the volume of a cell that does not change is kept. While a CPU model stays
  on one neighbour list in a fixed cell, `compute(atoms, skin=...)` and the ASE calculator go through a single call into
  the engine. Results are unchanged.

- The `Melchionna` barostat runs in the CUDA step graphs, and it, its
  thermostat and `MaskedMTK` take one loop on the CPU or one CUDA kernel each
  time they act on a step. The matrix exponentials of `Melchionna` no longer
  make the host wait for the GPU. Results change by rounding.

- CPU calls take less time with many threads, which wait for each other less often: a force call of MACE-MPA-0 has 7
  parallel loops instead of 18. The distances, harmonics, density, short-range repulsion and edge gradients are formed
  block by block in the passes of the convolutions (`TM_EDGE_RUNS`), and the sums over the senders where they are read
  (`TM_CONV_SUM_LATE`). Each thread keeps its own share of the atoms from one pass to the next, which takes the place of
  the shares of the sockets (`TM_CONV_NUMA` is gone). With fewer atoms than threads each atom has a thread of its own,
  and a long run on such a structure uses no others. Results change by rounding in models with a density or a
  short-range repulsion, and in the virial.

- The convolutions take less time on CPUs. Nodes with 72 and 96 cores need 6 to 34% less time per call for MACE-MPA-0 in
  fp32 and 135 to 20,480 atoms, and 8 to 22% less for MACE-OFF23 small and 24 to 5,184 atoms of water. The first
  convolution, whose input depends on the element alone, sums the last hidden layer of the radial network over the
  edges of each neighbour element instead of forming the radial weights of every edge, and takes the linear layer behind
  it along (`TM_CONV_BASIS`, `TM_CONV_FOLD`). In the later ones eight edges of an atom share the rows they read, and with
  many radial weights, as in MACE-MPA-0, an atom takes its edges in the order of their lengths (`TM_CONV_ORDER`). The
  places in the radial table, the spherical harmonics and the gradient of each edge are formed for 8 or 16 edges at a
  time. On two sockets the threads of both finish the backward pass together. Results change by rounding.

- CPU force calls take a block of 12 atoms through all operations between two convolutions before the next block, which
  keeps what they write in the caches. With 72 cores the calls take 7 to 25% less time in MACE-MPA-0 for 135 to 40,000
  atoms and 20 to 41% less in MACE-OFF23 small for 192 to 5,184 atoms of water. The values that only these operations
  use exist for the blocks at hand alone. Results are the same with and without blocks (`TM_NODE_RUNS=0`), and change by
  rounding against 0.1.1 in the virial and in models with a density.

- Force calls on CPUs take up to 15% less time, because the backward pass of the convolution reads less memory and
  forms the radial weights of an edge once. With 72 cores MACE-MPA-0 in fp32 takes 5% less time for 1,080 and 2,560
  atoms, 9% less for 5,000 and 12% less for 8,640, and MACE-OFF23 small 12 to 15% less from 1,536 atoms. An edge's term
  of the sender gradient is now formed next to its receiver's gradient and summed over blocks of atoms, and builds with
  AVX-512 take all pairs of an instruction in one kernel. The sums take memory during the backward pass, at most 8,192
  rows per thread (`TM_CONV_WAVE`). Results change by rounding. `TM_CONV_SEND_ROWS=0` and `TM_CONV_PASS=0` turn the two
  off.

- Noise from counters (`MD(..., noise="hash")`, `domains=`, `GLE`, `QTB` and
  path integrals) takes one kernel on CUDA and one loop on the CPU instead of
  20 to 150 tensor operations per draw, and `Langevin` steps with it run in
  the fused CUDA kernels. The random numbers are the same, on CUDA to
  rounding, so continued runs keep their noise.

- `OPESExpanded` with a `MultiThermal` ladder works on CUDA with Triton
  before 3.4, which PyTorch 2.7 installs. The first step failed with
  `NameError: tl is not defined`.

- The pressure in MD with a barostat is right where `FixBondLengths` or `FixInternals` ties an atom to one that
  `FixAtoms` holds. The force of the bond on the fixed atom was missing from the virial, so the pressure, and with it
  the cell, depended on where the origin lies. For eight rigid water molecules with one fixed oxygen atom 6 Å from it
  (MACE-MP-0 small, 300 K) the pressure was 2.1 GPa too high on average. Releases 0.1.0 and 0.1.1 are affected with
  every barostat except `MonteCarloBarostat` and `molecular=True`, which refuse this combination. Runs without a
  barostat, relaxations, and runs whose fixed atoms have no fixed bonds are unchanged.

- The CPU stores its radial tables as [quintic B-splines](docs/accuracy.md#b-spline-tables), 7 to 14 times smaller
  than cubic tables: 306 to 21 MB for MACE-MP-0 medium and 2,962 to 360 MB for MACE-MPA-0 with twelve elements in fp64.
  The fp64 tables are built to a tenth of `spline_tol`, so energies are 2 to 10 times and pressures 6 to 34 times
  closer to the exact network. Time per call is unchanged or slightly shorter. CUDA uses B-splines, built on the GPU,
  in place of cubic tables over `spline_mem_budget`. Set `TM_BSPLINE=0` for cubic tables or `TM_BSPLINE=1` for
  B-splines at any size.
- D3 and D2 on CUDA take less time and hardly any memory from 2,048 atoms. The atoms are sorted into bins for every call
  and the kernels find the pairs from the geometry, without a neighbour list out to 32 Å. An MD step of MACE-MPA-0 with
  D3(BJ) takes 39 to 49% less time on a B200 and 36 to 41% less on an A100 (5,184 to 98,304 atoms), and 98,304 atoms of
  water need 7.9 instead of 29.1 GiB. Beside a model in `fp32` or `mixed` the terms of the pairs are evaluated in single
  precision and added up in double. That changes energies by about 1e-9 eV/atom and forces by up to 5e-8 eV/Å, and
  `TM_D3_FP32=0` keeps double. Otherwise results change by rounding. `TM_D3_LIST=1` keeps the list.
- D3(BJ) of structures of 1,000 to 4,000 atoms on CUDA takes the atom pairs in tiles and stores no sums for them. An MD
  step of MACE-MPA-0 with D3 takes 7 to 22% less time on a B200 in fp32 (6 to 17% in fp64), and structures of 1,080 to
  1,715 atoms need 90 to 226 MiB less. A batch whose smallest structure has 1,000 atoms takes one set of kernels for all
  of them. Results change by rounding. `TM_D3_TILES` sets the number of atoms from which tiles are used.
- D3(BJ) of structures below 1,000 atoms on CUDA shares the periodic images of an atom pair among up to 32 threads, as
  many as keep the GPU busy, and evaluates them in single precision beside a model in `fp32` or `mixed`. An evaluation
  takes 5 to 52% less time on a B200 and 18 to 48% less on an A100 beside such a model, and up to 51 and 38% less in
  `fp64`. Single precision changes forces by up to 2e-8 eV/Å and energies by up to 5e-8 eV/atom, and `TM_D3_FP32=0`
  keeps double. Otherwise results change by rounding.
- The three-body term of D3 and D4 on CUDA takes less time. The sites of each triangle are ordered along a cell vector,
  which leaves a quarter fewer candidates, each triangle takes about 40% fewer instructions, and the threads no longer
  wait for the same bank of shared memory. Beside a model in `fp32` or `mixed` the terms of the triangles are evaluated
  in single precision and added up in double. An evaluation of D3 with the term then takes 64 to 80% less time on a B200
  (135 to 12,288 atoms) and one of D4 58 to 74%. In `fp64` it is 50 to 65 and 46 to 59%. Single precision changes forces
  by up to 6e-8 eV/Å, and `TM_D3_FP32=0` keeps double. Otherwise results change by rounding.
- D3 with the three-body term on CUDA needs an eighth of the memory from 512 atoms: 35 instead of 289 KB per atom of
  water. The pairs take no neighbour list, as without that term, and the list of the three-body term ends at its own
  cutoff and holds each pair once. Results change by rounding. `TM_D3_LIST=1` keeps one list for both. Lists of D3 and
  D4 that grow during MD no longer take half of their size on top.
- D4 of periodic structures of 6,000 atoms and more on CUDA solves its charge equations without a stored matrix, which
  held up to 40 bytes for every two atoms with its derivatives. Near pairs and sums over waves give its products
  instead. On a B200 water with 12,288 atoms takes 276 instead of 386 ms and 0.9 instead of 6.5 GiB, and water with
  41,472 atoms 1.1 instead of 2.0 s and 3.1 instead of 68 GiB. Charges, energies, forces and virials change by up to
  6e-12 of their size. `TM_D4_MATRIX=1` keeps the matrix.
- D4 on CUDA needs less memory from 512 atoms: 191 instead of 523 MiB for 1,536 atoms of water, and 6.5 instead of
  9.1 GiB for 12,288, where its charge equations hold most of the rest. The pair term takes its sites from bins, as D3
  does, so the list ends at the cutoffs of the coordination numbers and the three-body term. Results change by rounding.
  `TM_D3_LIST=1` keeps the long list.
- The neighbour list of the three-body term of D3 on CUDA takes 4 instead of 16 bytes for each pair of sites, and that of
  D4 4 instead of 20: a site is its atom and the cell of its image in as few bits as they need. D3 with that term then
  holds 115 instead of 423 MiB for 12,288 atoms of water, in the same time. Atoms that drifted many cells away no longer
  make the search of small cells slower. Results change by rounding.
- MD and relaxations with `domains=` over several ranks take models with D2, D3 or D4 on CPUs and on CUDA. On CUDA the
  ranks share the pairs and the triangles of the three-body term, and each holds its own part of the neighbour list. Each
  solves the charges of D4. On CPUs each rank evaluates the correction of the whole structure and keeps its own atoms.
- MD with D2 or D3 uses the wide skin of the model's neighbour list, as MD without them does, and builds the list less
  often.
- Atoms need less memory: node arrays take 38.7 instead of 46.7 KB per atom for MACE-MPA-0 on CUDA in fp32 without
  tiles, and 45.8 instead of 51.9 KB for MACE-MP-0 medium on the CPU. CUDA builds its radial tables with a quarter of
  the temporary memory, which set the peak of small systems. Results are unchanged.
- Long runs on one structure on the CPU, such as MD, find out how many of the `OMP_NUM_THREADS` threads are fastest, and
  loops that are too short to share stay on one thread. With all cores of a node allowed, cells of up to 200 atoms take
  7 to 55% less time on two Xeon 8360Y (72 cores) and cells of up to 320 atoms 4 to 71% less on two Xeon 8480CL (112
  cores). Larger cells take about the same time. Results are unchanged. `model.num_threads` sets a fixed count, and
  `TM_AUTO_THREADS=0` turns the [search](docs/reference/configuration.md#threads) off. Two threads that the kernel
  leaves on one core are separated.
- CUDA prepares the radial tables of small and medium MACE-MP-0 and MACE-MPA-0 in smaller batches, from 32 MiB beside
  the tables instead of 240 for the 1,794 columns of MACE-MPA-0. This had set the peak of systems of a few hundred
  atoms: 320 atoms now take 990 instead of 1,160 MiB on a B200. `TM_TABLE_SCRATCH_MB` sets the size. The products of
  these models use TurboMACE's own kernels on every CUDA device (before only on SM100), so the batch size does not
  change the tables. On SM80 results change by rounding. Models with other radial networks keep cuBLAS and its batches.
- L-BFGS on CUDA updates its history in place from 100,000 instead of 1,048,576 atoms. Below that it replays its step as a
  CUDA graph, which holds several copies of the history. On a B200 a relaxation with MACE-MPA-0 in fp32 peaks at 23,533
  instead of 29,009 MiB with 486,680 atoms and at 9,119 instead of 11,189 MiB with 135,000, and a step takes at most 1%
  longer. `TM_LBFGS_LEAN=0` keeps the graph at every size.
- `TM_CUDA_STACK=0` starts with smaller stacks for the threads of the GPU, which otherwise take 296 MiB on a B200 and
  216 MiB on an A100 in every process. CUDA raises them for the kernels that need more.
- The models of a `Committee` or a `SumModel` on CUDA share one workspace, as they run one after the other. Before, each
  kept the features, the edge geometry and the tile buffers of its last call. MD of four
  MACE-MPA-0 models with 40,000 atoms peaks at 5,959 instead of 12,325 MiB on a B200 in fp32, and at 9,393 instead of
  21,219 MiB in fp64, in the same time. `TM_SHARE_WORKSPACE=0` gives each model its own again.
- An ASE calculator, `NEB` or `DomainSystem` that is no longer used frees its model and the model's GPU memory at once.
  Each was part of a cycle of references, so the memory stayed until Python's next full garbage collection.
- The members of `Committee.compute` on CUDA find their neighbours as in their own `compute`, on the GPU or from a list
  that still holds. Before, the host made one list for all of them. Four MACE-MPA-0 models on a B200 take 1.26 instead
  of 4.38 ms for 320 atoms in fp32, and 61 instead of 274 ms for 40,000.
- LAMMPS runs on CPUs leave most of the pairs in LAMMPS's skin out of the model's graph: it takes those within the
  cutoff plus 0.5 Å from the LAMMPS list and chooses again when an atom has moved 0.25 Å. Ranks exchange only the ghost
  atoms of these pairs, about a third of all with 80 atoms per rank. With LAMMPS's default skin of 2 Å and 9 or 72
  processes on two Xeon 8360Y a step takes 9 to 43% less time. The pressure changes by rounding. `TM_LAMMPS_SKIN` sets
  another width.
- The CPU needs 48 bytes less per edge: the edge gradients are written into the memory of the node arrays, which are
  no longer needed then, and the unit vectors are formed where they are read. For SrTiO3 with a cutoff of 6 Å that is
  3.5 KB per atom, about 6% of the engine's memory for MACE-MPA-0 in fp32. Results are unchanged.
- CUDA needs less memory for each atom without tiles. The first layer's basis products, 4 KB per atom and element in
  fp32, share the memory of the node arrays, and the edge gradient of the harmonics holds only the columns that are
  written, 48 bytes less per edge where compact gradients apply. Results are unchanged.
- CUDA calls on 131,072 atoms or more without tiles run each convolution together with the linear map after it in up to
  8 blocks of atoms, so the widest node values, and the first layer's basis products, hold one block. Smaller calls do
  so where they would not fit in memory otherwise, before they use tiles. Results change by rounding. Set
  `TM_CONV_BLOCKS` for another number of blocks. On a B200, SrTiO3 with 625,000 atoms takes 27.3 instead of 36.6 GiB
  with MACE-MPA-0 in fp32 and 46.0 instead of 64.6 GiB in fp64, and cells of up to 3.89 instead of 2.76 (fp32) and
  2.11 instead of 1.44 million atoms (fp64) run without tiles. Steps take up to 0.8% longer.
- CUDA calls of 131,072 atoms and more that fit without tiles need less memory. The last layer runs forward and then
  backward for one block of atoms after the other, so its features and their gradients take the memory of one block.
  With MACE-MPA-0 on a B200, 486,680 atoms take 20.7 instead of 23.8 GiB in fp32 and 196,520 atoms 18.6 instead of
  20.0 GiB in fp64, at most 0.5% slower. Energies per atom keep their bits. `TM_LAST_BLOCKS=0` runs the layer as before.
- Cells that run in tiles on CUDA need less memory. With MACE-MPA-0 on a B200 the peak falls from 114 to 74 GiB for
  5,000,000 atoms of SrTiO₃ in fp32, and from 122 to 80 GiB for 2,560,000 atoms in fp64, with the same time per call.
  10,985,000 atoms in fp32 and 5,000,000 in fp64 no longer keep 74 GiB in host memory and take 13% less time. The last
  layer runs once for each tile, its backward pass right after its forward pass, and every call holds the edge geometry
  of one tile. Results are the same bits. `TM_TILE_LAST=0` runs the last layer twice again, and
  `engine.tile_geometry = 0` holds the geometry of the whole graph.
- The first layer of cells in tiles on CUDA runs over the few functions that span its radial weights, as it does without
  tiles, and the last layer writes four gradients per edge in fp32 instead of one for each harmonic. With MACE-MPA-0 on a
  B200 a call takes 12 to 19% less time in fp32 and 24 to 31% less in fp64, for 0.2 to 43 million atoms of SrTiO₃. Where
  the first layer's features do not fit on the GPU, its tiles are computed again in the backward pass and do not go
  through host memory. That takes 6 to 8% more time than keeping them and 60% less memory of the GPU. Results change by rounding.
  `TM_TILE_BASIS=0` and `TM_RECV_COMPACT_GY=0` restore the former kernels.
- Cells that run in tiles on CUDA take 13 to 35% less time. Each tile adds its gradients and forces to the sending atoms
  directly, as calls without tiles do, and no longer writes them for every edge and sums them over sorted lists. With
  MACE-MPA-0 and SrTiO₃ in fp32, 5,000,000 atoms take 2.74 instead of 3.22 s on a B200, and 2,560,000 atoms 3.95 instead
  of 6.08 s on a 40 GB A100. The peak of the GPU falls by 1 to 11 GiB. Forces and stress then differ in the last
  bits from run to run, as they do without tiles. `TM_DETERMINISTIC=1` keeps the sums over lists, and so does
  `TM_TILE_ATOMIC=0`.
- LAMMPS and domain decomposition on CUDA use these savings too where a GPU's share of the atoms needs tiles: the last
  layer runs once, the first layer takes its faster path, and the gradients are added to the atoms directly. Molecular
  dynamics of 10 million atoms of SrTiO₃ with MACE-MPA-0 in fp32 takes 2.59 instead of 3.70 s per step on two B200s, and
  70 instead of 120 GiB of each GPU.
- The CUDA backward of the symmetric contraction writes the gradient of its input over the input, in calls without tiles
  on more than 4,096 atoms (`TM_GRAD_IN_PLACE=0` for separate memory). Results are unchanged. Together with 8 blocks,
  node arrays for three elements in fp32 take 23.1 instead of 38.7 KB per atom for MACE-MPA-0 and 13.6 instead of
  20.5 KB for MACE-MP-0 medium.
- CUDA calls, MD and relaxations of 131,072 atoms and more need less memory, in the same time. The search only counts
  the neighbours and the engine writes its list itself, in 5 instead of 36 bytes per pair, as calls in tiles already did
  from 1,048,576 atoms. On a B200 the GPU memory of MD with MACE-MPA-0 and 486,680 atoms falls from 12,519 to
  10,795 MiB in tiles and from 24,363 to 23,267 MiB without, in fp32. MD in tiles makes that list once for all steps
  until the next search instead of every second step: 2.56 million atoms take 4% less time per step, and 10 million on
  two B200s 3 to 6% less. Above 262,144 atoms `compute(skin=...)` and the ASE calculator with an automatic skin search
  anew for every call, as they did from 1,048,576. Runs on several GPUs take the list of the search up to 2,097,152
  atoms on a GPU, as before. `TM_COUNTS_GRAPH=0` stores it for all.
- CUDA and HIP reserve less room for growth in their buffers: at most 512 KiB for 2 to 16 MiB and 1/32 above, instead
  of a quarter up to 64 MiB.
- On lists of more than 524,288 edges, CUDA sorts the graph and keeps the ordered spline records of the convolutions in
  the memory of dE/dvec, which is free until the backward pass (`TM_EDGE_SHARE=0` for separate memory). Results are
  unchanged. With the smaller buffers SrTiO3 with 20,000 to 70,000 atoms takes 4 to 6% less memory with MACE-MPA-0 on a
  B200, and a step with a new list takes up to 21% less time (8,640 atoms, fp64).
- MD of 100,000 atoms and more on CUDA needs less memory. It looks at the skin after every step, where it kept the state
  of up to 16 steps before: 22,511 instead of 23,273 MiB for 486,680 atoms with MACE-MPA-0 in fp32 on a B200, in the same
  time. In tiles `skin="auto"` also takes 0.1 instead of 0.5 Å: 9,869 instead of 10,795 MiB for the same cell and 37,189
  instead of 40,985 for 2,560,000 atoms, with steps that take 1 to 1.5% less time. `TM_MD_SYNC=16` and `skin=0.5` restore
  the former ways.
- Cells that are 12 to 18% larger run without tiles on CUDA. Where a call would need tiles otherwise, the spherical
  harmonics stay in memory for one block of atoms at a time, and each pass of a convolution makes them again from the
  edge vectors (`TM_SPH_BLOCKS`). With MACE-MPA-0 and SrTiO3, 4.42 instead of 3.89 million atoms (fp32) and 2.37 instead
  of 2.11 million (fp64) fit on a B200, and 925,965 instead of 787,320 and 486,680 instead of 425,920 on a 40 GB A100.
  Cells just above the old limit take 33 to 45% less time. The choice between tiles and none no longer alternates
  between calls with new neighbour lists near the limit.
- Element pairs whose covalent radii have the same sum to 2⁻⁴⁰ Å share a radial table. Sums that differed by
  rounding had separate tables. The CPU's search for cubic tables starts from the neighbouring segment and takes
  about half the time (`TM_GRID_NEIGHBOUR=0` for the previous search).

- CPU force and stress calls with spline tables evaluate the radial weights
  and their derivatives inside the backward convolution kernels. On one core
  with AVX-512 a call takes 14 to 26% less time for MACE-OFF23 small and
  MACE-MPA-0. Set `TM_CONV_BWD_ROWS=0` for the previous kernels.
- CPU force and stress calls fetch the data of the reverse edges into the
  cache ahead of the backward convolution. With B-spline tables in fp32 a call
  for 5,184 atoms with MACE-OFF23 small takes 7% less time on one core. Results
  are the same bits.
- On AVX-512 processors the CPU many-body products use 64-byte vectors, and
  linear layers whose last block of columns is at most half full (96 channels
  in fp32) no longer compute the empty half. On processors with AVX512-FP16
  the tiled forward convolutions use 64-byte vectors in fp32 as well. Results
  are the same bits. MACE-OFF23 small takes about 13% less time in fp32.

- MACE-MP-0 runs faster in LAMMPS on the CPU: the reader of the pair style leaves out the same dead weights as the
  Python loader. For 320 atoms of SrTiO3, the medium model is 2.1 to 2.5 times as fast in fp32 and 3.1 to 4.3 times in
  fp64, and every printed digit stays the same.

- MACE-MP-0 runs faster on the CPU: the medium model 2.0 to 2.7 times in fp32 and 3.4 to 4.7 times in fp64, the small
  one 1.3 to 1.6 and 1.7 to 3.0 times, and the large one 1.2 to 1.5 times in fp64. The weights of all angular components
  in the last layer of the small and the medium model are below 1e-96. The loader leaves these components out, on
  CUDA now in fp64 as well as in fp32, and node arrays take up to 41% less memory. In fp64 on the CPU it also sets
  other weights of at most 2⁻¹⁵⁰ to zero, whose products were subnormal. The tested MACE-MP-0 energies, forces and
  stresses kept all their bits on the CPU.
  Models with large compensating scales can need even tiny weights. The fp64 loader screens for large
  factors along the graph, including successive edge and radial layers
  and repeated inputs to a contraction. Set `TM_ZERO_PROJECTION=0` to retain the full calculation.

- CUDA `Relaxation` of long lists of small structures builds the result
  objects while the GPU computes, and refills its batches by the step times
  of current GPUs, so it refills more rarely. Structures can share their
  batches with others than before, which can change results in the last
  digits.

- CUDA MD and path-integral runs reuse the memory of earlier runs' step
  graphs. Before, each constant-pressure run left another 70 to 100 MiB in
  PyTorch's cache.

- Runs with `FixSymmetry`, and `find_symmetry`, `symmetrize` and the
  symmetric displacements of phonons, find the operations 5 to 70 times
  faster (17 to 2 ms for 48 atoms of rutile). The atom maps are made in a
  native loop. The operations are unchanged.

- `compute` with a list of structures spends less time per structure on the
  host. The volumes for the stresses, the element indices and the choice of
  the neighbour list are taken for the whole list at once. Results are
  unchanged.

- `TorchSimModel` leaves its neighbour list to the CUDA engine, as the MD
  driver does, and no longer forms a Cartesian shift per edge in every
  call. With `skin="auto"`, periodic batches use the wide list too.

- CUDA batches on SM80 and SM100 leave the neighbours in the skin out of
  the convolutions, as calls with one structure do. Set `TM_SKIN_ROWS=0`
  to read every stored edge.

- CUDA batches on B200 take the kernel schedules that until now only calls
  with one structure did, chosen by the atoms of the whole batch. Set
  `TM_BATCH_SCHEDULES=0` for the previous choice.

- [`skin="auto"`](docs/guide/md.md#neighbour-list-skin) uses the wide
  neighbour list of up to 2 Å for periodic batches in MD, and for every
  model whose calls can leave the skin out. Until now only single
  structures with MP-0 and MPA-0 type models did. MACE-OFF23 is one of the
  models that gain. Runs that leave little GPU memory free keep the usual
  width.

- [Path-integral MD](docs/guide/pimd.md) uses the wide neighbour list of up
  to 2 Å too, where its calls can leave the skin out (`skin="auto"`, the
  default). Other runs keep 1 Å.

- [Relaxations](docs/guide/md.md#neighbour-list-skin) use this wide list
  too. On a B200 batches of water relax up to 1.2 times faster at a fixed
  cell and 1.07 times when the cell relaxes.

- CUDA `Relaxation` takes each step in one kernel also with `FixSymmetry`,
  `FixCartesian`, `FixedPlane`, `FixedLine`, `FixCom`, `Hookean` or
  `ExternalForce`, for structures of at most 8,192 atoms. `FixInternals`,
  fixed bond lengths and atoms with two kinds of constraints keep the tensor
  operations. Results can change in the last digits.

- CUDA `Relaxation` with `FIRE` or `FIRE2` takes each step in one kernel for
  structures of at most 8,192 atoms, as `LBFGS` already does. Results can
  change in the last digits. Set `TM_RELAX_FUSED=0` to compare.

- CUDA `Relaxation` with `LBFGS` also takes each step in one kernel when
  atoms are fixed with `FixAtoms`, as in slabs.

- CUDA `Relaxation` with `LBFGS` and a variable cell (`ExpCell`, the default,
  or `FrechetCell`) and at most 8,192 atoms per structure takes each step in
  one kernel, as fixed cells already do. Results can change in the last
  digits. Set `TM_RELAX_FUSED=0` to compare.

- `Bussi`, `NoseHooverChain`, `CRescale`, `IsotropicMTK`, `MTK` and
  `LangevinPiston` take one loop on the CPU or one CUDA kernel each time they
  act on a step, and so do the force kicks, the drifts and the list check of a
  moving cell on CUDA. Constant-pressure steps run 40 to 100 small tensor
  operations fewer. The noise is the same; results change by rounding.

- Nose-Hoover chains, of `NoseHooverChain` and of the MTK barostats, take one
  loop on the CPU or one CUDA kernel per half step instead of some 200 tensor
  operations.

- The MTK barostats, and `CRescale`, `BerendsenBarostat` and `LangevinPiston`
  with a cell that changes its shape, run in the CUDA step graphs like the
  isotropic barostats. Their 3x3 matrix functions are kernels that no longer
  wait for a solver's status on the host.

- CUDA MD replays its steps with the thermostats `Andersen`, `GJF`,
  `VECLangevin`, `GLE` and `MelchionnaThermostat` too. Trajectories keep
  their bits.

- MD on the CPU spends less time outside the model: the kicks, drifts,
  thermostat noise and per-step checks run as native loops with the same
  trajectories bit for bit. Molecules of 9 to 36 atoms gain 15 to 35 %
  in step time.

- [Relaxations](docs/guide/relax.md) on the CPU spend little time outside
  the model: L-BFGS, FIRE, the exponential cell and the convergence checks
  run as native loops that give the same structures to rounding. An L-BFGS
  step takes a fifth of its former time for ethanol and a third for 24
  atoms of water.

- [Path-integral MD](docs/guide/pimd.md) moves its ring polymers in one
  native loop on the CPU or one CUDA kernel per half step, instead of some
  150 tensor operations per step.

- CUDA MD replays its steps with constraints too, at constant volume and at
  constant pressure: fixed atoms, components, lines and planes, and [fixed bonds](docs/guide/constraints.md#rigid-water-in-md)
  in groups of up to eight. This replaces the option `TM_MD_GRAPH_BONDS=1`.
  Trajectories keep their bits. Constraints of several kinds in one batch are
  replayed when no atom has two of them, and need one pass per projection
  instead of repeated ones.

- `FixSymmetry` averages forces, steps and cells in one native loop on the CPU
  and one kernel on CUDA, where every step sorted the images of all atoms
  before. CUDA MD replays its steps too. `FixCom`, `FixInternals`, `Hookean` and
  `ExternalForce` no longer sort their atoms in every step.

- [Fixed bond lengths](docs/guide/constraints.md#rigid-water-in-md) are
  solved in one native loop on the CPU and one kernel on CUDA instead of some
  1,500 tensor operations per MD step. A step of ethanol with rigid X-H bonds
  takes 0.6 ms on the CPU instead of 3.5. Results can change in the last
  digits. Set `TM_BONDS_FUSED=0` to compare.

- The [three-body term of D3 and D4 on the CPU](docs/guide/dispersion.md#cpu-performance)
  runs 2 to 4 times as fast for crystals and water on nodes with 72 and 96 Xeon
  cores, and it no longer builds a neighbour list. It takes most of the time of
  D4, which runs about twice as fast. Results agree with the previous ones to
  rounding, and the term no longer depends on the number of threads. Set
  `TM_ATM_SIMD=2` for the previous kernel.

- [D3 and D2 dispersion on the CPU](docs/guide/dispersion.md#cpu-performance)
  no longer build neighbour lists. Periodic systems of a few hundred atoms with
  Becke-Johnson damping sum over atom pairs and their periodic images. Larger
  ones, molecules and the other forms of damping sort the atoms into columns,
  where the neighbours of an atom lie next to each other. On two Xeon Platinum
  8568Y+ (96 cores), D3 takes 4.4 instead of 20.2 ms for 5,184 atoms of water, in
  0.2 instead of 1.8 GB, and with zero damping 3.6 instead of 22.5 ms for 2,560
  atoms of SrTiO₃. Energies and forces agree with the lists to rounding. Set
  `TM_D3_LIST=1` and `TM_D3_IMAGES=0` for the lists.

- CUDA models evaluate D3 dispersion with Becke-Johnson damping for a whole
  batch in one set of kernels, without neighbour lists, when no structure has
  more than 2,048 atoms. Before, each structure had its own list and kernels
  and made the host wait for the GPU in every step. Set `TM_D3_IMAGES=0` for
  the previous code.

- [MD can call the model every few steps](docs/guide/md.md#call-the-model-every-few-steps)
  with `MD(model, fast_model=fast, full_every=K)`. `fit_fast_model` fits the
  inexpensive model that is integrated in between to a short ordinary run.
  NVE and NVT at a fixed cell on the CPU and CUDA (#1021).

- [MD can evaluate D4 or the three-body term of D3 every few steps](docs/guide/md.md#evaluate-d4-or-the-three-body-term-every-few-steps):
  with the file of the model itself as `fast_model`, only the dispersion correction enters every `full_every` steps. One
  copy of the model in memory serves all steps.
- A `Committee` whose members have the same D2, D3 or D4 correction evaluates it once instead of once for each member, on
  the CPU and CUDA, in `compute`, MD and relaxations. Results are unchanged.
- `pimd(..., contraction=Contraction(Dispersion(...), beads=...))` evaluates D2, D3 or D4 on fewer beads without a second
  model, on the CPU and CUDA. Passing the base model loaded with that correction now also evaluates the correction alone.
  Before, the contracted beads evaluated the model twice and kept two more neighbour lists and graphs. Results are unchanged.
- [Relaxed-ion scans](docs/guide/scans.md#relax-internal-coordinates)
  batch fixed-cell relaxations before fitting volumes or differentiating
  stress. The equilibrated volume series can feed a phonon calculation.
  [Surface grids](docs/guide/scans.md#relax-the-height-at-each-site)
  can relax heights while holding the in-plane sampling points fixed.

- [Adaptive bands](docs/guide/neb.md#grow-a-path-with-autoneb) share a
  minimum-image distance bound across insertions. Tilting a nonperiodic
  cell vector no longer affects slab or wire interpolation. Resume from
  a trusted file with `run(resume=path)` to reuse the saved physical forces
  and energies.

- [Minima hopping](docs/guide/hopping.md#minima-hopping) computes pair
  distances in tiles for periodic structures. Only periodic lattice
  vectors affect the comparison between minima.

- [Adsorption and fault grids](docs/guide/scans.md#surface-energies-and-translations)
  can share energies across verified surface symmetries and shorter
  translation periods with `symmetry=True`.

- [Harmonic transition-state rates](docs/guide/thermochemistry.md#from-a-saddle-to-a-hopping-rate)
  use one minimum and one saddle spectrum. They report classical and
  quantised-oscillator estimates in log space and check the unstable mode count.

- [AutoNEB checkpoints](docs/guide/neb.md#continue-after-a-completed-window)
  save a band's ordered images, constraints and spring constants together.
  Restarts validate the model and settings before continuing.

- [Hopping checkpoints](docs/guide/hopping.md#continue-in-a-new-process)
  persist each walker's random stream position, minima and last quench
  forces, checking model and driver settings before reuse.

- [Elastic constants](docs/guide/scans.md#stress-response) can use
  `symmetry=True` to identify equivalent signed strains. Cubic cells
  aligned with the Cartesian axes can use three stress evaluations.

- [Trajectory evaluation](docs/guide/scans.md#re-evaluate-a-trajectory)
  can stream a batch at a time with `iter_frame_batches` to bound memory
  for both input structures and predicted forces.

- [Volume, elasticity and surface scans](docs/guide/scans.md) recognise
  exact periodic repeats on local FP64 CPU models, evaluate the basis
  and return results for the original cell. Rigid grids verify that the
  moving selection repeats with the basis.

- [Readout fits](docs/guide/training.md#fit-the-readouts-in-one-solve)
  reuse the composition decomposition across penalties. Score a whole path
  on compressed validation rows and export directly from the accumulator.
  Use `RidgeAccumulator.fit_offsets()` for a training-only energy calibration
  with frozen readouts (#804).
- [Quasiharmonic volume fits](docs/guide/thermochemistry.md#thermal-expansion-from-a-volume-series)
  share a single volume fit across a temperature and pressure grid and
  return thermal expansion and both heat capacities. Static and thermal
  pressure sweeps minimise with the exact PV term.

- [Grouped displacement checks](docs/guide/vibrations.md#check-the-grouping-on-a-new-crystal)
  bound the change in signed squared mode energies between two phonon
  or vibration results and flag modes whose intervals include zero.
  Up to eight positive weight updates tighten the bound. Use
  `mode_error_bound(reference, iterations=0)` for the original row sum.
  Comparisons also cover averaged minimum images when both calculations
  use them.
  CPU grouping now also covers MP-0b2-small and OFF23-small (#1269).
  `bound.instability_counts(energies, threshold)` bounds the number
  of unstable modes at each wave vector from one set of energies.
- [Projected phonon DOS](docs/guide/vibrations.md#project-the-density-of-states)
  shares each eigensolve across atom groups and opposite wave vectors,
  including on ASE 3.23. Total and projected densities use the regular
  mesh method by default. Use `method="ase"` for ASE's eigenvectors.

- `symmetry=True` evaluates everything for a custom potential if the atoms
  carry vectors, such as magnetic moments. Elastic constants, grid scans,
  phonons and vibrations ignored their direction. TurboMACE models read no
  vectors on the atoms and were not affected.

- [Phonon meshes](docs/guide/thermochemistry.md#crystal-thermodynamics)
  share spectra between opposite wave vectors. Shifted FFTs accumulate
  repeated sites in batches. Direct sums reuse phase factors on each
  axis and evaluate matrix products in bounded panels.

- [Crystal thermochemistry](docs/guide/thermochemistry.md#crystal-thermodynamics)
  integrates raw phonon modes, weighted q-point meshes or a sampled DOS.
  It reports extensive results per input cell or per formula unit.

- Barostats read the virial of [fixed bonds and internal
  coordinates](docs/guide/constraints.md) at the periodic images that the
  constraints hold. The pressure was wrong for bonds longer than half the
  distance between two faces of the cell. Barostats that scale molecules
  (`molecular=True` and `MonteCarloBarostat`) also keep molecules that cross
  the cell boundary, as in a wrapped water box. Those runs used to blow up.

- [Ideal-gas thermochemistry](docs/guide/thermochemistry.md#an-isolated-molecule)
  projects free molecular motion from the Hessian and computes Gibbs
  energies on temperature and pressure grids.

- [Harmonic thermochemistry](docs/guide/thermochemistry.md) computes
  zero-point, internal and Helmholtz energies, entropy and heat capacity
  from one spectrum over a grid of temperatures, including 0 K.
  Dense sweeps reuse storage for oscillator terms and evaluate repeated
  temperatures once.

- [Minima hopping](docs/guide/hopping.md#minima-hopping) groups NVE escapes
  and quenches. It tracks distinct minima and adjusts the launch temperature
  and energy window for each walker. CPU TurboMACE reuses the last quench
  force and ends each escape at the first confirming sample.

- [Basin hopping](docs/guide/hopping.md) batches local relaxations across
  independent walkers. Keep each best structure and resume individual walks
  with their own random streams and optional adaptive displacements.

- [Minimum-mode following](docs/guide/dimer.md#search-a-larger-subspace)
  explores a short Krylov basis with optional seeded recovery from a
  positive mode perpendicular to an instability.

- [Constraints and restraints](docs/guide/constraints.md) find the nearest
  periodic image in skewed cells, such as a primitive rhombohedral cell
  repeated in two directions, and in slabs with a tilted open vector. They
  could hold or pull an atom towards a more distant image.

- [Dimer searches](docs/guide/dimer.md) start from one minimum, batch
  independent probes and measure the final negative mode with both ends.
  Both saddle solvers can restart from disk with their translation history
  and skip completed searches.

- [AutoNEB](docs/guide/neb.md#grow-a-path-with-autoneb) grows a path in memory,
  reuses unchanged image results and tests convergence on the final full band.
  A callback can save the path and spring constants between windows.

- [FourierD3](docs/guide/dispersion.md#fourierd3-for-periodic-cells) adds
  mesh points along cell vectors that the default mesh left more than 0.8 Å
  between points. This changes default energies, forces and stresses in long
  cells, such as slabs with vacuum and stacked layers. Compact cells keep
  their mesh. `MD`, `Relaxation` and LAMMPS runs keep the mesh of their first
  cell as the cell changes, so the energy has no jumps.

- [Static scans](docs/guide/scans.md) evaluate trajectories, fit equations
  of state, measure elastic tensors and scan surface energies, adsorption
  sites and stacking faults in bounded batches.

- `FourierD3.compute` with the default `backend="torch"` no longer corrupts
  memory on the CPU for some mesh sizes, such as 13 × 13 × 201. Models use
  the native backend and were not affected.

- `TurboMACECalculator(model, energy_only=True)` skips derivatives in ASE
  energy scans. Forces and stress remain available on request.

- Preconditioned relaxation on accelerators solves small batches with a
  sparse LU on the CPU: up to 2,048 atoms, with no structure above 1,024.
  On a B200, copper cells relaxed 1.4 to 5.3 times faster. Larger batches
  keep conjugate gradients, and `Exp(solver="cg")` restores them for all
  (#1250).

- [`NEB.run_fire`](docs/guide/neb.md#run-fire-without-observers) and
  [`NEB.run_anderson`](docs/guide/neb.md#choose-an-optimiser) share one
  projection across repeated force reads until positions change. On
  [DyNEB](docs/guide/neb.md#dynamic-relaxation) they also reuse the start
  of the ordered sweep and avoid rescanning the band for each accepted
  move. Unobserved FIRE windows in AutoNEB share projections too.

- `FourierD3` raises `ValueError` when explicit `a1` and `a2` give a damping
  radius that is not positive. It used to return a wrong energy. All named
  functionals have positive radii.

- `turbomace.neb.Anderson` uses recent changes in coupled forces to reduce
  the number of model evaluations on NEB and DyNEB paths. The optional
  `spring_step` preconditions the tangent forces for unevenly spaced images.
  See [choosing an optimiser](docs/guide/neb.md#choose-an-optimiser).

- `turbomace.neb` batches changed images for ASE elastic bands.
  `NEB` shares periodic segments and improved tangents. `DyNEB` can
  evaluate proposed moves together while preserving ordered decisions.
  A positive CPU `skin` enables batched neighbour list reuse. See the
  [copper vacancy example](docs/guide/neb.md).

- Distributed compact L-BFGS now sums its history products once per step.
  Ranks with different local atom counts can safely cross the in-place
  memory threshold independently, including when rank zero owns the cell
  rows (#1246).

- CUDA host spline layout comparisons now separate profiling from timing, check deterministic results and device allocations in each process, and report a 3% timing comparison with an unchanged fp64 control (#972).

- Variable-cell relaxation computes all nine log-strain gradient entries
  with one adjoint block exponential per system. The basis calculation
  remains available for individual directions. The operation order changes
  at floating-point precision (#1248).

- Compare the current SM100 NVT schedule with explicit 0.64 Å and 1 Å
  choices in `bench.md_schedule`. Record the actual skin and check both
  trajectory pairs in every round (#1025).

- L-BFGS line searches on CPU and distributed ranks skip the two loops
  when the entire batch keeps its current lines. Preconditioned L-BFGS
  also skips unused graph solves on probes and ordinary Armijo retries.
  In a mixed batch only systems needing a new direction determine the
  conjugate gradient iteration count. Each trial still evaluates energy
  and forces (#1249, #1250).

- Compare cubic-only and automatic interpolation at the default CUDA budget
  using the original alloy fixtures on the same device. Linux CUDA workers
  now record host load and pinning. Use `select --verify-selection` to check
  all four profiled choices against CPU fp64 exact, including forces and
  stress (#970).

- Try `TM_FIRE_PACKED=1` for standard distributed FIRE. It combines power,
  mixing and strain-scaled step limits in one sum in ordinary cases and
  falls back to direct measurements for sensitive inputs. An upper bound
  avoids a second sum when cancellation cannot affect clipping (#1247).

- Add a gated HIPRTC reverse-edge backward experiment for reciprocal host
  graphs. Compare `bench.hip --conv separate` and `--conv reverse` with
  matched partitions and verified dispatch. The default keeps a separate
  sender pass (#247).

- Compare batched i-PI socket requests and native PIMD on a shared CUDA
  pool. Report batch sizes, end-to-end costs and projected GPU-hours for
  a target kinetic-energy standard error (#67).

- PIMD checks the number of systems and atoms in every model response.
  A single returned energy, strain matrix or dipole could otherwise be
  copied to multiple beads or walkers (#1218).

- Add an opt-in, byte-limited HIPRTC spline lookup cache shared by the
  convolution forward and receiver passes. Compare it with direct lookup
  using `bench.hip --conv locations --radials spline` and verify the number
  of fills, reuses and bytes held (#238).

- Compare HIP energy, ZBL, force and virial reduction schedules in
  eager and replayed inference. Count the selected kernel launches and
  verify the requested path before comparing timings (#227, #241).
  Collect Linux host affinity and CPU load on HIP runs so the documented
  `--require-controlled` gate can evaluate the host conditions (#203).
  Add `--require-idle-samples` to check Linux amdgpu activity around
  HIP timings and event profiles on the selected PCI device (#203).

- Retain the latest HIP stream after a partial submission fails to drain.
  Retry transient cleanup failures before releasing host arrays, halo rows
  and completion events (#201).

- Isolate HIP allocation-pressure qualification in a child process. Record
  aborted workers and uncertain cleanup. Require engine lifetime checks
  across wave boundaries and support `--expected-wave-size` in the device
  validator (#199, #201, #206).
  Use `scripts/hip/validate.py --require` to reject missing or skipped cases
  in requested suites. The MI210 job requires the resident and simulation
  suites on ROCm PyTorch (#201, #209, #269).

- Check the selected AMD device against a compiled HIP kernel before loading
  an engine or a GPU dispersion context. Verify CPU import isolation and both
  LAMMPS libraries from a fresh Linux wheel installation (#204).
  Check each linked AMD image against its target and record the host symbol
  versions in the HIP wheel artifact (#204, #205). Keep the builder's
  runtime search paths out of the image probes and check the shared
  libraries with `inspect_hip_wheel.py --system-libraries`. Compare the
  installed files with the selected wheel before testing (`check_hip_wheel.py --wheel`).

- Add optional AMD small-row linear kernels and a benchmark comparing their timing and dispatch with hipBLAS. The separate HIP event profile now records GEMM shapes and bias launches (#212, #223).

- Add opt-in HIPRTC convolution and per-edge gradient storage with a memory limit. Compare generic, generated, partitioned and buffered paths with `bench.hip --conv`. AMD execution and performance qualification are pending. (#224, #225, #237, #240)

- Report graph and view capacities for exact radial weights and derivatives
  on CUDA and HIP. Estimate HIP buffer sizes on CPU and compare matched
  exact and cubic calls with separate final-layer timings (#248).

- Add opt-in HIPRTC symmetric contractions with bounded DFS partitions, optional two-node coefficient reuse and checks for the kernels actually used during a benchmark. AMD device qualification is pending (#226, #239).

- Add explicit `device hip` selection to the native LAMMPS and KOKKOS pair styles, with host-staged MPI, per-rank profiles and a separate ROCm library. Hardware qualification remains open (#254, #261).

- Add opt-in HIP D3(BJ), ATM and D4 inference for host arrays and resident ROCm tensors, with per-system caches and a separate charge solver profile (#259, #264).

- Add opt-in HIP counts-only graphs and tile regeneration for resident inference and drivers. Include a stored-graph comparison and memory benchmark (#258).

- Collect domain profiles on rank zero and flag missing or repeated ranks
  with `turbomace bench domain --rank-summary`. Keep full precision when
  logging small energy differences (#120).

- Check all logged energies and summarise strong and weak GPU scaling
  with `turbomace bench domain --scaling`. Domain benchmarks now record
  the slowest rank, allocator peaks, process RSS, transport, model and
  build. Compare NCCL with host-staged Gloo using `--backend` (#120).

- Route distributed MD and relaxation through opt-in HIP domains. Add checks for cross-grid restart, constraint handling, pressure, convergence and per-rank scaling (#265, #266).

- Add experimental short-range ROCm domain evaluation with bounded, host-staged Gloo exchange, collective setup checks and a fixed-size scaling benchmark. AMD device qualification remains open (#260).

- Return correctly shaped arrays for empty structure batches on CPU,
  CUDA, Metal and HIP. Keep one empty structure distinct from zero systems
  in both neighbour graph formats (#1146).

- Expose ordered HIP halo exchange on prepared graphs with owned receiver
  rows and bounded column chunks. Validate peer indices and device spans,
  suppress ghost energies, and compare folded forces with a periodic
  reference in `bench.hip_halo` (#252).

- Add experimental fused ROCm MD kernels for velocity Verlet, pre-drawn
  Langevin noise, centre-of-mass removal, snapshot and skin checks, and
  single-system NVE controls. Enable with `TM_HIP_MD_FUSED=1` and verify
  replay with `bench.hip_simulation --require-fused` (#263).

- Add experimental ROCm integrator replay with `TM_HIP_MD_GRAPH=1` and
  `TM_MD_SYNC` above one. Honour the snapshot limit after eager steps,
  restore component and generator state on fallback, and preserve the
  retained forces when an NPT batch needs to split on retry (#262).

- Run the shared path-integral sampler on a single ROCm device with
  `TM_HIP_PIMD=1`. Add resident bead, microbatch, restart and socket checks
  for AMD qualification (#269).

- Add opt-in batched MD and relaxation on one ROCm device with
  `TM_HIP_SIMULATION=1`. Use device neighbour lists and tensor integration,
  and fence the HIP stream before retrying an allocation (#256, #257).

- Add a benchmark-only HIP neighbour-list prefetch trial for MD and
  relaxation. Compare on-demand rebuilds with serial and second-stream
  searches, including rejected lists and retained memory (#268).

- Add experimental ROCm torch-sim forward evaluation with compact device image lists, live feature updates and skin reuse. Set `TM_HIP_TORCHSIM=1` to opt in (#255).

- Add experimental ROCm tensor neighbour search and an explicit HIP backend for ASE skin lists. The host list remains the ASE default on AMD (#253).

- Enable experimental stable hipCUB graph construction from explicit edge arrays with an opt-in minimum edge count. Add a host array oracle, workspace metrics and a benchmark that verifies timed rebuild counts (#250).

- Add a matched resident benchmark for CUDA and ROCm PyTorch with reusable outputs, explicit synchronization and separate native and Torch memory measurements. Pair reports from the same source and model without applying a cross-device regression threshold (#216). Measure staged and direct HIP replay with verified timed dispatch counts and matched staging bytes (#249).

- Allow experimental HIP graph replay to use stable resident input and output buffers with `engine.static_io=True`. Report direct replays and staging bytes in `memory_report()` (#249).

- Count CUDA sender dispatches, overflow retries and graph reuse in the
  engine memory report. Add `turbomace bench cuda-sender` to check fp32
  accuracy and compare wall time and peak memory against rows and float
  atomics on the same device (#1062).

- Add opt-in fixed-point sender sums for deterministic fp32 CUDA inference (`TM_DETERMINISTIC=1 TM_CONV_FIXED=1`). Out-of-range contributions trigger a retry with per-edge rows. The default stays unchanged pending device measurements (#1062).

- Add an experimental SM75 CUDA source build with cuBLAS linear maps, shared-memory checks and device diagnostics. Linux wheels still require SM80 or newer (#981).

- Verify incremental CUDA spline tables against rebuilds and fresh engines with `cuda-spline-tables grow --verify-growth`. Match VRAM samples to the selected device by UUID and separate profiled checks from paired timings (#971).
- Restore the previous parallel fp32 spline layout conversion as a CUDA host benchmark control, `TM_TABLE_DIRECT=0`. Report layout and upload times separately under `TM_PROFILE=1` (#972).

- Add opt-in HIP host storage for tile intermediates, with progressive pinning and byte counters for pageable transfers (#242).

- Allow tiled HIP layers to cache inputs in mapped host memory with optional prefetch. `host_offload` defaults to off pending hardware tests (#229).

- Refresh automatic HIP tile plans when memory pressure changes. External reservations and conservative tile regrowth are opt-in (#244).

- Size GPU receiver tiles and pinned input caches from the latest topology, also when two unversioned graphs have the same atom and edge counts (#229, #232).

- Expose experimental HIP tile geometry, per-system virial sums, narrow-value retention and input recomputation. The existing defaults remain in effect (#231, #232, #243, #245).

- Add opt-in HIP convolution sender slabs for wave32 and wave64, receiver chunks and sender-list memory counters (#211, #221). Both need hardware qualification.

- Rebuild receiver-chunk sender lists with their GPU graph, including repeated calls with an unversioned graph and different edges (#221).

- Add experimental MACE-POLAR kernels for HIP behind `TM_HIP_POLAR=1`. The AMD qualification
  runner accepts `--polar-model` to require trained and synthetic checks in both precisions.
  Hardware qualification is pending (#555).

- Refresh periodic shifts in Gaudi tensor calls when a receiver or its system changes.
  Inference tensors now use the value check without reading PyTorch version counters (#190).

- Add an experimental `turbomace.gaudi.GaudiPolarModel` for single-card parity checks.
  The local network runs on the card and a float64 PyTorch readout on the host contributes
  electrostatic energies, charges, dipoles and derivatives. Gaudi2 validation is pending (#190).

- Add experimental Gaudi2 HCCL feature exchange to `DomainSystem`. Both the build flag
  and the per-system transport are opt-in. The default exchange still uses Gloo. The
  comparison checks ownership, outputs and exchange counts on each rank. It retains
  paired timings and buffer sizes and flags inconclusive comparisons (#433, #1229).
  The fixture command once again builds the synthetic residual case and stages the
  supplied MP-0 program beside the reference files. Check transferred files with
  `turbomace bench gaudi-fixtures --verify`. Single-card benchmarks check all
  requested outputs on every call and return nonzero on failure (#1230, #150).

- Evaluate the final MD energy, forces and stress at the returned geometry after
  `CRescale` or `BerendsenBarostat` changes the cell. Keep the integration log
  unchanged on one device and across domains (#1126).

- Opt into Gaudi2 device integration through `MD.run` with `model.resident_md = True`.
  Reuse displacement, velocity and force downloads in MD and FIRE, fix Bussi rescaling for
  a one-structure list and preserve centre-of-mass handling on restart (#168).

- Pass each walker's external field to MACEField in PIMD, record the
  total dipole and check fields on restart and exchange (#1175).
  Require tunnelling operations to preserve external fields and
  per-atom model inputs (#1089).
- Resume `pimd_splitting` from `run_dir` for fixed-frame and rotationally projected rings.
  `checkpoint_interval` saves intermediate states and the ammonia example accepts `--rings-only` (#1089).
- Project both molecular partition functions onto J = 0 in `pimd_splitting(..., project_rotation=True)` and report per-walker acceptance (#1089).

- Evaluate independent fixed-site chains together with
  `SurrogateSwapMonteCarlo.run_many`. Skip model calls for unchanged
  endpoints and keep observations independent of later updates (#794).

- Compare ridge, projected losses and channel optimizers with
  `turbomace bench materials-transfer` on user-supplied periodic structures
  (#803, #805, #806).

- Calibrate the RMS of each Muon matrix update with `normalize_rms=True` (#806).

- Add `ChannelSOAP` for eager training with separate channel and element
  covariances. Save the moving bases and optimizer moments on resume
  with `hybrid_optimizer(..., matrix_optimizer="soap")` (#806).

- Select compact element rows correctly in `hybrid_optimizer`. Keep
  scalar and vector weights with Adam when trying additional roles
  and allow a matrix size limit with `max_matrix_dim` (#806).

- `readout_features(..., seed_block=...)` works on repeated CUDA calls. PyTorch
  replaced the backward of the scripted spherical harmonics with a fused kernel
  after a few calls, and that kernel could not take a block of seeds. Blocks now
  use the unscripted harmonics (#1314).

- Batch readout derivative seeds with `readout_features(..., seed_block=...)`
  for weights, mixed-size coordinates and stress. Measure both directions
  with `orientation="timed"` and optionally record the derivative block
  with `capture=True` on CUDA (#804).

- Record every derivative sweep on the selected CUDA device. Release
  readout feature blocks during `readout-stream --stream-only` and
  compare time to a shared validation error with `--target-score` (#804).

- Bound memory accounting for shared CUDA graph pools when training
  cycles through more shapes than fit in `GraphedSteps` (#802).

- Keep normal-mode coordinates, momenta and endpoint forces between
  PIMD evaluations with `mode_state=True`. Save the mode state for exact
  continuation of the integration. Combine adjacent local PILE half-steps
  in OBABO with `combine_thermostat=True` for sparse output (#1071).

- Profile CUDA PIMD half-step recording and replay separately from
  speculative chunk retries. Compare bead coordinates, persistent modes
  and joined local PILE updates with `turbomace bench pimd --schedule`
  (#1071, #67).

- Share the bead force calculations of a ring or exchange group across
  CUDA devices with `MultiGPU.pimd(..., split_beads=True)`. Keep a
  single checkpoint and exchange history on the first device (#1070).
  Check every timed repeat against the single-device run, report final
  bead and sampled energy errors, and verify the exchange attempts (#67).

- Fit a short-range conservative pair potential to saved liquid forces
  and their changes, and check residual spectra and CPU costs with
  `turbomace bench liquid-mts`. Use `--assess` to check the saved NVE
  sweeps at shared sample times on every independent start. Accumulate
  only active spline weights during fitting and skip spline integrals
  for inner kicks and force timings (#1021).

- Check harmonic force derivatives across diamond cell sizes on CPU.
  Add experimental CUDA trials for other local potentials to
  `bench.quartic_validation`. Keep the public `QuarticNVE` checks (#1021).

- Check overlap, independent free-energy profiles and sampling rates for
  two molecular bonds with `turbomace bench umbrella-md --molecule` (#1026).

- Reduce the number of displacement groups on periodic chains and repeated
  cells by testing interleaved site orders with the same support checks (#1060).

- Compare PLUMED contexts, sparse output and checkpoint costs across MD and
  PIMD in the bench CLI, with optional separate profiles and traces (#851).

- Preserve the spline table budget on contracted beads. Check it for
  both potentials on PIMD restart. Include any custom model's
  `checkpoint_fingerprint()` in the identity and verify available
  endpoint values in older checkpoints (#1186).

- Check the sampled model, dispersion, walker inputs and trajectory
  arrays before exporting centroid forces or labelling individual
  beads for force matching (#1191).

- Check native MD and PIMD bias histories for repeated deposits and verify the
  energy of the committed bias on restart (#735).

- `AdaptiveQTB(group_by="element")` optionally pools spectra before adapting, separately for each system and atomic number (#532).
  Match the energy and structure samples in the liquid QTB benchmark.
  Compare both feedback options with shared PIMD references and report
  changes in kinetic energy and hydrogen neighbours across saved frames.

- `harmonic_replica_force` uses a reference Hessian to reduce single-bead force noise in coupled vibrational modes (#534).

- Check a fitted Te-PIGS correction on independent centroid trajectories.
  Report per-element force errors and the resolution of the example
  spectra (#534).

- Compare centroid and single-bead label noise over independent Trotter
  snapshots with `turbomace bench conditional-force`. Use separate chains for
  fitting and measuring, with an optional repeat at fixed targets (#534).

- `pimd.coarse_graining.conditional_paths` samples paths at a fixed centroid or bead to measure mean-force noise on molecules (#534).

- Compare exact and OneShift gradients in held-out rMD17 fits, with
  matched seeds, rates and update budgets (#806, #1073). Add a paired
  force-only CUDA replay benchmark and a CPU check of its input sizes.
- Allow `GraphedStep` and `GraphedSteps` to record both passes of `OneShift`, sharing the scale and outlier count across shapes (#1073).

- Preserve reciprocal lattice periodicity when forming Bloch phases.
  Accept shared rectangular directions when `nq == 3*n` and allow
  derivative evaluation inside inference and no-grad contexts (#783).
- Batch complex Bloch Hessian products on one primitive-cell force graph with `method="tangent"`. The three-copy reference now uses one product per complex direction (#783).

- Fix incomplete Bloch force constants when the number of wave vectors equals three times the primitive cell atom count (#783).

- Estimate two-well tunnelling splittings with `pimd_splitting`, mixed closing springs and independent replicas per quadrature point (#1089).

- Add `GrandCanonicalMonteCarlo` for rigid guests in fixed periodic hosts with optional corrected blocks of cheap trials (#1102).

- `SurrogateSwapMonteCarlo.run(region_radius=...)` accepts independent regions in one evaluation, with optional CPU message updates and whole-cell mixing (#1099, #1059).
  Compare one-pair and fitted regional blocks with `bench surrogate-swap --region-radii`.
  The optional `region_gap` allows closer proposals by joining overlapping model reaches for one correction.
  Add `--region-gaps 0 14 17` to compare them with separated regions.
  Use `--max-rhat` to withhold rates when independent chains disagree (#794).

- Add virial-guided Monte Carlo cell moves with `aimed=True`. Learn the
  stiffness during equilibration and reuse forces on accepted trials (#1100).

- Sample the six strains of a solid with `MonteCarloBarostat(anisotropic=True)`.
  `adapt_moves` limits adaptation to the specified number of trials (#1100).

- Solve small connected sets of fixed bonds together for SHAKE and RATTLE.
  Long chains and unsuccessful solves keep the iterative sweep path (#1085).
  Compare the solvers with `turbomace bench bond-md`.

- Add `turbomace.md.stiffness_masses` for classical sampling of solids. Report the
  estimated harmonic Verlet limits before and after redistributing mass by
  element stiffness (#1101).

- Keep classical crystal trajectories on request and check labelled
  displacements against periodic site assignments in both integration
  stages with `HarmonicCrystal.site_distances` (#535).

- Use the same sampling grid for the classical and quantum parts of crystal
  free energies. Keep off-grid final steps in the log only. Reject PIGLET
  before recording the run configuration for either crystal driver (#535).

- Add `sscha(..., average=True)` for opposite displacements, averaging late trial
  crystals and estimating energy and stress from the pooled populations. The default
  retains sample reuse and existing checkpoints (#1090).

- Speed up polar phonon bands and densities of states by balancing the Ewald sum in the
  dielectric metric and reusing image blocks across wavevectors (#1086).

- Estimate umbrella profile errors from the fitted weights by default. For the previous
  bootstrap calculation, pass `n_bootstrap=100`. Include the last histogram edge in MBAR
  and compute WHAM overlap on its fitted bins (#1087).

- WHAM uses counted MBAR Newton updates. `mbar` accepts fractional column counts and warns
  when the solver stops before convergence. WHAM now accounts for uneven bin widths (#1087).

- Check independent PLUMED walker paths, PRINT clocks and METAD deposits
  before timing. Report the MD and PIMD distance restraint conventions
  and provide `plumed-walkers --check-only` (#851).

- Compare shared PLUMED OPES histories across MPI restarts with the model
  check enabled. Report paired checkpoint timings separately from time in
  the individual agreement checks (#1026).

- Coordinate PLUMED GREX setup failures before collective initialisation and test
  four-rank exchange restarts across an attempted swap (#856).

- Track heat and effective energy for isotropic and anisotropic Langevin pistons, including
  molecular scaling. The timestep estimator accepts NpT logs with tracking on both G-JF
  and the piston (#1098).

- `timestep_error` estimates first-order shifts and block errors from heat-inclusive
  MD and PIMD logs, including user-supplied observables (#1084).

- `track_heat=True` adds the energy removed by Langevin, Bussi, Andersen, G-JF and VEC
  Langevin to the logged conserved energy. The default logs are unchanged (#1084).

- Stop Langevin spectrum deconvolution at a supplied noise norm and avoid forming the dense
  normal matrix (#1082).

- `QTB` and `AdaptiveQTB` smooth the cutoff and window the noise filter by default. Trajectories
  change for the same seed. Set `smooth=False` to continue an older trajectory. Short segments
  now trigger a warning with a suggested length (#1081).

- All four variable-cell filters accept `cell_factor="sqrt"` for a scale of 2√N, with the usual
  per-atom convergence threshold. `max_strain` limits cell steps independently of the atomic
  scale. Existing defaults are unchanged (#1096).

- `ridge_path` now reports optional leave-one-structure-out or grouped energy, force and stress
  residuals from the same SVD as the full fits (#1097).

- Keep MACE-POLAR field coefficients in double precision in the reference
  executor when PyTorch defaults to float32. Add a precision check for
  compressed cells and document fp32 force and stress errors (#1119).
  Include fp64 controls and reject a spline check when the engine falls back
  to exact evaluation. Report each radial method and coefficient size on
  CPU, CUDA and HIP alongside the existing Metal diagnostics. Isolate
  rounding of hydrogen and oxygen lookup rows in the fp64 CPU control.

- Measure open-boundary rotation errors with `turbomace bench polar --open-limit`.
  The CPU reference study compares both dipole displacements with their analytic
  limits and leaves released model evaluation unchanged (#386).
- Document the height dependence of polar slab energies and how to compare slabs at a common
  origin. The trained-model tests check the effect against mace-torch and the
  centred force convention in batches of different slab sizes (#1079).

- `FixSymmetry` checks that the operations form a group, matches unwrapped atoms in fractional
  coordinates and uses one fitted cell for all rotations. This keeps the projector and its
  count of free coordinates consistent near the symmetry tolerance (#1078).

- Align water sweep energies and TI estimates with saved trajectory frames.
  Compare Eco sampling costs from independent starting boxes with paired
  uncertainty, reference, drift and timing checks (#373).

- With `reweight="ti"`, `PIMDResult.mean("energy")` now uses the same centroid-virial correction as
  `kinetic_cv`. The PIMD guide gives starting bead counts and a reweighting check (#1093).

- PIMD uses a second autocorrelation window to avoid underestimating the errors of slowly damped
  vibrations. Reported errors and resampling blocks can grow, including for isotope windows (#1103).

- `kinetic_isotope_effect` corrects the bootstrap errors for small replica counts. With one replica these
  errors are now `NaN`. The isotope ratios and free energies are unchanged (#1091).

- Reduce CPU work and peak memory during export by probing independent
  components of standard e3nn linear layers together. Existing `.tmace` files
  and inference are unchanged (#202).

- The `export` and `test` extras select PyTorch 2.3 through 2.15. The exporter explains how to convert a
  checkpoint if PyTorch lacks `torch.jit.load`. Loading a `.tmace` file is unchanged (#1088).

- `Vibrations(..., symmetry=True)` can now use crystal symmetry to compute a full Cartesian Hessian.
  A four-point stencil on the two benzene cells took 73 force evaluations each, down from 577 and 289.
  Subsets, constraints and partial periodicity keep the usual plan (#1061, #535).

- `Vibrations(..., symmetry=True)` also recognises point symmetry in isolated molecules.
  The four-point methane Hessian can use seven force evaluations including equilibrium.
  An external field or the open-boundary PolarMACE model disables this reduction (#1061).

- `Phonons(..., symmetry=True)` evaluates only the displacements that crystal symmetry does not relate and rebuilds
  the forces of the others: 1 of 12 for diamond silicon, 4 of 30 for cubic SrTiO3. On four CPU cores 4 × 4 × 4
  supercells took 3.5 to 7 times less time. `symprec` sets the tolerance, checkpoints serve runs with and without it,
  and `stats.rebuilt` counts the rebuilt displacements. Try it with `turbomace bench phonon-displacements` (#1061).

- `coloring_hops=2` or `3` lets `coloring=True` of `Phonons` and `Vibrations` group more atoms by dropping the
  couplings beyond that many message-passing hops. The force constants become approximate, and
  `result.coloring_error` estimates by how much. Two hops halved the time of exact groups in a 364-atom albite cell.
  Exact groups stay the default and now need up to 8% fewer evaluations (#1060).

- `turbomace.cv.Steinhardt` evaluates only the pairs inside its cutoff on the CPU. Q6 over all 500 atoms of a copper
  cell takes about 15 ms instead of 245 ms in fp32 on four cores, less than the 45 ms of MACE-MP-0b2 small. Values are
  equal to rounding, and CUDA is unchanged (#963).
  `turbomace bench collective-variables --steinhardt` now isolates each
  comparison in a fresh process and reports peak RSS, CUDA memory and
  timing samples for the resident model and order parameter.

- `SwapMonteCarlo.run(local=True)` on the CPU stores each layer's message sums and evaluates only the messages a swap
  changes, so its cost no longer depends on the cell. On four cores a swap in CuNi with MACE-MPA-0 medium (fp64) takes
  about 35 ms, against 340 ms with patches and 3 s with full evaluations at 42,592 atoms. It pays from about 500 atoms
  instead of 10,000. The cache takes about 43 kB per atom in fp64. `local="patch"` keeps the previous method, which
  CUDA still uses (#1059).

- `turbomace.bloch.gamma_limit` gives a polar insulator's phonon energies as q approaches Gamma along a direction,
  from the primitive cell alone. It takes the same Born charges and dielectric tensor as `PhononResult.gamma_limit`
  (#783).

- `find_symmetry` and `FixSymmetry` take much less time on large cells without symmetry: 0.04 to 0.14 s instead of
  10 to 26 s at 200 atoms, with the same operations (#1061).

- `PlumedReplicas` (#856):
  - Ranks can share a `METAD` history as well as an OPES one, with coordinated restarts from the hills.
  - `run(..., exchange=ReplicaExchange(interval))` exchanges paths between neighbouring ranks that each have
    their own fixed restraints. The windows follow the same trajectories as in one `pimd` call, and any PLUMED
    kernel works.
  - If a shared file grew after the checkpoint, the error names the size to cut it back to.

- The configuration reference has a table of what `MD.run`, `pimd` and `PlumedReplicas` support with PLUMED.
  `turbomace bench plumed-md` can also time constant pressure, a long hill history and an input that reads `ENERGY`
  (#851).

- `turbomace.bloch`, `turbomace.training` and `turbomace.readout_fit` work without
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. With e3nn 0.4 and PyTorch 2.6 or later they raised an `UnpicklingError`.

- `turbomace.training.OneShift` estimates the weight gradient of an energy, force and stress loss from two first-order
  passes instead of a graph through the forces. On four CPU cores it was 1.0 to 1.4 times as fast and kept 32 to 46%
  less memory. Its random error averages out over the steps. `turbomace bench training-changing --ways projected
  one-shift` compares it with exact gradients on a GPU (#1073).

- Bound the search for oxygen positions in the PIMD water examples.
  Retry blocked configurations and report incomplete equilibration (#1173).

- Compare PILE and PIGLET timesteps within each thermostat fit using `python -m bench.pimd water`.
  Save completed cases and matched water-box observations, including a separate molecular motion check
  for heavier hydrogen sampling masses. The D3 benchmark can use a fixed contraction as its reference.
  On resume, preserve the prepared structure’s constraints and model inputs.
  (#1066, #1067, #1068, #1069, #1201)

- `turbomace bench gle-harmonic` gives the timestep error of a PIGLET fit for either order of the step
  (`--splitting bcocb`) and either ring step (`--free-ring cayley`) as well (#1068).

- `pimd(..., sampling_masses={"H": 4.032})` gives the momenta masses of their own, while the springs and the estimators
  keep the physical ones. Static averages do not change, and the timestep can be longer: with hydrogens at four times
  their mass, `splitting="bcocb"` and `free_ring="cayley"`, the energies of separate water molecules are right to 0.1%
  at 2 fs, where the physical masses fail (#1067).

- `Contraction(full, beads=4, interval=4)` evaluates the difference between two potentials at every fourth PIMD step
  only, for a smooth correction such as D3 dispersion. The guide says how to choose the interval, and
  `python -m bench.pimd contraction --cases 4/4` measures its cost and error.
  Use `--resume` with `--output` to keep the starting box and completed cases across jobs (#1069).

- `pimd` warns when a run with the exact ring step comes close to its resonance, at `beads × temperature × timestep`
  of about 12,000 K fs, where it becomes unstable. The PIMD guide explains how to choose a timestep: with
  `splitting="bcocb"` and `free_ring="cayley"` the energies of separate water molecules are right to 0.1% at 1 fs, and
  with the defaults they are 14 to 21% too high (#1066).

- PIMD averages over several walkers return the larger of two standard errors: the walkers' own errors combined, and
  the scatter of their means. The first alone was 2.3 times too small for walkers two correlation times long. This
  covers `replica_mean`, `isotope_free_energy`, `isotope_fep`, `quantum_excess_free_energy`,
  `kinetic_isotope_effect`, `rpmd_rate` and `crystal_free_energy`. A warning says when the runs are too short, and
  the new `pooled_mean` does the same for any series (#1072).

- Fix `pimd(..., splitting="bcocb", free_ring="cayley")`: the ring step was split into two Cayley steps over half the
  timestep, which are unstable for stiff rings, for example from 48 beads at 1 fs for a 3700 cm⁻¹ mode. Each half is
  now the square root of one Cayley step. Averages from such runs change: at 32 beads and 1 fs harmonic atoms had 1.3%
  too much energy and now have the exact value to 0.2%. Checkpoints of such runs do not continue (#1065).

- Fix `MultiGPU.pimd` with `PlumedBias(..., charges=...)`: splitting the walkers across devices dropped their
  charges, so inputs that read charges stopped at the first step.

- Add a separate CPU control, extra fp64 spline tolerances and optional
  fixed-graph diagnostics to the HIP foundation checker. Verify the native
  spline method and table bytes after preparation. Replay the saved fp32
  exact graphs on CPU with `scripts/hip/replay_foundation.py`. Use
  `--weight-control` to isolate the effect of fp32 parameter storage (#202).
  The qualification runner can check every element individually and in
  a batch with `--isolated-elements` in both exact modes. Reuse a trusted
  CPU control with `--cpu-reference` to move checkpoint loading, export
  and MACE prediction off the GPU node.

- The CPU refines coarse segments of fp64 Bessel spline tables by the same rule as CUDA, so the default tables of both
  agree more closely. With MACE-MP-0 medium the RMS error against `radial="exact"` falls from 1.5 × 10⁻⁹ to
  2.8 × 10⁻¹⁰ eV/atom, and the pressure error by a factor of 3.6. Such energies shift by about 10⁻⁹ eV/atom (#1076).

- Hashed noise (`noise="hash"`, `domains=`, Gaudi, `QTB`, `GLE`, replica
  exchange) no longer repeats on neighbouring atoms after 1,000,003 steps
  (#1092). Earlier Langevin runs of crystals beyond that length can have
  error bars that are too small. Shorter runs are unchanged.

- `Electrostatics` chooses its default Ewald and PME grids from each cell
  (#1080). The fixed defaults lost accuracy in cells beyond about 30 Å.
  Default energies change. Pass `grid` for the old values.

- `Electrostatics("pme")` corrects the mesh with new weights that remove a
  bias of about -0.03 meV per atom between unit charges (#1080). PME energies
  and forces change slightly, also with a fixed `grid`.

- `Electrostatics` forces and stresses on CUDA avoid a slow backward pass in
  PyTorch. With default settings on B200, a PME call at 2,000 atoms takes
  10 ms instead of 271, and DSF 7 ms instead of 267. Values are unchanged.

- `CRescale(anisotropic=True)` no longer samples too small a volume (#1083).

- `pimd(..., splitting="bcocb", constrain_centroid=...)` no longer loses
  energy (#1077).

- Large fp64 graphs of three elements on B200 use the 32-direction radial
  basis up to a sampled residual of 1.5e-9 instead of 1e-9. ASE calls on
  SrTiO3 near its ideal positions take 4 to 5% less time at 5,000 to 40,000
  atoms. Forces changed by at most 1.4e-8 eV/Å in the newly included cases.

- On A100 and B200, single-structure calls skip the neighbours in the skin.
  Each call moves the edges inside the cutoff to the front of each atom's
  list, and the convolutions stop there. CUDA MD with `skin="auto"` then uses
  up to 2 Å for MP-0 and MPA-0 type models and rebuilds its lists less often.
  SrTiO3 steps at 1000 K on B200 take about 12% less time at 320 atoms, 10%
  at 1,080 and 5% at 5,000. Rounding can change. Set `TM_SKIN_ROWS=0` to
  compare.

- The ASE calculator's `skin="auto"` uses the same widths of up to 2 Å on
  A100 and B200. Force calls in SrTiO3 MD at 1000 K on B200 take about 15%
  less time at 40 to 1,080 atoms and 5% at 5,000. Set `TM_SKIN_ROWS=0` to
  compare.

- Successive `compute(atoms)` calls on nearby structures use the same widths
  on A100 and B200. Frames of SrTiO3 MD at 1000 K on B200 take 42% less time
  at 40 atoms, 10% at 320, 21% at 1,080 and 4% at 5,000. Set
  `TM_SKIN_ROWS=0` to compare.

- CUDA MD spends less time between force evaluations. Langevin runs of one
  system split the integrator kernels over the GPU above 256 atoms on
  SM100 and 1,280 elsewhere. Up to 8,192 atoms the neighbour-list check
  overlaps the last force evaluation of a chunk. Rounding can change with
  `fix_com` above 256 atoms. Set `TM_MD_OVERLAP=0` to compare.

- On B200, fp32 and mixed MD below 3,552 atoms keeps the fast convolution
  schedules when the skin takes the neighbour list past 96 edges per atom.
  SrTiO3 steps take about 7% less time at 320 atoms and 2% less at 1,080.
  Set `TM_CONV_ROW_LIMIT=96` to compare.

- The CUDA ASE calculator and `compute(skin=...)` keep their neighbour lists
  on the GPU up to 2^20 atoms instead of 2^18. Above 262,144 atoms each call
  used to copy the whole edge list from the host again.

- CUDA `Relaxation` with `LBFGS`, a fixed cell, and at most 8,192 atoms per
  structure takes each optimiser step in one kernel. Rounding can change.
  Set `TM_RELAX_FUSED=0` to compare.

- CUDA LAMMPS runs on one rank fold ghost atoms onto their owners and use
  the engine's single-domain kernels. With several ranks the convolutions
  use whole-graph kernels on the owned atoms. Neighbour-list rebuilds keep
  their GPU buffers and the halo stays set between them. Set
  `TM_LAMMPS_FOLD=0` or `TM_HALO_WHOLE=0` to compare. Rounding can change.
  LAMMPS inputs are unchanged, and `TM_LAMMPS_PROFILE=1` reports which
  path ran.

- CUDA LAMMPS runs from 2^21 atoms per rank find their neighbours in the
  engine and build no LAMMPS neighbour list. A rank is no longer limited to
  2^31 neighbour pairs (about 20 million atoms). Set `TM_LAMMPS_SEARCH=0` for
  the LAMMPS list. Rounding can change.

- `turbomace/kk` runs on the GPU that KOKKOS uses. With `-k on g 1`, two
  ranks and two visible GPUs, the second rank stopped with an illegal
  memory access.

- On CUDA the fast first-layer basis path no longer stops at 4 GiB
  (350,000 atoms in fp32 with three elements) when memory allows more,
  and its compact fp64 form no longer stops at 100,000 atoms. Set
  `TM_CONV_BASIS_MB=4096` for the earlier limit. `DomainSystem` uses the
  whole-graph kernels while a rank runs untiled, and one domain runs as a
  plain periodic structure. Pass `halo_overlap=True` for the earlier
  order. Rounding can change.

- CUDA `compute` calls that need a new neighbour list with up to 4,096
  atoms search it inside the engine, in the order of its graph. On SM100
  this replaces the host list below 128 atoms (with a non-periodic axis,
  from 64 to 255 atoms), which can change rounding there. Fixed-cell MD
  rebuilds its lists the same way. Set `TM_NL_ENGINE=0` for the separate
  search.

- On CUDA, removing the centre-of-mass velocity in MD costs less from a
  few hundred atoms. These sums, and other per-system sums above 1,280
  atoms, add in another order, which can change rounding. The combined
  kernel for the first half of a step waits less for memory, and on SM100
  it now takes up to 4,096 atoms per structure instead of 1,280.

- Fixed-cell NVT runs on SM100 also skip unused virials in fp32 and mixed
  below 1,024 atoms and with a numeric `skin`.

- fp64 L-BFGS relaxations on CUDA compute each step from the compact form
  of the update instead of the two-loop recursion, which takes about half
  the time per step up to 1,000 atoms. Rounding can change. Set
  `TM_LBFGS_COMPACT=0` for the recursion.

- On SM100, mixed spline evaluation can use compensated TF32 for the
  shared scalar and vector projection in large multispecies systems. The
  readout keeps its existing precision. Set `TM_SM100_MIXED_PROJECTION=0`
  before loading the model to compare with split FP16.

- Compare mixed precision against exact CUDA fp64 for each member of
  mixed-density silicon batches. Add the Si512 contact case and larger
  compressed cells to `bench.cuda_workloads` (#1023).

- On SM80, eligible fp32 spline calls can execute while the host records
  a replacement CUDA graph. Set `TM_GRAPH_OVERLAP=0` for serial capture.

- A100 can use compensated TF32 products for 128-channel fp32 linear
  layers in single-species density models. Set `TM_LIN_TC=0` before
  loading to keep the previous arithmetic.

- On A100, eligible short fp32 calls can prefetch linear inputs and write
  results directly to pinned host memory. MPA-0 can fuse density and
  repulsion for up to 96 edges per atom in fp32 and mixed precision.
  Eligible fp32 graphs also share spline lookup with geometry and
  combine the readout with its density gradient.
  Eligible 128-channel contractions can share readout weights and
  combine input scaling with the density gradient in fp32 and mixed
  precision. Set `TM_SM80_TREE=0` to opt out.
  The first convolution can reuse the current spline locations in
  reverse for one or three species. Set `TM_SM80_BASIS_LOC=0` to opt out.
  Eligible joint receivers reuse the spline order, which can change
  gradient rounding. Set `TM_SM80_SORTED_RECV=0` to opt out.
- On a full A100, reuse spline coefficients across adjacent edges and
  select shorter mixed-precision basis tiles and compensated message
  products for eligible single-element graphs. See `TM_SM80_SHORT_CONV`
  and `TM_SM80_MIXED_PRODUCT` for opt-outs.
- Protect pending ASE results through host copy-out, including calls from
  another calculator sharing the model. Restore the active CUDA device
  after cross-device ASE calls and native calibration.
- Eligible fixed-cell SM80 fp32 spline trajectories can adjust the skin
  and project the search centre to reduce rebuild frequency.
  Set `TM_SM80_MD_SKIN=0` to opt out. This can affect fp32 rounding.
  On eligible larger graphs the forward convolution skips inactive
  edges in groups of 32. Set `TM_SM80_MD_FWD=0` to disable this kernel.
- Removed a reference cycle between a model and its neighbour lists.
  Discarding the last model reference now releases these resources
  without waiting for Python's cyclic garbage collector.
- For a single fully periodic structure on SM80, eligible fp32 CUDA
  calculations can reuse neighbour lists up to 65,536 atoms when the
  previous edge count and free GPU memory allow. Fixed-cell searches
  reuse bin metadata and release expired edge arrays before rebuilding.
- Eligible short CUDA graphs can fold the first convolution from 128
  atoms on a full A100 and 208 atoms on a B200. Compact angular
  gradients and per-row splits depend on the precision and stored
  neighbour count. These changes can affect rounding.
- Added `model.autotune(atoms)` for repeated short native calls in
  CUDA fp32 or mixed precision. The search checks energy, forces and
  stress against exact fp64 and rechecks cached choices.
- On a full A100 or B200, short single-system CUDA graphs can
  re-instantiate their executable after an atom-count change. At
  fixed size the normal in-place update policy still applies.
- Large SM80 fp32 and mixed force launches can finish the virial reduction.
  SM100 uses vector stores for aligned degree-three harmonic rows. Set
  `TM_GEOM_VEC=1` to try these stores on SM80.

- Large neighbour-list and ASE cache checks avoid copying both atomic
  number arrays to bytes. Cached results and prepared launches also
  detect substitutions hidden by a masked array's fill value.

- CUDA host result collection follows the device and stream used for
  submission even if copying an ASE structure changes the current device
  or stream. A failed CUDA launch or transfer invalidates the cached
  graph before retry. Snapshot and warning callbacks cannot start a
  second calculation on the same model while its result is pending.
  If a larger CUDA allocation fails, a retry at the previous size
  keeps the matching host and device buffers. Device graphs also
  recheck tensor layouts when storage addresses stay the same.

- ASE releases expired CUDA neighbour arrays before allocating the
  replacement list, including after a narrower list has been tried.
  At 2,048–65,536 atoms, a fixed-cell displacement check can keep a
  shorter list across more finite-difference evaluations.

- CUDA builds small neighbour lists by ranking atoms within their bins.
  A100 and B200 can buffer nearby pairs during the fill pass and skip
  sorting identical system indices. The directed edge order is unchanged.

- Automatic CUDA neighbour lists now account for roundoff in fast
  displacement checks. This prevents reuse of a list missing a periodic
  image near the cutoff when coordinates are far outside the cell.
- On A100, mixed-precision CUDA spline models with an MP-0 or MPA-0 layout
  can now [reuse a neighbour list](docs/guide/compute.md#automatic-neighbour-list-reuse)
  between nearby single-structure force calls with 64–32,768 atoms.
  Short mixed graphs can also use masked 128-column linear kernels
  and a four-way split in the convolution. Eligible unsplit linear products
  prefetch input tiles, and short single-species angular receivers can
  run with two blocks per atom. Eligible graph replays can
  write energy, forces and stress directly to pinned host memory.
- A100 and B200 can adjust the padding after short-lived mixed-precision
  lists and try a single midpoint search on small fixed-cell ASE restarts.
  On B200, single-structure mixed and FP32 spline calls with
  2,048–65,536 atoms can adapt the padding and search centre to
  recent motion. Above 8,192 atoms, the next search can use 0.40 Å
  of padding after a short-lived list expires.
  A new one-pass test checks whether the list is still valid after a
  cell change. For repeated changes, eligible mixed-precision calls
  check motion against the original list at up to two other cells.
  A numeric skin keeps its requested width.
- On A100 and B200, the ASE calculator can return energy, forces and stress
  directly from a prepared CUDA transfer on small, fixed-cell systems.
  On B200, eligible compact backward convolutions also reuse the angular
  gradient to evaluate a cubic term. Set `TM_SM100_CUBIC=0` to restore
  the direct calculation.
- On 148-SM B200 GPUs, eligible scalar-input convolutions use fewer
  warps per receiver on short graphs. For mixed single-species cells
  with 176–296 atoms and 32–64 stored edges per atom on average,
  eligible CUDA 13 builds choose two to five angular blocks per row.
  Set `TM_CONV_L0_RJ=0` to retain the previous splits.
  Eligible A100 and B200 graphs can keep
  sorting buffers between rebuilds while memory is available.
  Fixed-cell automatic lists with 2,048–65,536 atoms can check
  for expiry without allocating displacement arrays on the host.
- On A100, eligible fp32 and mixed forward convolutions skip the inactive
  tail of sorted neighbour lists. For fixed-cell ASE trajectories,
  `TM_SM80_ASE_SHELL=1` can retain a shorter list by checking omitted
  pairs on the host. Cutoffs that round up in FP32 keep the wider list.
  See [ASE calculator lists](docs/guide/compute.md#ase-calculator-lists).

- CUDA can reuse checked neighbour lists on more fixed-cell ASE calls
  and on one-system batches on B200. The automatic calculator can widen
  a list after an immediate miss or shrink it when motion stays small.
  An explicit skin keeps its requested width.
- A100 and B200 use compact gradient storage and new convolution schedules
  for eligible graphs. Some fp32 and mixed calculations round differently.
  See the [CUDA performance guide](docs/performance.md#compact-edge-gradients).

- A100 now uses warp reductions to sum the virial and to finish summing
  energies during gradient clearing. Both preserve the order of additions.
  See the [CUDA reduction measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-sm80-reductions.md).

- On A100, CUDA checks eligible hidden spline bases on the GPU and can
  reuse a projection for identical weights. Wide quintic tables use one
  block per edge when evaluating derivatives. See the
  [A100 measurements](bench/baselines/cuda-sm80-splines.md).

- CUDA skips unused quintic derivatives in energy-only calls. B200 uses
  a full block per edge for wide fp32 quintic tables. A100 groups
  first-layer basis work by sender species on smaller three-element cells.
  See [CUDA inference measurements](bench/baselines/cuda-quintic-evaluation.md).

- CUDA can stop an automatic cubic grid search as soon as the smallest
  possible coefficient table exceeds the budget. Quintic evaluation reads
  coefficients in aligned pairs. Eligible A100 and B200 tables can reuse
  checked interval counts across loads, including for quintic splines.
  See the [CUDA spline measurements](bench/baselines/cuda-quintic-search.md).

- The automatic `compute(atoms)` neighbour list backs off after padded lists that are never reused (#1025). From the
  second such list in a row it takes the fresh path for the next 1, 2, 4 … 32 calls; a reused list resets the count.
  On a B200 with MPA-0, 4,096-atom 0.05 Å jitter builds 7 lists instead of 29 and goes from 13–14% to 4% slower than
  `skin=0`. The other 52 cases of `bench auto-list-displacement` are unchanged.
- Finished benchmark drivers and their reports moved to the TurboMACE data store. `turbomace bench` no longer runs
  `expanded-water`, `grid-hint-store`, `omitted-pairs`, `spline-shells`, `training-graph`, `training-symcon-orders`,
  `training-trace` or `tune-cache`. Links below to moved files show them at their last revision here.
- `turbomace bench auto-list-displacement` (`bench/auto_list_displacement.py`) measures the automatic
  `compute(atoms)` neighbour list under larger displacements (#1025,
  [`bench/baselines/b200-auto-list-displacement-1025.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-list-displacement-1025.md)). On a B200 it saves 29–76% up to 0.05 Å steps at 64 and
  512 atoms and costs at most 3.4% at 0.1–0.5 Å. Before backoff, 0.05 Å jitter at 4,096 atoms rebuilt a 0.32 Å list
  29 times without reuse and ran 13–14% slower than `skin=0`.
- `turbomace bench first-md` (`bench/first_md.py`) times the first native MD trajectory in fresh processes
  (#1025, [`bench/baselines/b200-first-md-1025.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-first-md-1025.md)). On a B200 with warm caches, the first 500-step MPA-0 trajectory
  costs 49 ms (fp32) and 51 ms (mixed) more than a warm one. A second model instance in the same process still pays
  37–39 ms, so most of the cost is per instance. A kernel cache on GPFS and on local NVMe gives identical times.
  Fully cold compilation adds 3.2–3.7 s for MPA-0, mostly the CUDA driver's JIT.
- `turbomace bench local-update-breakeven` (`bench/local_update_breakeven.py`) measures when `prepare_local_updates`
  repays its preparation for different mobile-site distributions (#1025,
  [`bench/baselines/b200-local-breakeven-1025.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-local-breakeven-1025.md)). On a B200 with MPA-0, compact sets (one site, clusters up to 128,
  two separated clusters) break even after 2–7 calls in fp64 and 4–16 in mixed, at 3.0–15.6× faster calls. Scattered
  sets that reach the 75% region fallback never break even.
- The SM100 crystal path (`TM_CRYSTAL_AUTO`) remembers a structure that failed its full repeat test, keyed on the
  certified reference. A bitwise-identical structure is rejected at once on later calls (#1024). Static structures
  within the mismatch probe's tolerance of a repeat, such as file round trips or `scale_atoms` rebuilds, used to pay
  the full test on every call. On a B200 a warm call on such a structure falls from +34% to +2% over
  `TM_CRYSTAL_AUTO=0` at 4,096 atoms in fp64 (mixed: +64% to +3%; 32,768 atoms: +16% to +1%). Acceptance is
  unchanged in every build and workflow case of [`bench/baselines/b200-crystal-admission-1024.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-crystal-admission-1024.md).
- `turbomace bench crystal-admission` (`bench/crystal_admission.py`) measures which crystals the exact CUDA crystal
  path accepts (#1024, [`bench/baselines/b200-crystal-admission-1024.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-crystal-admission-1024.md)). On a B200, every direct ASE repeat is
  accepted, decimal and unequal edges included. File round trips, `scale_atoms` rescaling, `make_supercell` and fcc
  primitive cells are rejected. The ASE calculator never reaches the path, which stops at 131,072 atoms. A static
  near-exact structure that is rejected costs 0.73–2.6 ms per warm call (16–64%).
  Its `sequence` study (#1025, [`bench/baselines/b200-crystal-sequences-1025.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-crystal-sequences-1025.md)) accepts every frame of 200-frame
  internal-motion, strain and motif-alternation sequences. Internal motion costs 0.10 ms of verification per frame.
  Strained frames lose the prepared plan and pay about 0.40 ms, half of each accepted frame. Alternating motifs
  rebuild the one-entry basis graph on every switch. Its `defect` study adds two cases. A vacancy hopping in
  32,767-atom Si costs nothing extra, and saves 46–71% only once it stays 16 or more calls. A 64-site slab basis
  deeper than 32 Å is never accepted (`|x[:b]| < 32` guard).
  Its `strain` study qualifies `prepare_crystal_strain`'s direct periodic-basis path on uneven, orthorhombic, skew
  primitive, fcc and three-species cells from 4,096 to 20,480 atoms: 8–38× faster than `compute`, and within
  4e-14 eV/atom in fp64. The fcc primitive Al supercell is refused by both the basis path and the classifier.
- `turbomace bench grid-hint-store` ([`bench/grid_hint_store.py`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/grid_hint_store.py)) measures the six-pair CUDA spline grid hints per
  kernel cache directory (#1024, [`bench/baselines/b200-grid-hint-store-1024.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-grid-hint-store-1024.md)). On a B200, storing a hint on GPFS
  takes 0.23 ms against 0.03 ms on local NVMe. A first write adds 4.6–5.2 ms, mostly the weight hash in the key
  that hits also pay, and a hit saves 17–22 ms on either filesystem.
- `bench/skin_stretch_driver.py` gains `--batch`, `--reps`, `--widen` and two variable-cell cases without imposed
  motion, `compress` and `anneal` (#1025, [`bench/baselines/b200-stretch-batches-1025.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-stretch-batches-1025.md)). On a B200 the stretch
  check saves 54–57% under imposed motion at 8 structures. It stays dormant, within ±1.2%, in physical NPT. Batches
  above 8 systems or 2,048 atoms would need a multi-block native `cuda_md_stretch`.
- `bench md-schedule` measures the SM100 fixed-cell schedule forced for other NVT baths and timesteps and for NVE
  (#1025, [`bench/baselines/b200-md-schedule-1025.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-md-schedule-1025.md)). With MPA-0 on one B200, forcing it helps fp64 and the
  CrMnFeCoNi alloy at 0.5 fs (NVE: 2.9–9.8%) and loses at 2 fs. On current main, the shipped Si 512 NVT case
  saves 2.9–3.7% in fp64 but costs 6–12% in fp32 (16% with MP-0 mixed). In fp32 a 0.64 Å skin no longer makes a
  call cheaper, so only its extra rebuilds remain.
- Omitted-pair reuse on liquids (#1019, [`bench/baselines/b200-liquid-omitted-1019.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-liquid-omitted-1019.md)): a documented no-go. On one
  B200 with MPA-0, the #796 sparse check beats the best fixed width by at most 1.4% (Al 864, Al 500 fp64; water and
  Cu fp64 0.3–0.4%) and loses up to 9.3% elsewhere (Al 256, molten NaCl, Al 500 fp32). Positions wrapped every
  frame defeat it. `bench omitted-pairs --liquids` writes the trajectories.
- `bench tune-cache` times CUDA calibration cache hits in fresh processes (#1023). On a B200 a first hit costs
  151 ms on GPFS and on local NVMe alike. 93 ms of it is the SHA-256 of the 110.8 MB extension and 47 ms the model
  fingerprint, which every `autotune` call recomputes ([`bench/baselines/b200-tune-cache-1023.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-tune-cache-1023.md)).
- [`bench/relax_subspace_convergence.py`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/relax_subspace_convergence.py) relaxes variable cells (`--cell frechet`, `--strain`, `--steps`, #1026).
  On one B200 with MACE-OMAT-0 fp64, 115–198 batched evaluations per run, compact RFO and trust storage give the
  same steps and energies as dense storage and cut peak PyTorch memory from 1,012 to 142 MiB at 12 × 512 atoms
  ([`bench/baselines/relax-variable-cell-1026.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/relax-variable-cell-1026.md)).
- `turbomace bench cuda-spline-tables` (`bench/cuda_spline_tables.py`) measures CUDA spline tables one fresh process
  per case: the automatic choice against forced cubic, quintic and exact tables (#970), incremental growth of the
  element set (#971) and host builds (#972). It records table bytes, build and first-call times, steady-state time,
  device memory sampled through NVML and host RSS. The B200 results are in
  [`bench/baselines/b200-spline-tables-970.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-spline-tables-970.md):
  - quintic is 23–27% faster than the exact MLP at 30 elements but 1.5–2.2× slower than cubic;
  - an automatic fallback to quintic first pays for an uncached over-budget cubic search (0.6 s fp32, 1.7 s fp64);
  - adding an element reuses 48–50 of about 60 pair tables at 12 elements but none at 8, and holds the old and new
    tables at once.
  - `grid` rechecks `TM_GRID_STEPS=3` on single-element Si, Al and C from 64 to 512 atoms (#1024). It cuts
    coefficient memory by 16–25% but leaves call times within the scatter between processes (−4.0% to +2.0%; small
    mixed calls −1.5% to +0.7%), so there's no speed case for making it the default.
- Add `turbomace.cv.Steinhardt`, the Steinhardt bond-orientational order Q_l (l = 1 to 12, typically 4 and 6) as a
  device collective variable for MD and PIMD restraints and native sampling (#963). `mode="local"` averages the
  per-site magnitudes; PLUMED's `Q4`/`Q6 ... MEAN` matches it to 1e-10 after the factor ((2l+1)/(4π))^½ that PLUMED
  leaves out (a test, with a kernel from the new `PLUMED_SYMFUNC=1` switch of `build_tools/install_plumed.sh`);
  `mode="global"` takes the magnitude of the bond-averaged
  harmonics. Pairs are weighted by `Coordination`'s rational switch. Values, Cartesian gradients and strain
  derivatives are analytic (real solid harmonics with their gradients by recurrence) with fixed shapes for CUDA graph
  replay. Empty neighbourhoods and vanishing order contribute zero with zero gradient. `Coordination` now shares its
  switch with it (unchanged arithmetic).
- Fixed-cell SM100 NVT runs with Langevin or Bussi now use the narrow 0.64 Å skin only for fp64 models (#1025).
  Timed alone on one B200 at 8c1f3bb1, that skin made fp32 Si 512 6–12% slower (MPA-0 and MP-0) and MP-0 mixed
  13–17% slower than `TM_MD_NVT_TUNE=0`. fp64 still gains about 3%. In fp32 and mixed, a 0.64 Å list is no cheaper per call than the
  usual skin, so its extra rebuilds and replays are pure cost. NVE scheduling and NVT systems of 1,024 atoms or more
  are unchanged.

- `TODO.md` is retired again (it was retired on 22 November and came back on 14 December). Its 97 entries moved
  to issues:
  - the CUDA spline preparation entries to #970, #971 and #972;
  - the omitted-pair entry to #1019;
  - the multiple-time-stepping entry to #1021;
  - the rest, unchanged and under their old headings, to the checklists #1023 (spline schedules, A100 and SM86),
    #1024 (B200 single calls, MPA-0, first calls), #1025 (resident crystals, startup, MD scheduling) and #1026
    (shared OPES walkers, domains, relaxation, umbrella MD).

  `CONTRIBUTING.md` now says that open work goes in issues.
- The Metal spline benchmark checks energy, force and stress hashes after element growth
  and workspace release. It records failed workers before reporting a comparison (#968, #969).
- Metal reports retained spline coefficients, the peak during the last rebuild and the selected radial path.
  Switching back to splines releases exact-mode scratch buffers (#968).
- Metal now tries cubic tables up to 512 MiB, then quintic tables up to 1/16 of unified memory
  (512 MiB to 4 GiB), before falling back to the exact radial network. An explicit byte budget
  still applies to both types (#969).
- The capability matrix (`docs/reference/capabilities.md`, #205):
  - It now names the release it describes: the generated block starts with the package version, so a version
    bump fails `test_page_embeds_the_rendered_tables` until the page is regenerated.
  - Two new engine rows:
    - **Order against the caller's torch stream.** CUDA and HIP enqueue on the current stream, asynchronously on a
      cached graph, naming steps that synchronise. Metal synchronises. CPU calls are synchronous.
    - **Memory controls.** `memory_report()`, `release_workspace()`, the `spline_mem_budget` defaults and
      `max_atoms` per backend. CUDA alone adds `host_offload` and `TM_CUDA_ALLOCATOR=torch`.
  - The HIP cells of both rows rest on the source, not on runs on AMD hardware. New tests check the CPU (and,
    on a Mac, Metal) engines for these controls, and check what the CUDA and HIP bindings expose.

- Fix the two CPU-tier failures on main:
  - The bench registry now lists `cg-reuse` (`--sass`; #773), `expanded-water` (`--long`, `--long-analysis`,
    `--paired`, `--diagnose`; #733), `native-sampling` (`--deposition`; #731), `sampling-statistics` (#731) and
    `shared-walkers` (#732). These modules were added without registry entries, which
    `test_every_bench_module_is_a_benchmark_or_shared_code` refuses.
  - `cg_reuse::plan` (#773) is now `cg_reuse::make_plan`. `test_hip_transpile`'s check for missing definitions
    matches functions by bare name, so this namespaced template looked like a definition of
    `CudaEngineImpl::plan` that the HIP build lacks. It is a rename only.

- Fix `GraphedStep` with fixed `features` on a program with several heads or a per-system joint embedding (#802):
  the per-atom inputs were built once from the example batch's atoms, so a later batch whose atoms were split
  between the systems differently trained its atoms with another system's head or embedding. The step now keeps
  one row per system and gathers it by each batch's `system` inside the recorded graph. Per-atom features keep
  the example's rows, as before. A batch carrying `"inputs"` when the step was recorded with `features` is now
  refused instead of being copied over the recorded inputs.

- `GraphedStep` through a training run (#802):
  - It now refuses changes the recording cannot follow: the weights' storage, dtype or device, the trainable set,
    the optimiser's state tensors (`optimizer.load_state_dict`), and its parameter groups and options. Each would
    otherwise go on training the old ones.
  - Batches with unread, missing or changed non-tensor entries are refused.
  - These checks add about 30 µs of host time per call (27 to 60 µs on MACE-OFF23 small, RTX 4080 SUPER). Wall
    time per step is unchanged within noise.
  - New options, all off by default:
    - `train_warmup=False` puts the weights and the optimiser state back after the warm-up, for resuming and for
      a second shape.
    - `accumulate=k` gives gradient accumulation in one graph.
    - `skip_nonfinite=True` skips a step with a non-finite loss or gradient on the device.
  - A module that trains only some elements (`elements=`) now records. Before, its element check read the host
    and broke the capture. A replayed batch holding another element gets NaN energies.
  - New tests cover the refusals, and compare validation and per-step schedules, two shapes sharing the weights,
    checkpoint resume, accumulation and skipped steps with eager runs, weights and Adam moments included.
  - `TrainableProgram` now drops the executor's constants of the old device or dtype on `.to()`. It also keeps its
    own copy of the program's fixed tensors, used for every evaluation, the prepared inputs and `to_program()`.
    Before, an in-place edit of the given program's tensors reached the float64 CPU constants, the joint
    embedding and `to_program()`, but not float32 or CUDA.

- Fix `copy.copy` of `TurboMACECalculator` and `FieldContributionCalculator` (#980): copies shared the
  calculator's in-place refreshed snapshot of the atoms, its results dict and its neighbour list, so evaluating one
  copy made the others' cached results look stale and `ase.io.write` stored none for them (NEB endpoints with one
  copy per image). Each copy now has its own snapshot, results, neighbour list and, for the field calculator, inner
  calculators; the model stays shared.

- Readout features (#804): `test_coordinate_sweep_agrees_with_forward_mode_ad` checks the force design against
  forward-mode AD (dual positions through the reference executor), beside the weight sweep and finite differences.
  `bench.readout_sweeps` also reports the CUDA peak of `forces=False`, so the memory of keeping the derivative graph
  is measured (3.5-5.0x that peak in fp64; baseline `readout-sweeps-memory-2026-12-19-rtx4080`), and `--cases` loads
  only the molecules it selects.

- Add `OPESExpanded` with `MultiThermal` and `MultiThermalMultiBaric` to `turbomace.md` (#733). Sample a range
  of temperatures or pressures in one run and use `bias.weights` to reweight logged samples to a target state.

- Add native well-tempered metadynamics to `turbomace.md` (#730). Use `Metadynamics` for a direct sum of hills
  or `GridMetadynamics` for interpolation on a one-, two- or three-dimensional grid. Both support HILLS output
  and continuation from saved bias state.

- Add `OPES` and its Explore mode to `turbomace.md` (#731). Both support adaptive kernel widths, compression,
  KERNELS output and restarts. An optional Triton implementation accelerates compression on supported NVIDIA GPUs.

- Share a native metadynamics or OPES history across structures in one MD run with `walkers=` (#732).
  Each group stays on one device and adds deposits in walker order. Surviving walkers retain the shared history
  when a walker fails.

- Add `NativeCentroidBias` to `turbomace.pimd` for restraints, walls, moving restraints, direct metadynamics
  and OPES (#734). Bias updates can run inside speculative chunks and resume from checkpoints. Supported
  umbrella windows use native restraints automatically.

- MD with PLUMED (#991): the MD guide's "Bias a run with PLUMED" section now says why each remaining refusal
  stands (`METAD` or passthrough inputs with a `Ramp`, `domains=` and `MultiGPU`, HMA, other Monte Carlo moves, a
  managed run's continuation), and the errors give the same reasons. Nothing that ran before is refused, and
  nothing refused now runs; the refusal test also covers HMA and `domains=`.

- Report the selected CPU module's compiled vector features in
  `turbomace doctor` and check the linear kernel default on native builds
  as well as portable builds (#1192).

- Check the BLAS libraries used by the CPU engine on Linux AArch64 (#822). If either single- or double-precision
  GEMM resolves to Cray LibSci, engine creation stops with instructions for switching to OpenBLAS. This prevents
  crashes and incorrect results observed on NVIDIA Grace.

- Fix the training path's projected contraction and convolution (`TrainableProgram`, #799, #798) when blocks or
  instructions share a coupling index table but not its values: their plans were cached by the index table's name
  alone, so the second used the first's plan. The plans are now keyed by every tensor and size they read. The
  exporter gives every block its own tensors, so exported models were not affected; a test of tied blocks covers it.

- Follow PLUMED stop requests in `turbomace.pimd` and `turbomace.md` (#850): a `COMMITTOR` that reaches its basin
  ends that walker or structure (`PIMDResult.stopped`, `MDResult.stopped`, not `failed`) and the others go on (MD:
  in a new batch from the same step). PIMD checkpoints keep the stopped walkers, and a run whose walkers have all
  stopped writes a last checkpoint. Before, PLUMED raised at the stop ("your md code cannot handle plumed stop
  events"). Both backends register the stop flag.

- Add `PlumedReplicas.run` for fixed-cell walkers sharing a PLUMED OPES bias
  over MPI, with one or more beads per rank, a cross-rank model check and
  coordinated restart checks (#974).

- Add an opt-in CUDA convolution shortcut that reuses lower angular projections for vector inputs (#773).
  Set `TM_CG_REUSE=1` to try it. It remains off by default because timings depend on the model and precision.

- Combine four warps’ edge derivatives before the atomic updates in eligible dense SM80 fp32 joint angular receivers above 12 atoms per streaming multiprocessor.

- Fix an FP64 CUDA launch failure on GPUs with less than 120 KiB of shared memory per block for 96-channel convolutions with 40 outputs per channel.

- Add optional `TurboMACECalculator.autotune(atoms)` for repeated CUDA fp32 spline evaluations. It compares forward kernels that vary the work per warp and reuse of radial weights. It screens challengers in 16 calls, extending races within 3% to at most 32 calls. It reports the sample counts in `screen_calls` and confirms wins with full measurements. It skips the last timing pair when the median saving cannot reach 2%. It caches separate choices for the original and shorter neighbour lists. Both lists share one model fingerprint per call and repeat lookups reuse the library digest.

- Combine the fixed-cell displacement check, pinned input copies and
  CUDA submission on eligible automatic fp32 list hits.

- Reduce padded work on dense centred CUDA lists using per-atom
  displacement bounds in fixed orthorhombic cells.

- Use first-layer radial basis sums earlier on dense binary CUDA fp32
  spline graphs from 64 atoms with existing exports.

- Reduce padded neighbours on long-lived dense automatic CUDA fp32 spline
  lists by centring a tighter search on the observed coordinate range.

- Use the joint angular contraction for eligible dense two-species
  CUDA fp32 spline graphs from 64 atoms, even below two atoms per SM.

- Reduce repeated searches on eligible fixed-cell CUDA fp32 spline
  calls with bounded motion. A wider list still checks every position.

- Extend automatic neighbour reuse to 8–63 and 17,577–32,768 atoms on
  eligible CUDA fp32 spline calls. Keep the full displacement and cell
  checks and retry with a tight list after a padded allocation fails.

- Allow checked reuse through 17,576 atoms for eligible CUDA fp32
  spline force calls with a single structure, including a one-item list.

- Extend automatic neighbour-list reuse to 64–215 atoms for eligible
  CUDA fp32 spline calls with MP-0 and MPA-0 layouts, including OMAT-0.
  Keep the existing bare SM100 admission rule.

- Combine radial terms that use the same sender features in the CUDA
  fp32 joint spline receiver. Existing exports work unchanged.
  `TM_RECV_RADIAL=0` restores the previous accumulation for comparison.

- Reuse CUDA transfer buffers for validated neighbour lists in changing
  cells. Automatic single-structure calls can submit replacement edges
  with unchanged device labels after a fresh search.

- Load the 16 edge harmonics in four groups and specialise the sender
  stride in the A100 fp32 joint spline receiver. Existing exports and
  deterministic evaluation retain their usual interfaces.

- Tune CUDA fp32 spline convolution for dense two-species graphs. A100
  groups channels from 896 atoms and B200 can pair channels and reduce
  the number of backward splits. Existing exports need no changes.

- Extend automatic neighbour-list reuse to CUDA fp32 spline force calls
  with 6 Å MPA-0 and OMAT-0 medium layouts at 216–13,824 atoms.
  Existing exports work with both `compute(atoms)` and `compute([atoms])`.

- Reuse validated CUDA neighbour lists and packed transfers across nearby
  MP-0 fp32 spline force calls with 216–13,824 atoms. A sequence of one
  structure retains its batch axis. Use `skin=0` to request a fresh search.

- Combine radial and angular gradients before converting them to Cartesian
  coordinates in eligible three-species CUDA fp32 spline calls with 216–1,000
  atoms. Existing MP-0 medium exports can use this automatically.

- Pack eligible CUDA fp32 cubic spline tables after grid validation when
  MP-0 medium's active angular coefficients exceed L2 cache capacity.

- Make CUDA fp32 and mixed projection pruning and channel selection
  independent of host denormal flushing. Keep both signs of the smallest
  representable fp32 weight in the eligibility check (#1024).

- Skip unused trailing radial columns and their distance derivatives in
  CUDA fp32 exact mode after zero angular projections are removed. Existing
  MP-0 medium exports benefit without changing the file.

- Try a shorter CUDA ASE neighbour list after 128 eligible calls for
  dense cells of 384–2,047 atoms. Preserve the existing SM80 and small
  SM100 schedules and explicit numeric skins.

- Reuse the joint angular derivative in the CUDA fp32 spline backward
  pass for eligible dense graphs below 2,048 atoms across GPU architectures.

- Align the second convolution's weights in 1,794-column fp32 cubic
  spline tables across CUDA devices when the table budget permits.

- Add `--elements` and `turbomace.export.restrict_elements` for standard
  single-head MACE exports. In CUDA exact fp32 and fp64, compatible
  two-element files share the first radial projection across angular paths.

- Allow CUDA benchmarks with `radial="exact"` in `bench.suite` and add
  a single-element comparison matrix for fp32 and fp64.

- Skip identity angular contractions and their transpose in the CPU
  paired-edge backward pass. Existing exports benefit automatically.

- Keep fp32 angular gradient reductions in vector registers on AVX-512DQ
  CPUs while preserving the pairwise order of additions.

- Add `--single-element Z` and `turbomace.export.single_element` for
  pure-element inference. The Python loader factors compatible 128-channel
  first convolutions through a shared 64-channel radial basis on CPU
  and in CUDA exact radial mode with fp32 or fp64 precision.

- Add optional `--factor-symcon` and `turbomace.export.factor_symcon` to share
  quadratic moment products in existing cubic models. Include a Lean checker.

- Extend SM86 fp32 spline convolution scheduling to eligible single-species graphs with 216–511 atoms.
  Use a single edge group for the ordered receiver up to 48 edges per atom on average.

- Reuse ordered edge records across two fp32 channels on eligible B200 graphs,
  including those above six through ten atoms per SM.

- Speed up CPU forces and stress with AVX-512 convolution backward kernels for eligible models with 64 or more channels.

- Add optional `--merge-symcon exact|fp64` and `turbomace.export.merge_symcon` for identical or sign-reversed contraction columns, with a Lean proof of the merge identity.

- Compact unused symmetric contraction rows and weight slices on export. Add a Lean proof and optional checker for the index remapping.

- Start the SM86 fp32 forward and backward spline schedules at 512 atoms on eligible graphs.

- Use fixed-width FP32 linear kernels on eligible A100 graphs of 1,024–2,048 atoms.

- Start the A100 fp32 forward convolution tile schedule at 1,024 atoms.

- Enable CUDA graph replay for stable SM80 fp32 image lists at 1,280–2,048 atoms.

- Combine angular derivatives in eligible small, dense A100 fp32 backward passes.

- Try the checked 1,792-interval fp32 grid on SM80 for eligible single-pair Agnesi tables.

- Try a shorter neighbour list on eligible A100 ASE calls with 384–2,047 atoms and automatic skin.

- Use larger fp64 forward tiles on A100 for eligible single-species and dense three-species graphs.

- Reuse ordered fp32 spline rows in the default mixed forward pass on eligible large SM86 graphs.

- Group the atomic backward pass by channel on eligible large SM86 graphs in default mixed precision.

- Load ordered edges in groups of 16 for two independent receivers per warp in large SM86 fp32 forward convolutions.

- Group ordered SM86 fp32 backward convolutions into 32-channel blocks for large single-element graphs.

- Reuse the forward spline order in eligible SM86 fp32 atomic backward convolutions on dense three-species cells.

- Reuse the last spline coefficient row during eligible SM86 fp32 forward convolutions.

- Group eligible SM86 fp32 atomic receivers into 64-channel blocks on dense three-species graphs.

- Enable SM86 fp32 channel grouping and receiver edge splitting on large three-species graphs averaging 64–100 directed edges per atom including the neighbour skin.

- Divide large SM86 fp32 atomic receiver workloads into two edge groups per atom.

- Group large single-species SM86 fp32 forward convolutions by 32-channel slabs for spline reuse.

- Try a checked 1,792-interval grid for single-pair fp32 MPA-0-style radial tables on SM86 CUDA GPUs.

- CUDA tries quintic radial tables before the exact MLP when cubic tables exceed the budget (#970).

- Reuse unchanged CUDA spline rows when additional element pairs are prepared on the GPU (#971).

- Build CUDA fp32 host spline rows in upload order and allocate the device table to size (#972).

- Extend the Cartesian CUDA receiver to eligible mixed-precision
  convolutions on single systems with at least 2,048 atoms (#807).

- Stage pinned host coordinates during embedding on eligible short CUDA graph replays. Replacing the pinned input refreshes the graph bindings (#929).

- Overlap the force gather and virial reduction on short CUDA graphs while keeping the deterministic reduction order (#929).

- Reuse checked interval counts when preparing six compact fp64
  pair tables on B200, including MPA-0 BaTiO₃ (#929).

- Check a smaller fp64 basis on three-element CUDA calls, refine mixed
  Bessel interpolation near the cutoff and reuse eligible untiled
  decisions on shorter neighbour lists. Evaluate compatible receiver
  gradients in Cartesian coordinates and share density and geometry
  launches on small graphs (#807, #929).

- Reduce CUDA work on moving graphs by projecting sparse first-layer
  spline tables, combining eligible scalar readout derivatives and
  overlapping spline lookup with geometry or basis work. Handle partial
  projection tiles and reuse validated ASE launch arguments. Large fp64
  angular tables can use checked compact coefficients (#807, #929).

- Compare both split orders and allow staggered cuts automatically for
  load balancing on eligible four-GPU grids. Keep explicit controls (#515).

- Count retained cell rows in the dense Hessian budget on relaxation refills (#961).

- Automatically select compact Hessian storage for large CUDA RFO and trust-region batches. Use `TM_RELAX_SUBSPACE=1` to retain the previous storage. Reconstruct dense Hessians on basis overflow (#961).

- Run independent classical umbrella windows together with per-structure
  centres and stiffnesses. Preserve the initial log for fresh structures
  queued behind a failed batch (#962).

- Reuse CUDA MD neighbour lists during collective motion in small periodic
  batches after repeated rebuilds or rollbacks. Set `TM_MD_STRETCH=0` to
  keep the previous rebuild schedule (#960).

- Refine coarse segments of eligible CUDA fp64 Bessel spline tables within
  the configured memory budget. Combine compatible small CUDA projections
  that share their input on single-species graphs (#929).

- Reduce repeated CUDA ASE overhead by checking short-list coverage once
  when possible and using the current stream address for pinned transfers.
  Preserve the cell condition and refresh coordinate bounds after a CUDA
  neighbour rebuild. Project degree-three angular derivatives together
  before the existing force and virial reduction (#929).

- Recover B200 mixed throughput for 512–768 atoms and overlap harmonic
  loads with basis evaluation on grouped fp32 and mixed graphs (#929).
- Combine small B200 density and repulsion passes on eligible wide neighbour
  lists and vectorise fp64 basis derivatives on SM100 with CUDA 13 (#929).

- Return small SM100 ASE results directly to pinned host slots when CUDA
  graph replay permits it. Keep device outputs for explicit graph calls (#929).

- Add optional SM100 fp32 and mixed angular channel packing (`TM_PACK_ANGULAR=1`),
  comparisons with Symmetrix-XL and a separate benchmark for approximate
  fp64 exports (#929). Normal fp64 loading is unchanged.

- Skip unused angular projections, their convolution paths and contraction
  terms for eligible CUDA fp32 and mixed models at load time (#929).
  Saving the model preserves the original weights.

- Add an opt-in split-fp16 linear kernel for eligible B200 fp32 calls
  (`TM_LIN_TC=3`). Reuse angular factors in paired CUDA convolutions and
  evaluate large B200 basis derivatives with fp64 tensor cores (#929).

- Extend the automatic short ASE list trial on B200 to 64–511 atoms after
  256 eligible calls and use the conservative native motion check on small CUDA lists.
  Reduce repeated work in the SM100 single-element basis derivative and paired forward
  convolution, and group fp64 receiver spline loads (#929).
- Fuse density and ZBL repulsion on more B200 MPA-0 graphs, including
  smaller fp64 systems and wider fp32 or mixed neighbour lists (#807).
- Run native CV restraints, moving restraints and walls inside MD step graphs, including bias virials, protocol work and optional COLVAR output (#729).

- Record the Ice Lake CPU convolution tile experiment and its whole-call regression on MACE-OMAT-0 medium (#775).
- Add device collective variables for packed structures and PIMD centroids, including Cartesian and strain derivatives (#728).

- Add `Committee(..., affine=True)` to recover member predictions and their variance from fewer evaluations when the final readouts share a certified affine basis (#947).
- Skip the committee import when a single TurboMACE model starts an MD run (#896).

- Overlap B200 kernel loading with CUDA model file reads, defer JIT
  source generation on graph-only calls until evaluation on SM100 and
  improve locality in the CUDA hidden-basis fit (#896).

- On B200, reduce single-system CUDA NVE startup by computing the mass
  and kinetic sums directly with CUB and resetting step counters together
  (#896).

- Reduce the cost of the first spline table on B200. Eligible
  ten-input and 64-input radial layers use dedicated double-precision
  matrix products during CUDA setup (#896).

- Reduce first-use costs on B200 for fixed-cell, single-system NVE.
  Compute velocity checks and basic observables on the GPU and distribute
  the integrator step across blocks for larger systems. Keep eligible
  embedding and folded linear products on the device, reuse identical
  hidden projections and pack shared mixed weights there (#896).
- Accelerate eligible CUDA linear, readout and hidden-basis preparation
  on B200. Recheck cached spline grid sizes for multi-element models
  and report preparation timings with `TM_PROFILE=1` (#896).
- Avoid a fractional coordinate round trip in cached fixed-cell CUDA MD
  skin checks. Rounding can change at a rebuild boundary (#896).

- Speed up fixed-cell displacement checks and reuse CUDA search metadata
  when eligible automatic neighbour lists expire on SM100 (#880).
- Measure replay on physical trajectories and compare complete NVE runs
  through ASE and the native MD driver (#893).
- Tune fixed-cell SM100 NVT runs with Langevin or Bussi automatically.
  Keep thermostat updates and centre-of-mass handling unchanged. Set
  `TM_MD_NVT_TUNE=0` to retain the previous schedule (#893).
- Automatically tune eligible SM100 single-system NVE runs with infrequent
  logging. Select the initial skin from motion and request virials at
  output steps (#893).

- Reuse host Verlet lists through common translations and rigid cell motion when the remaining skin covers the relative atomic displacements (#948).
- Reuse packed host buffers for validated CUDA list hits and adapt the
  padding on short-lived small-system lists (#880).
- Recognise unequal ASE repeats, slab motifs and repeating defects on
  SM100. Group verified local environments in large static defective
  lattices when the compact graph is sufficiently small (#877).

- Reduce SM100 first-call latency for small CUDA transfers, medium and
  large neighbour lists, fp32 linears and mixed readouts (#882).

- Add opt-in `QuarticNVE` for qualified MPA-0 diamond Si and Ge systems on CUDA, with fixed-list and energy guards. Ordinary MD is unchanged (#780).

- Automatically reuse validated neighbour lists for eligible SM100
  `compute(atoms)` force calls. Pass `skin=0` to disable reuse (#880).

- Recognise larger repeated defect, surface and substitution patterns on
  SM100. Verify every coordinate after recovering a rounded orthorhombic
  cell vector (#877).

- Reuse a verified periodic basis across ordinary SM100 `compute(atoms)`
  calls. Recheck the full input before each evaluation (#877).

- Prepare strain scans directly on verified SM100 periodic bases and
  tighten the reach of fixed-background edges using the displacement
  bound of each endpoint (#877).

- Reuse the neighbour topology for verified repeated cells while a
  deformation bound permits it. Add CUDA `prepare_local_updates` for
  bounded motion in a fixed background (#877).

- Recognise repeated ASE cells, homogeneous deformations and shared basis
  updates in eligible B200 `compute(atoms)` calls. Disable with
  `TM_CRYSTAL_AUTO=0` (#877).

- Add `prepare_crystal_strain` for repeated homogeneous deformation of
  periodic CUDA crystals. A single reference graph covers a bounded
  range of compressions and shears (#877).

- Recognise decimal crystal lattices on CUDA when they reproduce the input
  geometry exactly. On SM100, try grouping regular crystals with a short
  species motif from the first call at 4,096 atoms and above (#788).
- `TrainableProgram(program, elements=[...])` trains only the per-element weight rows of the listed elements and
  exports the full program with the other rows unchanged. For MACE-OMAT-0 medium and three elements, trainable
  parameters, gradients and Adam's state shrink 12× (9.06 M → 0.75 M parameters), with the same training (#801).
- `turbomace.training.CompositionOffsets` fits per-element energy offsets to training residuals alone. It is
  rank-aware: only the composition directions the training set identifies are fitted, and compositions outside
  them are refused. `composition_counts` builds the composition matrix from a batch graph. The new
  `turbomace bench centred-energy` reproduces #805's comparison of total, centred, per-atom and force-only
  objectives on rMD17 (#805).

- `turbomace.training.centred_energy_mse`: an energy loss for fine-tuning on structures of one composition that
  leaves the energy offset free (the residuals' variance, unbiased for a batch drawn from `M` training structures),
  with a section in the training guide on calibrating the offset on the training data afterwards (#805).
- `PlumedBias(..., charges=...)` passes fixed atomic partial charges (elementary charges, one array per input) to
  PLUMED for actions that read them, such as `DIPOLE`. Net charges, non-finite values, wrong lengths and model-dependent
  charges are refused, the charges enter the restart identity, and an input that needs charges without them names
  `charges=` in its error (#854).
- `SurrogateSwapMonteCarlo` samples fixed-site swaps in blocks of cheap Metropolis steps on a frozen occupation energy
  (`ShellSurrogate`, fitted to a discarded pilot), with one corrected model energy per block. It is exact for any
  surrogate. On 256-atom CuNi it gave about 1.3–3× serial's effective samples per second; it is a study tool, not
  yet a recommendation (#794).

- `SwapMonteCarlo.run(local=True)` evaluates each swap's energy change from the atoms within two message-passing hops
  of the swapped sites, on a cached graph, instead of the whole cell. Decisions are those of full evaluations
  (near-threshold ones are rechecked with them). A swap costs 5.4× less at 19,652 atoms on 12 CPU threads, and 2.1× less
  at 42,592 atoms on a B200 (#774).

- `SwapMonteCarlo.run(prefetch=k)` evaluates up to `k` of a walker's next swap proposals in one model call
  and replays the serial chain, rewinding each random stream. `prefetch="auto"` chooses `k` from the run's
  acceptance and timings. On a B200, a mostly rejecting walker runs up to about 4× faster (#793).
- `readout_features` evaluates every structure's energy derivatives in one backward pass and sweeps the force
  derivatives by atom coordinate across a batch when that takes fewer passes than the readout weights
  (`orientation="auto"`). rMD17 features are 4.5–5.2× faster on a B200 and 11× faster on the CPU, with the same
  design to rounding (#804).

- `turbomace.readout_fit` fits a program's final linear readouts to energies and forces by ridge regression.
  The exact derivatives are cached once, one SVD serves every penalty, and the offsets are fitted only where the
  data identify them. The result is exported into a copy of the program. On rMD17 molecules it halves the test error
  of Adam on the same 144 weights of MACE-OMAT-0 medium (#803).
- The projected training path also packs each convolution instruction's Clebsch–Gordan entries into a dense table
  and forms the messages by one batched product per instruction. With #799's contraction, a MACE-OMAT-0 force-training
  step on a B200 is 9–21% faster and peaks 54–57% lower than the reference order. On the CPU it is 1.3–2.1× faster
  (#798).

- `TrainableProgram` evaluates the symmetric contraction by projecting the monomials onto the weight basis with a
  dense constant map, then applying each atom's weights. This replaces expanding every sparse coupling
  (`contraction="projected"`, the default; `"reference"` keeps the old order). Peak training-step memory falls by
  43–44% for small molecules and by 12% for 135-atom SrTiO₃ on a B200. CPU steps are 11–32% faster, with the same
  function to rounding (#799).
- `turbomace.training_graph.GraphedStep` records a whole force-training step (energies, forces, loss, backward,
  capturable optimiser) as a CUDA graph and replays it per batch. On a B200, MACE-OMAT-0 steps on ethanol batches
  run 2.3–4.9× faster than eager. `pad_edges` gives batches one edge count. `TrainableProgram.prepare_inputs` and
  `forward(..., inputs=)` skip the per-step host copies. The reference executor keeps its radial, transform and ZBL
  constants on the device rather than copying them each call (#802).
- `turbomace bench training-trace` shows what `loss.backward(inputs=trainable)` prunes from a force-training step
  on each PyTorch version, with a baseline for 2.3.1 to 2.9.1 (#800).
- Use exact integer counts and bases for commensurate supercells. Large diagonal
  repeats can no longer overflow and win the automatic plan by mistake (#1213).

- Preserve the three translational zero modes at Γ when symmetrising commensurate
  phonons with `acoustic=True`. Use the planner's reduced fractions for phases so
  reciprocal lattice shifts give the same matrices (#1212, #783).

- `turbomace.phonons.CommensuratePhonons` computes phonons at selected commensurate wave vectors, each in the smallest
  supercell that contains its phases (`commensurate_supercell`), grouped by shared cells and symmetry, with a
  diagonal cell when that is cheaper (#782). Each cell evaluates only its distinct displacements, and rotations that
  exchange isotopes or atoms with different model inputs do not relate wave vectors (#1061).
- `turbomace.bloch` gives exact force constants and phonon energies at any wave vector from the primitive cell's
  graph. Message passing carries the Bloch phase of each edge's lattice translation, so no supercell is needed. It
  matches supercell Hessians to 1e-14 eV/Å² at commensurate wave vectors, and supercell phonons converge to it
  (#783).
- `turbomace.optim`: `hybrid_optimizer` trains a `TrainableProgram` with Muon on its hidden channel matrices (one
  per element for element maps, batched over equal shapes) and Adam on the other weights. `parameter_roles` assigns
  the roles from the program's data flow (#806).

- Recreate the five A100 benchmark structures with `bench.compare_native --case`
  and control the warm-up duration and first engine with `--burn` and `--first` (#807).

- Share the fp64 density reciprocal across output channels on full B200
  matrix tiles for eligible calls from 4,096 atoms (#807).

- Specialise the first convolution for large single-element B200 graphs
  and combine fp64 reverse reductions. Support independent spline grids in all three precisions
  for experimental split MPA-0 medium exports with `TM_GRID_STEPS=3` (#807).

- Reuse shorter neighbour lists in dense, nearly stationary CUDA ASE
  calculations with 512 to 1,023 atoms on B200 after 256 eligible calls (#807).

- Add an optional fixed interval budget for single-pair MPA-0 medium spline
  tables on B200 in fp32, mixed and fp64 (`TM_GRID_STEPS=3`, #807).

- Avoid a second compilation on the first mixed calculation for eligible B200
  models such as MP-0 and MPA-0 medium (#807).

- Extend one-block-per-atom density contraction to 128-channel fp64 models on B200 (#807).

- Reuse fp32 spline coefficients and pair channel sums for large ordered mixed
  forward convolutions on B200. This can change mixed rounding (#807).
- Keep the fp64 scalar-input convolution kernels on B200. NVRTC 13 gives their
  receiver an 8-byte stack frame, which was read as a register spill: the
  general kernels ran instead, and the forward lost its launch bounds (#842).
- PIMD with a PLUMED bias (the host bias path) now fails a walker whose model
  force runs away (above 1e4 eV/A) at that step, as the device biases do; a zero
  skin rebuilds once per step instead of looping; and under a barostat a
  non-finite PLUMED virial fails its walker (#847).
- PLUMED-biased PIMD keeps every PRINT row across restarts from checkpoints on
  which no PLUMED action ran (a FLUSH is added for checkpoint steps); a fresh
  run moves an earlier run's COLVAR continuation record to PLUMED's backup with
  the file; and files a run writes are compared by resolved path, within and
  across walkers, and may not be inputs (#848).
- `umbrella_pmf` and the umbrella isotope analysis check that a window template
  applies exactly the harmonic restraint they rebuild (one `RESTRAINT` on the
  printed CV with `AT={AT} KAPPA={KAPPA}`, no slope or other bias, units of
  A and eV, and fs for the isotope analysis), for new windows and for run
  directories, and refuse others;
  `umbrella_pmf(..., bias=...)` analyses windows sampled with another bias
  (#849).
- `bench.plumed_metad_grid` (`turbomace bench plumed-metad-grid`) measures direct against gridded one-dimensional
  PLUMED METAD at fixed histories: deposition, restart and evaluation cost, energy and force differences and the
  grid boundary (#851). Results for 15 December are in [`bench/baselines/plumed-metad-grid-2026-12-15.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/plumed-metad-grid-2026-12-15.md).
- `bench.plumed_walkers` (`turbomace bench plumed-walkers`) times PLUMED's per-step cost in `pimd` across walkers,
  beads and devices against the device `DistanceRestraint`, with passthrough inputs, PRINT and METAD variants (#851).
  Results are in [`bench/baselines/plumed-walkers-2026-12-15.md`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/plumed-walkers-2026-12-15.md), with B200 rows: about 20 µs per walker on both devices,
  plus about 0.1 ms per step on CUDA for the copies and synchronisation.
- Passthrough PLUMED inputs may use `ENERGY` in one-bead PIMD runs. TurboMACE passes the model's energy, forces and,
  under a barostat, dE/dstrain, and keeps only PLUMED's added part, so a bias `B(U)` adds `dB/dU` times the model
  force once. Several beads still raise, with the reason. `evaluate_with_model` overrides may take `virial=` (#854).
- `PlumedBias(inputs, policy="passthrough")` gives PIMD's PLUMED inputs to the kernel unchanged (#850, first
  stage), so INCLUDE, torsions, walls, grids and the kernel's modules run outside the managed subset. Its errors
  name the walker and the input. TurboMACE checks distinct inputs and logs and the top-level FILE= paths, takes no
  snapshot and runs no bootstrap step, and resumes a checkpointed passthrough run only with `continuation=True`
  (PLUMED's restart). Managed inputs and their checkpoints are unchanged, and `kernel=` accepts a path object.

- Register `turbomace bench spline-shells` and `turbomace bench split-radial`
  for the MPA-0 radial grid experiments (#807).

- Reuse spline locations from the B200 MPA-0 packed density pass in
  convolution. The forward pass now orders short rows within a warp (#807).

- Specialise packed B200 density and repulsion kernels for MPA-0 in fp32,
  mixed precision and fp64. Use the prepared ZBL pair table directly for
  a cutoff exponent of five. Fuse the same operations on eligible
  medium cells with the experimental split export (#807).
- Reduce first-call work on B200 by copying only the spline columns needed
  for eligible first-layer fits and reusing identical MPA-0 knot evaluations.
  Parallelise large per-element density matrix products during CUDA setup (#807).
- Allow `TM_GRID_STEPS=2` to reduce B200 fp64 table storage for single-pair
  MPA-0 medium at the original tolerance (#807).
- Skip redundant species reads for single-element B200 MPA-0 calls using
  packed density tables (#807).
- Pack both MPA-0 density columns for B200 fp32, mixed and fp64 calls from
  4,096 atoms when the spline budget permits (#807).
- Simplify row indexing in the fused B200 symmetric contraction for
  128-channel fp32 and mixed density models (#807).
- Increase parallelism in the mixed forward convolution for eligible 48–96
  atom A100 graphs without changing the compact spline arithmetic (#810).
- Reuse scaled activations across 128 output columns in eligible mixed linear
  layers on A100 from 1,536 atoms (#810).

- Share the activation split across 64 output columns for eligible mixed basis
  products on A100 from 512 active rows (#810).

- Add opt-in CPU fp64 spline preparation for the distance ranges in use.
  Check every graph and extend coverage before evaluating new distances (#789).

- Specialise 128-channel mixed matrix products on B200 when the existing automatic
  schedule selects a 128-column tile. Keep the same per-row scales and sum order (#810).

- Keep the small-row mixed linear kernel through 768 atoms on A100 and B200
  above 64 edges per atom on average to limit rounding error on compressed cells (#810).

- Reduce host work when checking a cached neighbour list for small displacements in
  a fixed periodic cell. The skin and rebuild threshold stay the same (#777).

- Schedule fp32 and fp64 forward convolutions by channel across nearby receivers
  on eligible A100 graphs of 2,048–32,768 atoms (#787).

- Reuse density spline lookups within eligible A100 fp32 and mixed MPA-0 calls (#807).
- Let two warps share the density and ZBL pass on smaller B200 graphs and reuse fp32 and mixed spline locations within each call (#807).

- On A100, process density and ZBL repulsion together using two warps per receiver for eligible MPA-0 calls through 768 atoms and from 1,536 to 4,096 atoms (#807, #810).

- On A100, tune forward and receiver splits for medium fp32 and fp64 graphs and
  reuse input fragments in 128-channel mixed products. Extend automatic CUDA graph
  replay through 4,096 atoms for eligible fp32 and mixed calls. Align MPA-0
  spline rows, reuse spline intermediates in atomic receivers and group large
  three-element basis kernels by sender species (#807, #808, #809, #810).

- On B200 with CUDA 13, pair independent harmonic accumulations in eligible forward and reverse first-layer basis kernels for fp32 and mixed precision (#809).

- On B200, pair independent fp32 channel contractions in eligible forward convolutions and align the mixed MPA-0 receiver table within the existing spline budget (#807).

- On NVIDIA A100, use large matrix kernels from 256 atoms for eligible mixed
  layers and split the backward convolution over two blocks per receiver for
  eligible fp32 and mixed graphs. Deterministic mode keeps its previous
  schedules (#808, #810).

- Reuse CUDA host launch arguments for stable device graphs. Eligible single-system
  replays can write energy, forces and virial directly to pinned host memory on
  A100 through 768 atoms in fp32, mixed and fp64 and on B200 through 1,280 atoms in all three precisions.
  Specialise complete 128-channel fp32 matrix products on A100 and reuse input tiles
  across more columns on B200 (#808).

- On B200, split eligible fp32 and mixed forward convolutions over four warps
  above four and through six rows per SM (#807). Specialise small 128-channel
  products with partial rows, extend eligible small fp32 linears to 1,024 atoms (#776) and adjust backward work for dense and
  irregular neighbour lists (#810).

- CUDA exact grouping now handles 512–1,048,576 atoms and 511 distinct nonzero
  magnitudes per axis. On SM100 the automatic trial starts after eight unchanged
  calls for systems below 4,096 atoms. Grouped forces can share one output
  transfer with energy and virial (#788).
- On B200, specialise partial fp32 and fixed-width mixed first-layer products
  (#776), reuse fp64 spline intermediates in the atomic receiver (#809) and
  stage each paired fp32 or mixed receiver record with its harmonics (#810).

- Pair columns in small B200 fp32 products and eligible forward convolutions, specialise grouped fp64 products with partial rows and reuse paired fp64 spline coefficients during forward convolution (#808, #763, #787).

- Speed up the first CUDA evaluation by reading adjacent spline columns together and transposing the coefficients used to check the first-layer basis (#776).
- Reduce B200 fp64 receiver instructions and reuse ordered compact spline records in large mixed forward convolutions (#809, #810).

- Speed up B200 inference with paired fp32 operations in grouped matrix products and convolution receivers, reuse ordered spline records in the forward pass, and reduce the cost of virial sums and geometry checks (#763, #787, #807, #808).

- On SM100, align eligible MPA-0 spline rows, fuse more density and ZBL evaluations, and specialise mixed and fp64 linears near 512 atoms. The automatic CUDA path can pair fp64 and mixed convolution channels, pack receiver records and capture eligible mixed graphs after four warm calls (#807, #808, #809, #810).

- Added opt-in grouping of independent phonon and vibration displacements and automatic local CUDA fp64 evaluation for eligible constrained relaxations.
- For dense CUDA structures with small displacements at fixed cell, the ASE calculator can try a shorter neighbour list and return to the original list when needed (#809).

- The CUDA ASE calculator can enter the counts-only path before building a full list. Tiled host offload can stream eligible forward values with `TM_H_STREAM_FWD=1`.
- Eligible serial CUDA sender reductions now preserve the unchunked summation order across receiver chunks.

### Added

- `pair_style turbomace` prints the version and commit of libturbomace_lammps in the LAMMPS log, for example
  `TurboMACE 0.1.1 (commit a87ada76)`, with `modified` for a source tree with uncommitted changes. The LAMMPS C API
  gains `turbomace_lammps_build` (outside the table, whose version is unchanged).
- Domain decomposition on the CPU: `DomainSystem`, `md(domains=)` and `relax(domains=)` run one gloo process per
  domain, typically one per socket (`init_from_slurm("gloo", device="cpu")` and a CPU model), including polar and
  MACELES models. On one node the halo moves through shared memory (`TM_DD_SHM=0` keeps gloo). On two 48-core
  sockets this is 2-6% faster than one process from 32,000 atoms to 1 million; below about 10,000 atoms per rank
  it is slower, and `md`/`relax` warn (#577).
- `turbomace.committee.mean_model(models, weights=None)` and `Committee.mean_model()`: a committee whose members share
  their trunk (the heads of one multi-head model, or fine-tunes of one readout) compiles into one program that returns
  the weighted mean energy, forces and virial in a single call. The members' readouts are joined into one wider
  readout. A100, MACE-OMAT-0 medium, 8 heads: 7.5-7.9x faster than eight calls and averaging (SrTiO3 20,480 atoms,
  fp32 239 -> 30 ms), equal to rounding in fp64. Members whose trunks differ are refused (#791).
- Validate compiled committee means against direct member averaging along NVE trajectories and benchmark trained multi-head models (#946).
- CUDA `precision="mixed"` (LAMMPS `precision mixed`): the fp32 engine with its linears and first-layer basis
  products on fp16 tensor cores, each operand split into two fp16 halves, with the rounding bias corrected. Errors
  against fp64 stay at fp32 level (MACE-MP-0: forces 8.9e-7 relative, energy 1.0e-7 eV/atom; see
  docs/accuracy.md). ASE calls on an A100 are 11-12% faster than fp32 from 4,096 atoms: MACE-MP-0 Si 32,768 atoms
  26.9 -> 23.7 ms, BaTiO3 20,480 atoms 24.8 -> 22.0 ms. `TM_LIN_TC=0` keeps it off tensor cores (#746).
- CUDA `TM_CONV_BWD_FUSE=1` (the default since, see Changed): the first layer's basis-path conv backward turns each edge's dE/dY and dE/dr
  into dE/dvec itself (generated `sph_dvec_g`), so its rows are neither zeroed nor read back; `=2` also fuses the
  layer-2 receivers (slower: +0.26 ms fp32, +0.6 ms fp64 there). MACE-MP-0 BaTiO3 20,480 atoms on an A100, kernel
  sum: mixed 19.71 -> 19.49 ms, fp64 43.76 -> 43.58 ms; rounding-level change, deterministic mode reproducible (#746).
- `TM_CONV_BWD_FUSE`: a call where no conv fuses (below the basis path's size) keeps the rows' path (#746); its test expects that.
- CUDA: the K-form conv receivers add each warp's dE/dY and dE/dr sums with atomics instead of a block-wide
  partial-sum ring (`TM_RECV_WARP_ATOMIC=0` restores it; not in deterministic mode). MACE-MP-0 BaTiO3 20,480 atoms,
  A100: receiver 19.35 -> 18.10 ms fp64, 8.18 -> 7.67 ms mixed; rounding-level change (#746).
- CUDA fp64 K-form receivers stage 128 edge records per barrier pair (was 32; `TM_RECV_STAGE`): BaTiO3 20,480 atoms
  MACE-MP-0, A100, 18.15 -> 17.76 ms; same bits (#746).
- MACEField models run over domains (`md`/`relax` with `domains=`) and in LAMMPS (`pair_style turbomace`) on CUDA,
  with the structure's field applied on every rank; polar models still refuse a nonzero field under `domains=` (#641).
- Replica exchange in `turbomace.md` reports the exchange balance per neighbouring pair of the ladder. At equilibrium
  the uphill attempts' acceptances sum to the number of downhill attempts. `result.exchange` gains `downhill`,
  `uphill_acceptance` and `balance_z` (block errors), and a `TurboMACEWarning` flags a pair beyond `|z| > 6`. The sums
  are device state with no host sync: about 0.3 ms of host time per attempt on CUDA, and under 1% at the default
  interval of 100 steps. Path-integral replica exchange reports the same per walker pair in
  `PIMDResult.exchange_balance`, kept across checkpoint restarts (#736).

### Changed

- CUDA on SM100 stages compact mixed convolutions on eligible mid-sized graphs (#810),
  reuses receiver memory for 64 fp32 edge records (#807), packs single-species basis
  reductions (#808) and uses complete fp64 tiles with grouped linears up to 32,768 atoms (#763).
- On SM100, complete single-term fp64 linears with 128 input and output
  channels pipeline four chunks of the reduction at a time (#763).
- CUDA limits first-layer basis products to the current species and caches
  them across changes of composition (#764).
- CUDA accepts a positive `compute(atoms, skin=...)` for one structure, including
  cell changes. The fast path retains integer periodic images on device (#777).
- CUDA automatically groups eligible unchanged MP-0 and MPA-0 crystal graphs on
  SM100. `device_graph(graph, repeated=False)` disables grouping and `True` tries
  grouping immediately. Native CUDA kernels check inputs, construct the rows
  and reconstruct the full force and site-energy arrays. Exact displacements
  can now have arbitrary scales within the component dictionary limit (#788).
- On SM100, reduce shared storage on full fp64 linear tiles (#763), align
  MPA-0 spline rows and fuse eligible density and ZBL sums (#807), and reuse
  mixed-precision operands across each warp with CUDA 13+ (#810).
- CUDA on SM100 schedules large fp32 forward convolutions by channel slab (#787),
  packs harmonic loads for eligible atomic receivers (#807), and groups first-layer
  basis work by sender species in the forward and backward passes (#809).
- CUDA schedules fewer convolution blocks for eligible 128-channel graphs on SM100 (#808).
  Mixed-precision linears with complete K tiles and the default rounding correction skip tail handling (#810).
  See [B200 measurements](docs/performance.md#single-call-timing-on-b200) for timings with and without forward staging.

- **Linux arm64 builds use the packed CPU linear kernel by default** (`TM_LIN_KERNEL`), as the x86 builds with FMA
  already do; Apple arm64 keeps Accelerate. The OpenBLAS path cuts each linear layer into tasks for 8 threads
  whatever the thread count (so that its rounding does not depend on it), which leaves threads idle at higher
  counts; the kernel's tasks follow the thread count. fp32 results change at rounding level (about 4e-8 eV per atom
  over 20 MD steps); `TM_LIN_KERNEL=0` restores OpenBLAS.
  - Grace, LAMMPS, c-LLZO 1536 atoms, ms per step, kernel against OpenBLAS (job 6000986): MACE-MP-0 medium fp32
    -0.4% at 18 x 8 ranks x threads, -1.3% at 4 x 36, -24.3% at 1 x 144; fp64 -0.5%, -1.7%, -29.2%; MACE-MPA-0
    medium fp32 -0.5%, -1.6%, -26.0%; fp64 -1.1%, -3.4%, -31.8%.
  - Apple M-series, 8 threads, 1536 atoms: the kernel was 8-12% slower than Accelerate per call, so the default
    there is unchanged.
- Relaxation: `RFO` and `TrustRegionQuasiNewton` solve each step in the subspace of the BFGS updates (k + 1 rows for
  k accepted directions) instead of diagonalising the dense 3N-row Hessian; the steps are the same up to rounding,
  and the dense step remains for small systems, a full basis and `TM_RELAX_SUBSPACE=0`. MACE-OMAT-0 medium, CPU
  fp64, 4 threads: Si 512 atoms relaxes to fmax 0.01 in 2.7 s instead of 8.5 s (same 33 steps), SrTiO3 135 atoms
  0.89 -> 0.74 s (#781).
- Preserve the dense-solver fallback for RFO and trust-region relaxations when a batch changes size (#945).
- CPU spline tables: the grid search rejects a trial grid when the first and last of its sampled intervals already
  fail the tolerance, before evaluating the rest (`TM_GRID_PROBE=0` restores the full check). Accepted grids, tables
  and results are bit-identical; the search evaluates 19% fewer MLP rows (fp64 161,665 -> 130,430). Ice Lake,
  first call: 11-17% faster at 1 and 4 threads (NaCl 216 atoms fp64, 4 threads, 944 -> 782 ms) (#790).
- CPU (Python and LAMMPS): the lowering composes linear chains in float64 before the engine is built, as CUDA does
  since #746: the embedding's linear into its table, the message linear through the density division, a plain
  linear into its linear readers, and the narrowing readout linear across the add (MACE-OMAT-0 medium: 25 -> 21
  ops). Ice Lake, 4 threads: fp64 3.9-4.8% faster per call (Si 8,000 atoms 1,226 -> 1,168 ms), fp32 2.6-3.8%.
  Results change at rounding level; `TM_LIN_FOLD=0` restores the previous program (#771).
- CUDA (#746): `TM_CONV_BWD_FUSE=1` is now the default: the first layer's basis-path conv backward adds each edge's
  dE/dvec itself instead of writing dE/dY and dE/dr rows for the dE/dvec pass (A100 bench, BaTiO3 20,480 atoms 1.0-2.5%
  faster per call, Si 32,768 0.1-0.6%). Forces, virial and deterministic-mode results change at rounding level;
  `TM_CONV_BWD_FUSE=0` restores the previous bits. `=2` (the layer-2 receivers too) stays opt-in and is slower.
- CUDA `precision="mixed"` (#746): `TM_MX_K32=1` (the split-fp16 linears' rows scaled per 32-wide K chunk) and
  `TM_MX_H16=2` (the layer convolutions' forward on the compact fp16 spline table) are now the defaults: A100 native
  calls, MACE-MP-0 BaTiO3 20,480 atoms 20.12 -> 19.20 ms, MACE-MPA-0 21.40 -> 20.50 ms; largest force error against
  fp64 3.6e-6 eV/A (was 3.0e-6), below symmetrix float32-mixed's 5.0e-6. Mixed results change at rounding level;
  `TM_MX_K32=0 TM_MX_H16=0` restores the previous bits. fp32 and fp64 are unchanged.
- CUDA fp32: the layer-2 backward adds dE/dH with atomics by default, about 2 ms faster per call at 20,000 atoms;
  results then vary in the last bits between runs. `TM_DETERMINISTIC=1` restores identical runs; fp64 unchanged
  (#757).
- CUDA fp64: the layer-2 backward adds dE/dH with atomics by default too, about 3 ms faster per call at 20,000 atoms
  (BaTiO3 20,480 on an A100: 53.5 -> 50.6 ms MACE-MP-0, 59.5 -> 56.1 ms MPA-0); results then vary in the last bits
  between runs. `TM_DETERMINISTIC=1` keeps identical runs (the fixed-point sums of #766) (#746).
- CUDA fp32: linears and the first-layer basis path's backward products no longer use TF32 tensor cores by default.
  From 4,096 atoms their truncating sums raised the error against fp64 (MACE-MP-0 Si: energy 2x, stress 8x;
  MACE-MPA-0 BaTiO3: energy 30x, stress 2.5x). `TM_LIN_TC=1` and `TM_REX_TC=1` restore them, 6-8% faster per call there (A100,
  ASE, Si 32,768 atoms: MACE-MP-0 26.9 -> 25.1 ms, MACE-MPA-0 31.5 -> 29.1 ms) (#746).
- CUDA fp32: the first layer's species input is a per-species float64 table rounded once (`TM_LIN_EMBED`, as in
  fp64), not a GEMM. Against fp64 from 4,096 atoms: MACE-MP-0 stress error 6-8x lower (Si) and MACE-MPA-0 BaTiO3
  energy error 10x lower; MACE-MPA-0 Si energy error 1.7e-8 -> 7e-8 eV/atom and BaTiO3 stress error 8e-8 -> 3e-7,
  all within symmetrix's fp32 stress and force errors. `TM_LIN_EMBED=0` restores the GEMM (#746).

### Performance

- **The Metal convolution backward is fused by default**: the receiver pass also stores the gradient for each edge,
  so the sender pass sums those instead of reading the receivers' gradients again for every edge. The per-edge
  gradients are computed in a second pass over the paths; computing them in the first pass made the receiver pass four
  times slower on an M1 Pro. MACE-MPA-0 medium at 1,536 atoms is 11-13% faster on an M1 Pro and 21-24% faster on an
  M4 Pro; from about 100 atoms down it is level, except a 52-atom cell on the M4 Pro, which is 0.1 ms (9%) slower.
  The per-edge gradients take 242 MB at 1,536 atoms; above 1 GiB the sender pass gathers as before. `TM_FUSE=0`
  keeps the unfused backward.
- **Metal keeps one copy of the radial spline tables**: the builder writes the float32 rows straight into the Metal
  buffer, instead of a float64 host table that was converted and then kept. The results are bit-identical.
- **Metal uses quintic radial spline tables when the cubic ones exceed `spline_mem_budget`**, instead of falling back
  to the exact radial MLP. They meet the same `spline_tol` in less memory, so models with many element pairs keep
  tabulated radials. The exact MLP is used only when neither fits. `TM_METAL_QUINTIC=1` always uses the quintic
  tables and `=0` never does.
- **Each radial group starts a new 16-column chunk in the interleaved fp32 CPU spline rows**, so the tiled CPU
  convolution reads whole vectors from every group. MACE-MPA-0's density blocks put one-column groups at columns 512
  and 1793, which placed its layer-2 group at column 513 and sent that layer's forward to the per-edge path; it now
  takes the tiled kernel. Models whose groups already start on a chunk, such as MACE-MP-0, are unchanged. Results
  are bit-identical; `TM_SPLINE_ILV_PAD=0` keeps the columns in order.
  - Grace, LAMMPS, c-LLZO, MACE-MPA-0 medium fp32, ms per step (job 6002744): 41,472 atoms -3.5% at 4 x 36 ranks x
    threads and -3.8% at 18 x 8; 1,536 atoms -3.0% at 18 x 8 and -4.1% at 4 x 36.
- **The CPU engine orders the atoms of graphs without a halo along a Morton curve** within each system and species
  from 3,072 atoms (`TM_MORTON_MIN`), as the CUDA engine does from 16,384, using the positions of `compute()` or of
  the drivers' `prepare_graph`. Results change at rounding level only and per-atom outputs follow caller order. A
  continued CPU MD run of that size agrees with an unbroken one to rounding instead of bit for bit. `TM_MORTON=0`
  keeps input order. The LAMMPS interface keeps LAMMPS's own order.
  - 2 x EPYC 9354 (Genoa), Python, c-LLZO, MACE-MPA-0 medium fp32 (job 96621), per call at 32 and 64 threads: 3,072
    atoms -17.8% and -30.0% in shuffled order, -7.7% and -23.2% in the file's order; 12,288 atoms -16.6% and -32.8%
    shuffled, -10.0% and -16.7% in the file's order.
  - The same machine, model and threads, Li6PS5Cl at 3,328 atoms (job 96668): -10.4% and -29.6% in shuffled order,
    -1.5% and -2.6% as a repeated cell.
  - Grace, Python, c-LLZO, MACE-MPA-0 medium fp32 (job 6008786), per call at 72 and 144 threads: 6,144 atoms in
    shuffled order -6.5% and -7.6%, in the file's order within 1%; 12,288 atoms -17.2% and -19.7% shuffled, -2.8% and
    -5.5% in the file's order.
  - Grace, Python, c-LLZO, the same model at 41,472 atoms (job 6005180): atoms in shuffled order, -12.8% per
    call and -12.9% per MD step at 72 threads, -14.9% and -20.8% at 144; in the file's order, -0.5% and -3.9% per
    call.
- **LAMMPS on the CPU keeps one copy of the spline tables per NUMA node** instead of one per rank. After the first
  step the ranks of each NUMA node open an MPI-3 shared-memory window, one rank copies its table rows in, and each
  rank adopts the shared rows only if they are byte-identical to its own, then frees its copy. Ranks bound to more
  than one NUMA node share among themselves; ranks with no atoms, local or ghost (in a slab's vacuum), take no part
  (job 6001435). Results are bit-identical; `TM_SHARE_TABLES=0` keeps a copy per rank.
  The LAMMPS C API gains `turbomace_lammps_table_buffers` and `turbomace_lammps_adopt_tables` (CPU table version 2).
  - Grace, c-LLZO 1536 atoms, 18 x 8 ranks x threads, ms per step (job 5995875): MACE-MPA-0 medium fp32 -22.8% and
    fp64 -20.8%, MACE-MP-0 medium fp32 -6.5% and fp64 -8.2%, MPA-0 fp32 at 41,472 atoms -19.9%; 3.4-7.8 GB less
    memory per node. Table checksums were identical on all 18 ranks (job 5995499).
- **fp32 CPU spline table rows are interleaved**: each row stores its columns in chunks of 16 as `[A, B, C, D][16]`,
  so a column's four coefficients share one 64-byte line instead of sitting in four arrays a row apart. Values and
  arithmetic are unchanged: results are bit-identical. `TM_SPLINE_ILV=0` keeps the old layout.
  - Grace, LAMMPS, c-LLZO 1536 atoms, fp32, ms per step: MACE-MP-0 medium -13.6% at 18 x 8 ranks x threads and
    -4.6% at 1 x 144, MACE-MPA-0 medium -12.4% and -2.3%, with 16-byte vectors (job 5994848). With the spline
    tables also shared between ranks: MP-0 -8.6% and -4.7%, MPA-0 -5.3% and -4.4% (job 6001080).
  - Apple M-series, 8 threads: MPA-0 2-4% faster, MP-0 within the spread. fp64 is unaffected.
- **The fused CPU conv backward does each paired edge in one pass.** Edge e = (n <- s) and its reverse edge e' =
  (s <- n) share their weights, and every output of e' (dE/dY, dE/dr and the sender term dE/dH[n]) comes from the
  adjoint of its receiver s. Node n's task now does e' whole, from one sum per hub (`op_block`), in place of the
  receiver kernel for e and the sender term for e', which contracted against two different adjoints. Each output
  keeps one writer in a fixed order, so results do not depend on the thread count; against the previous path they
  change at rounding level (fp32 forces by at most 1.7e-7 eV/A, fp64 by at most 9e-16; energies identical). Edges without a
  paired reverse edge (senders that are another rank's ghosts) keep the receiver kernel and the residual sender
  pass. `TM_CONV_ONEPASS=0` restores the previous path.
  - Grace, c-LLZO, fp32 (jobs 6001482 and 6001783): Python, 1536 atoms, 36 threads, the layer-2 conv backward -27%
    (MACE-MP-0 medium) and -25% (MACE-MPA-0 medium), the whole call -14.6% and -11.9%; MPA-0 at 41,472 atoms
    -11.4% per call. LAMMPS, MPA-0 at 41,472 atoms: -8.2% per step at 4 x 36 ranks x threads and -8.3% at 18 x 8;
    MP-0 at 1536 atoms: -5.8% at 1 x 144, -5.4% at 4 x 36, -3.1% at 18 x 8, where 40% of the layer-2 edges are
    paired.
- **LAMMPS on the CPU sends each layer input's halo in one message** instead of messages of at most 256 columns,
  so a 512-column layer input (MACE-MP-0 and MACE-MPA-0 medium) takes one exchange round instead of two. `chunk N`
  still limits the message width; GPU runs keep 256.
  - Grace (GCC 13), c-LLZO 1536 atoms, MP-0 and MPA-0, fp32 and fp64, 18 x 8 and 4 x 36 ranks x threads: 0.6-1.6%
    faster per step (halo time -0.07 to -0.21 ms), results bit-identical (job 5999862). The new default times as
    `chunk 512` (job 5999869).
- **The packed CPU linear kernel writes blocks that no path feeds with one fill** (zeros, plus the bias if any)
  instead of tile by tile, with the same values. Such blocks are a skip connection's higher-l outputs: 384 of the
  512 output columns of MACE-MP-0 medium's layer-1 skip, which took 3x as long as with OpenBLAS on Grace (job
  6000438). Results are bit-identical.
  - Grace, LAMMPS, c-LLZO 1536 atoms, `TM_LIN_KERNEL=1`, ms per step (job 6000986): MP-0 fp32 -2.0% at 18 x 8
    ranks x threads, -1.4% at 4 x 36 and -1.5% at 1 x 144; fp64 -1.9%, -1.4% and -1.4%. MACE-MPA-0 medium has no
    such block and is unchanged. OpenBLAS runs (the default on arm64) are unchanged.
- **CPU kernels on arm64 use 16-byte vectors** (4 floats or 2 doubles) instead of 32-byte ones; x86-64 builds keep
  32 bytes and are unchanged.
  - GCC has no arm64 register for a 32-byte generic vector and kept the kernels' accumulators in stack slots,
    copying each one through the stack every iteration: the receiver kernel `recv_block<1, 7>` ran 193
    instructions per 8 channels at 32 bytes and 60 at 16, for the same 32 floating-point operations.
  - Grace (GCC 13), LAMMPS, c-LLZO 1536 atoms, ms per step, 18 ranks x 8 threads and 1 x 144 (best of two
    interleaved runs against the same source built with `TURBOMACE_SIMD_BYTES=32`; job 5993893):
    - MACE-MP-0 medium: fp32 -26.3% and -16.3% (17.76 -> 13.09 ms at 18 x 8), fp64 -23.5% and -16.0%;
    - MACE-MPA-0 medium: fp32 -16.0% and -12.2%, fp64 -17.5% and -14.7%;
    - MPA-0 fp32 on 41,472 atoms, 18 x 8: -15.6%;
    - LAMMPS potential energies identical between the two builds.
  - Apple M-series (Apple Clang, which kept the 32-byte accumulators in registers), 8 threads, 1536 and 6144
    atoms: level in fp64 and level to 6% faster in fp32 (MPA-0 fp32 -6.1% and -4.9%; differences under about 2%
    are within the spread).
  - Results on arm64 change at rounding level (the lane count sets the order of the reductions): forces by at
    most 6e-8 eV/A against the 32-byte build, the same error against fp64 with exact radials, still the same
    bytes at any thread count.
  - The width depends only on the architecture, so every file of a module (C++, CUDA host, Objective-C++)
    agrees. The kernels have the same names at every width, and a module built with two widths gave wrong
    results (a Mac build with `-DTM_SIMD_BYTES=16` in the C++ flags only: the Objective-C++ Metal file kept
    32-byte copies of the CPU kernels, and fp64 energies came out NaN for channel counts that are a multiple of
    4 but not of 8). The new CMake option `TURBOMACE_SIMD_BYTES` sets the width for every language.
  - The packed-weight linear kernel (`TM_LIN_KERNEL=1`) keeps 12 accumulator registers at 16 bytes (two vectors
    per row).
  - `test_cpu_conv_tile_bit_identical` checks the per-edge fallback on a 5-channel model, which is not two whole
    vectors at either width; the 12-channel model is now tiled in fp64 on arm64.
- CUDA mixed (#746; default since, see Changed): `TM_MX_K32=1` gives the split-fp16 linears one row scale and fragment per 32-wide K
  chunk (bias correction +2 ulp, `TM_MX_FIX`), and the compact fp16 spline rows (`TM_MX_H16`) run their forward
  two channels per thread. With `TM_MX_K32=1 TM_MX_H16=2`, A100 native calls, MACE-MP-0 BaTiO3 20,480 atoms
  20.12 -> 19.20 ms, MACE-MPA-0 21.40 -> 20.50 ms; errors against fp64 stay below symmetrix float32-mixed's.
- CUDA (#746): the small-row linear kernel stages shorter K chunks for wide linears of ~512-atom graphs (`TM_LIN_SMALL_SK`, `TM_LIN_SMALL_DB`; same bits), and one launch computes dE/dvec, the virial and the forces of a single system (`TM_TAIL_FUSE`; same bits).
- CUDA fp32 and mixed, MACE-MPA-0: the symmetric contraction's tree kernels divide the density block's linear output
  by a rho + b as they read it, forward and backward (`TM_SYMCON_DIVF`), so the separate node_div pass after the
  cuBLAS product goes: about 0.35 ms less per call at Si 32,768 atoms and 0.2 ms at BaTiO3 20,480 (A100, nsys).
  Same bits. Off by default in fp64, where the linear already scales in its own kernel; `TM_SYMCON_DIVF=1` turns it
  on there (#746).
- CUDA, MACE-MPA-0 (ZBL pair repulsion) above 4,096 atoms: the ZBL energy and dV/dr are evaluated in the density pair's
  `k_edge_sum2` forward launch (`TM_ZBL_ES`, same bits) and its backward term added in the pair's backward launch
  from the stored dV/dr (`TM_ZBL_BWD_ES`); fp32 engines evaluate the potential in float arithmetic (`TM_ZBL_F32`) and
  the double one forms u^p by multiplications with r / a once (`TM_ZBL_FAST`). ZBL plus density kernels per call (A100, nsys):
  fp32 Si 32,768 atoms 175 -> 132 us, BaTiO3 20,480 269 -> 170 us; fp64 219 -> 170 us and 312 -> 206 us. The last
  three change forces at rounding level (MPA-0 BaTiO3 fp32 2.4e-7 relative, against 1.5e-6 from fp64; fp64 7.5e-16);
  each is on by default and `=0` restores the earlier bits (#746).
- CUDA, graphs of up to 256 atoms: the last contraction's kernels also run the fused readout (`TM_SYMLIN`; 0 off,
  2 every size), two launches fewer per call: MACE-MP-0 Si 64 atoms 325 -> 320 us fp32, 423 -> 408 us fp64.
  Same bits (#746).
- CUDA: when the readout is the graph's last op and its buffers allow it, its forward also runs its backward in the
  same launch (`TM_RO_FB`, same bits; the planner keeps the readout's inputs alive to the backward, #746).
- CUDA native calls: the conv gather-overflow flags come back with the outputs, one sync instead of two per call;
  a flagged call is computed again (`TM_GX_DEFER`, same bits, #746).
- CUDA native calls (`compute_graph` on a device graph): the per-call host path reads its switches through a
  cached `os.environ` lookup and builds the engine's arguments once per record, about 4 µs less per call (#746).
- CUDA, small and mid-size graphs: the linears' backward reads a transposed copy of the weights (`TM_LIN_WT`), one graph's
  forces by a warp per node with the virial in the dE/dvec kernel at every size (`TM_FORCES_WARP`), the fp32 basis
  path's density scale inside its products and its products on the small-row kernel up to 768 atoms, the fp64
  readout backward staged per CTA, MACE-MPA-0's two densities in one launch each way (`TM_EDGE_SUM2`). Same bits
  except forces above 1,280 atoms and the virial (rounding level) and, with `TM_EDGE_SUM2`, MACE-MPA-0's forces (#746).
- CUDA `precision="mixed"`, opt-in `TM_MX_H16=1`: the layer convolutions read a compact radial spline table (cubic
  about each interval's midpoint, quadratic and cubic terms in fp16; 12 instead of 16 bytes per column). A100, ASE,
  MACE-MP-0 BaTiO3 20,480 atoms 21.9 -> 21.6 ms, MACE-MPA-0 23.9 -> 23.1 ms; errors within symmetrix mixed's (#746).
- CUDA: the layer-2 conv forward walks each atom's edges in spline-table order (ranked once per call where the
  spline rows are located), so neighbouring edges read neighbouring table rows. MACE-MP-0 on an A100, conv forward:
  BaTiO3 20,480 atoms 5.53 -> 5.22 ms fp32 and mixed, 12.86 -> 11.99 ms fp64; Si 32,768 atoms 6.24 -> 5.76 ms (the
  ranking adds 0.03-0.07 ms); per call 0.3-0.6 ms less (20 bytes more per edge, 28 in fp64; rounding-level change,
  `TM_CONV_ORDER=0` restores the list order) (#746).
- CUDA: faster elementwise kernels (geometry, harmonics gradients, readout, gradient zeroing; fp64 density scale in
  the basis products): 32,768-atom MACE-MP-0 1.01 -> 0.67 ms fp32, 1.88 -> 0.97 ms fp64 of GPU time. Same bits (#746).
- CUDA, MACE-MPA-0's density blocks: the first message linear is composed into its skip elem_linear (and, with the
  conv basis, folded into it per element), and the node_div backward runs inside the symmetric contraction's backward
  kernel; ZBL's backward reads the dV/dr its forward stored on large graphs too (BaTiO3 20,480 atoms: 0.28 -> 0.18 ms;
  8 bytes per edge; same bits): 5-10% off MACE-MPA-0 calls of 4,096+ atoms on an A100 (Si 32,768 atoms, ASE: 35.4 ->
  33.1 ms fp32, 31.6 -> 28.6 ms fp32 conv basis + TC off, 59.9 -> 55.7 ms fp64, 56.1 -> 51.9 ms fp64 atomic), MACE-MP-0
  unchanged (`TM_LIN_COMPOSE_DIV=0`, `TM_CONV_BASIS_ELEM=0`, `TM_SYMCON_DIV=0`, `TM_ZBL_DV_WARP=0` restore each;
  rounding-level change) (#746).
- CUDA fp32: the first-layer basis path's products run in one launch each way on the plain-FMA large-tile kernel,
  as in fp64, instead of one cuBLAS GEMM per path (MACE-MP-0 on an A100, direct call: Si 512 atoms 0.79 -> 0.71 ms,
  1,000 atoms 1.17 -> 1.14 ms); `TM_LIN_BIG=0` restores cuBLAS (#747).
- CUDA: fewer kernels per call: the last layer's tail and both readouts in one kernel, the first skip folded into a
  bias, spline rows located once (MACE-MP-0 Si 64 atoms: 45 -> 27 kernels, 0.55 -> 0.48 ms per ASE call fp32, 0.73 ->
  0.66 fp64; 7% at 512 atoms). Same results to rounding; `TM_FUSE=0` restores the separate ops (#760).
- CUDA linears (fp64, and fp32 with `TM_LIN_TC=0`): one launch per linear between 512/768 and 16,384 atoms, and the
  conv-basis products in one launch: 1-4% off 512-4,096-atom fp64 calls on an A100, the same above. MACE-MPA-0's
  first product linear is composed into the linears that read it, ~1% per call, rounding-level change
  (`TM_LIN_COMPOSE=0` restores it) (#763).
- CUDA: MACE-MP-0's first product linear, with its skip connection as a per-element bias, is composed into the
  linears that read it, and the first readout's per-element constant joins the float64 energy shifts (about 0.6 ms of
  GPU time per 32,768-atom fp64 call; rounding-level change, `TM_LIN_COMPOSE=0` restores it) (#764).
- CUDA linears, fp64: above 16,384 atoms too, a linear direction that sums several paths into a block (the second
  layer's message linear forward) runs as one large-tile launch instead of one cuBLAS GEMM per path: 0.45 ms of GPU
  time off a 32,768-atom MACE-MP-0 call, MACE-MPA-0 about 1% per call (`TM_LIN_BIG_SUM=0` restores it; fp32 keeps
  the GEMMs unless `TM_LIN_BIG_SUM=1`) (#764).
- CUDA, fp64: the first layer's up linear of the species embedding is a per-species table, gathered per node instead
  of a GEMM (0.1 ms of GPU time per 32,768-atom call; `TM_LIN_EMBED=0` restores it; fp32 too since #746) (#764).
- ASE calculator on CUDA: a neighbour-list rebuild keeps the GPU list on the device instead of copying it to the host
  and back, about 4 ms instead of 42-50 ms per rebuild at 20,000-33,000 atoms (Langevin MD at 1000 K on an A100:
  10-14% faster in fp32, 4-7% in fp64), with the same results (#762).
- CUDA domain decomposition stores each rank's edges instead of a counts-only graph when every rank has room
  (between 2^20 and 2^21 rows per rank), which is 2–3% faster per step at 1M atoms per GPU on 2–8 B200 GPUs (#120).
  `TM_DD_COUNTS=0/1` still forces either graph.
- ASE calculator on CUDA: about 0.1 ms less host time per call on small structures (15% at 64 atoms, 7% at 512 on an
  A100), with the same results (#749).
- ASE calculator on CUDA: the Atoms copy is taken while the device runs, about 15 us less per call at 64 atoms
  (`TM_ASE_LAUNCH_FIRST=0` restores the old order); same results.
- CUDA: density normalisation is folded into the linear layer before it, and several small kernels are merged or
  faster (add backward, virial sums, dE/dY loads), with the same bits. fp32 linears switch to the TF32 kernel from
  768 atoms instead of 1280 (about 6% faster at 1000 atoms); fp32 energies in that range then carry the TF32
  kernel's error, about 4e-7 eV per atom against fp64 (`TM_LIN_SMALL_N=1280` restores the old choice) (#751).
- CUDA: the symmetric contraction evaluates coupling trees, 1.9x faster (BaTiO3 20,480 atoms: 1.44 -> 0.75 ms fp32);
  `TM_SYMCON_TREE=0` keeps the monomial walk (#752).
- CUDA fp32: the layer-2 backward receiver pass is about 25% faster (K-form contraction, staged edge records, 128
  registers, dE/dr reduced in the dE/dY_00 slot, whose terms only alchemical calls keep, in a variant compiled on
  first use); fp64 unchanged and bit-identical (#748).
- CUDA fp64: the layer-2 conv forward stages each atom's edges and forms their coupling values once per edge instead
  of per channel, up to 10% faster (BaTiO3 20,480 atoms: 13.6 -> 12.8 ms MACE-MP-0; Si with MACE-MP-0 about
  unchanged); fp32 keeps the previous kernel, `TM_FWD_STAGE=0/1` chooses (#759).
- CUDA fp64: the first interaction layer sums the radial MLP's hidden layer over each atom's edges and finishes
  with dense products that include the following linear, about 13% off a 32 768-atom Si call (MACE-MP-0 medium
  83.6 to 72.4 ms, MACE-MPA-0 91.5 to 79.8 ms; A100); `TM_CONV_BASIS=0` turns it off; used at every size in fp64,
  from 200 atoms in fp32 (`TM_CONV_BASIS_MIN`; 10-14% faster per call at 512-1,000 atoms) (#747).
- CUDA fp32: the basis path's largest errors against fp64 on MACE-MP-0 and MPA-0 are within 1.2x of the path off's
  (MPA-0's energy error was 1.9x), at 2-5% of its speed-up (#747).
- CUDA fp32: the first-layer basis path is on by default, as in fp64 (Si 32,768 atoms, ASE call on an A100:
  MACE-MP-0 31.8 -> 25.6 ms, MACE-MPA-0 36.1 -> 29.9 ms) (#747).
- CUDA: the first interaction layer's convolution has kernels for its scalar input (32 768 Si atoms, MACE-MP-0 fp32:
  6.8 -> 5.3 ms, 32.8 -> 31.4 ms per call; `TM_CONV_L0=0` turns them off), and the fp64 basis path's backward
  splits small graphs' edges over more warps (64 atoms: 64 -> 21 us, same bits) (#767).
- CUDA: geometry and dE/dvec skip the skin-list slots past the cutoff, a one-system graph's virial is summed in the
  dE/dvec kernel, and two small launches are gone (BaTiO3 20,480 atoms: these kernels 0.98 -> 0.73 ms fp64, 0.68 ->
  0.56 ms fp32; 48 -> 46 kernels per call at 64 atoms). Same bits, except the stress (1e-15 relative) (#756).
- CUDA fp64: the layer-2 backward receiver pass takes the K form too (BaTiO3 20,480 atoms: 25.6 -> 21.1 ms, ASE call
  60.3 -> 55.9 ms; Si 32,768: 64.1 -> 59.4 ms; A100); results change by about 1e-15 relative, still deterministic.
  `TM_CONV_ATOMIC=1` gives another 5 ms there (#758).
- CUDA `compute_graph`: `model.device_graph(graph)` keeps a graph on the GPU for repeated calls (MD loops without
  ASE), and a versioned host graph keeps its index arrays there; same results, faster than the ASE calculator (#761).
- CUDA `compute_graph` on a `device_graph`, and the ASE calculator: one engine call copies the inputs in, runs, copies
  the outputs to pinned memory and checks the geometry from a pinned copy of its flag; replays launch on the caller's
  stream and read repeated edge-array buffers in place (MACE-MP-0 Si 64 atoms fp32: 0.46 -> 0.31 ms per device-graph
  call, 0.47 -> 0.43 ms per ASE call; same bits). `TM_CG_LEAN=0`, `TM_SIO_EDGES=0` and `TM_GRAPH_USER_STREAM=0`
  restore the old steps (#765).
- CUDA fp64: the layer-2 backward receiver pass adds dE/dH to the senders as fixed-point integers instead of writing
  per-edge rows for a summing pass; runs stay identical, results change by about 5e-16 relative (ASE call, MACE-MP-0
  medium on an A100: BaTiO3 20,480 atoms 55.7 -> 53.3 ms, Si 32,768 58.8 -> 56.5 ms; MACE-MPA-0 62.0 -> 60.0 and
  67.3 -> 65.0 ms). `TM_CONV_FIXED=0` restores the rows (#766).
- CUDA fp64, fixed-point layer-2 receiver: calls that take it no longer plan or hold the per-edge dE/dH rows
  (MACE-MP-0 medium on an A100: Si 32,768 atoms 11.1 -> 5.2 GB, BaTiO3 20,480 11.8 -> 4.4 GB), and most
  contributions take one integer atomic instead of two (BaTiO3 ASE call 52.8 -> 52.2 ms, MACE-MPA-0 58.8 -> 58.2
  ms); runs stay identical, results within about 1e-15 relative of before. A conv whose contributions leave the
  fixed-point range (2^47 or more, or not finite: the unscaled Chebyshev radial basis reaches forces of 1e29)
  recomputes that call on the per-edge rows and keeps them for later calls, instead of returning NaN forces; calls
  that may take the fixed point wait for the stream at their end. Not with the halo exchange, which keeps the rows
  (#766).
- CUDA basis path, more than one element from 2,000 atoms: each receiver's edges are grouped by sender element once
  per call, so the edge kernels no longer scan every edge per element (MACE-MP-0 BaTiO3 20,480 atoms on an A100:
  basis kernels 0.29 ms less fp64, 0.05 ms fp32; ASE call fp64 48.3 -> 47.9 ms). Same bits; `TM_CONV_BASIS_SEG=0`
  turns it off, `=1` on at any size (#746).

### Fixes

- `domains=` over several ranks evaluates a dispersion correction on the whole structure. Polar, MACELES and MACEField
  models ran without an error and returned wrong energies and forces: each rank evaluated the correction for its own
  atoms and ghosts as if they filled the whole cell. For 512 molecules of water on two ranks, D3 was off by
  0.3 eV of 51 eV and forces by up to 0.02 eV/Å. Release 0.1.1 is affected with polar and MACELES models on CUDA: run
  them on one GPU without `domains=` there, or without the correction. Other models raised an error about the
  periodicity. With one rank, all models now give the result of `compute`.
- A restarted PLUMED bias must reproduce the bias energy its checkpoint saved (1e-10 relative), or the PIMD driver
  raises at the restart. Before, a checkpoint whose HILLS snapshot had lost or repeated a hill, or held another
  walker's history, resumed silently. Walkers whose METAD deposits at the checkpoint step, or sets the HILLS `FMT=`,
  are not compared (#735).
- Metal: evaluate the polynomial cutoff in a form without cancellation near its end. The expanded form
  made ZBL forces between atoms just inside the sum of their covalent radii less accurate in float32.
- ASE calculator on CUDA: asking for per-atom stresses or energies between ordinary calls on the same neighbour
  list no longer crashes the process with an illegal memory access (#762).
- CUDA fp64: a convolution layer with 257-512 channels that are not a multiple of 64 (for example 300) no longer
  fails its first evaluation with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` when its receiver kernels need more registers
  than a block of 512 threads has. Such a layer has neither the two- nor the four-channel receiver form; it now runs
  on the generic CUDA kernels, with a warning (#840).
- CUDA: the background NVRTC helper (`turbomace-nvrtc-helper`) compiles with a pip wheel's NVRTC again. That
  libnvrtc has no RUNPATH, so the helper, a separate process, could not find `libnvrtc-builtins.so.<version>` unless
  its directory was on the library path; every program failed and the next process compiled them itself. The helper
  now loads the builtins beside the libnvrtc it was given. `_nvrtc_library()` (and `turbomace doctor`) names the
  loaded file's path, not the soname, which another process can resolve to another copy (#821).

### Documentation

- The training guide's force-matching step calls `loss.backward(inputs=trainable)`. It gives the weights the same
  gradients and skips accumulating one into the positions: 6–8% faster per step on a B200 for MACE-OMAT-0 medium.
  The guide says when to keep plain `loss.backward()` (positions, strain shifts or upstream features that need
  gradients) (#800).
- The training guide shows `loss.backward(inputs=trainable)` under `DistributedDataParallel` (energies through the
  wrapper, forces by `torch.autograd.grad`) and warns that calling `net.energy_forces` on the wrapped module skips the
  gradient averaging silently. New tests check that the restricted backward gives the averaged gradients over two gloo
  ranks and the same second derivatives under `create_graph=True` (#800).
- The LAMMPS guide notes that LAMMPS builds neighbour lists on one thread per rank, and that the OPENMP package's
  `package omp N` builds them on N threads with pair turbomace unchanged. On Grace, 41k-atom c-LLZO, MACE-MPA-0
  fp32, 4 ranks x 36 threads, the list builds fell from 7.3 to 0.3 ms per step and the step from 290.2 to 281.3 ms,
  with identical thermo (job 6001470).
- Quantum thermal bath guide: a liquid-water check against path integrals, with when QTB and adQTB drift and how to
  set the adaptation's segment length for liquids (#532).
- `MaskedMTK`: with two or three active axes, nothing restores the cell's shape in an ideal gas (and only weakly in a
  liquid), so one axis can collapse and the neighbour list's periodic images grow without bound; the docstring says
  so and suggests one active axis or `IsotropicMTK` (#742).

### Tests

- Real-model parity against mace-torch also runs CPU fp32 and exact radials in fp64 (CPU and CUDA). The exact rows
  have limits near rounding (2e-11 eV/atom), so they check the engine apart from the spline interpolation.
- MACE-OMAT-0's fp64 energy limit is now 4e-9 eV/atom (measured 1.14e-9). The old limit predates per-pair spline
  grids, which hold every element pair's table at `spline_tol` (#769).
- The CPU fp32 stress limit is now 3e-7 eV/Å³ on the real models: OMAT's float32 parameters and arithmetic move its
  stress by about 1e-7 (#770).
- Tests that compare the CPU ISA modules run one case per module this machine loads (base, v3, v4), chosen by the
  loader's own CPU checks (`tests/support/isa_helpers.py`). They no longer run an `auto` case that repeated the newest
  module's case (with AVX-512 the v4 module ran under the name `auto`), and a module that does not load is skipped
  before its subprocess starts. CONTRIBUTING.md now states the rules for subprocess A/B tests, ISA modules, slow
  statistical tests and where new tests go (#739).
- Smaller consolidations from the 12 December audit (#744): one mace-field oracle script with a mode argument (was
  four), one home for the PIMD O-H-N trap constants, six one-test native files folded into their neighbours, and
  the training tests build each model variant once per process (`test_training.py` 80 s -> 39 s).
- The rigid-dimer ideal-gas barostat test runs `MaskedMTK` with one free axis. With three, one cell axis shrank to
  2e-5 Å, the 12-atom cells reached 1.5M neighbour pairs and the case took about 270 s; now about 30 s (#742).
- Three statistical runs move to the slow tier (the Berendsen rigid-dimer gas, mass TI with Eco springs, the
  48-replica harmonic exchange ladder), and the interacting rigid-dimer barostat test runs 3000 steps instead of 6000
  (#741).
- The CPU A/B bit-identity tests run one child process per environment setting, with every model and both precisions
  in it, instead of one per (model, precision, setting): models are exported once in the test process, and runs that
  several tests use are shared within a worker (`tests/support/ab_runner.py`). The 11 ported files start 312 Python
  children instead of 811 (measured, `-n 5`). Each port gave the old children's bytes on a Xeon Platinum 8568Y+ (#740).
- The synthetic nonlinear model's fp32 force comparison between the fixed and legacy OpenBLAS row splits allows
  2e-6 relative error (1.63e-6 measured at four threads). The fixed split must still give identical bits at 1, 4
  and 16 threads (#740).
- Shorter statistical runs, each re-checked on five to ten seeds (#741): the PIMD centroid restraint runs 2000 steps
  instead of 6000 (variance tolerance 15%), and the Langevin deconvolution test works below 4000 cm^-1 instead of on a
  grid to 67,000 cm^-1 (35 s to 19 s). The Monte-Carlo barostat's LJ check keeps its length; its docstring now states
  the measured margin.
- The CUDA kernel-switch tests are one file, `tests/backends/cuda/test_cuda_kernel_switches.py`, instead of eight. A table holds the simple switches, and named tests cover the linear kernels, the conv kernels' launch bounds and split, and the wide-receiver fallbacks. Each distinct environment is one child process with both precisions and every model in it. Models are exported once in the test process, and the children import torch first, as the old ones did (its cuBLAS). On a B200 the eight files' 48 tests started 161 Python children in 1061 s; the new file's 39 start 102 in 232 s (warm kernel cache; cold, 1136 s and 322 s). Each port gives the old children's bytes. With `TM_DEBUG` the engine reports the registers and local bytes of the conv forward kernels it compiled under launch bounds, so the spill test now skips, with that report, on a GPU where they do not spill, instead of failing (#743).
- The incremental spline-table checks for the CPU and CUDA are one file, `tests/backends/test_table_incremental.py`,
  with a device parameter. The two files it replaces ran the same child script, which differed only in `device=`.
  The CUDA cases keep the `cuda` marker and the host build (`TM_TABLE_DEVICE=0`).
- The CUDA cases of `tests/interfaces/test_atom_virials.py` carry the `cuda` marker. They were chosen by
  `_core.has_cuda` without it, so `-m "not cuda"` ran them on a CUDA machine and `-m cuda` never selected them.
- The PIMD temperature-ladder exchange test compares the acceptance with its exact value for the trap (a Monte
  Carlo average over the exact Gaussian modes) from equilibrated walkers, and a new test replays every attempt the
  driver makes (pairs, mapped paths, energies, decisions and counters) (#736).
- The CUDA kernel-switch checks toggle each per-load switch inside one child process instead of starting one
  per setting (107 -> 92 children, 337 s -> 312 s; still bitwise identical under `TM_DETERMINISTIC=1`) (#743).
- Five MD and PIMD statistical tests run shorter samples (#741): the double-well exchange ladder (17 s -> 9 s),
  the isotropic rigid-dimer gases from the mean volume (crescale 18 s -> 6 s, mtk_iso 24 s -> 8 s), the Eco trap
  on more walkers for fewer steps (32 s -> 18 s), and the PIMD NPT ideal gas and restrained pair from the Gamma law
  with errors from the spread over walkers (40 s and 43 s -> 12 s each). Each holds on its original seed and at
  least five others; the margins are in the docstrings.
- Four CUDA convolution test files share one child script (`tests/support/cuda_conv_child.py`) that runs every
  configuration of a model in one process (204 -> 138 children, 1720 s -> 561 s on a B200) (#745).
- `tests/support/plumed_replay.py` replays a finished run's PLUMED metadynamics through `plumed driver --noatoms`
  from its COLVAR alone and compares every hill and the bias at every row (#735, first stage). It checks resumed
  `PlumedBias` METAD runs (before, on and after a deposition, and from an older checkpoint) without a reference run,
  and fails a restart whose restored hills lost one, repeated one or came from another walker.
- Three one-topic PIMD test files fold into their feature's file (#744): the fourth-order direct isotope estimators
  and the isotope-swap proposals into `test_pimd_isotope_td.py`, and the quantum-excess free energy into
  `test_pimd_isotopes.py`. The same 29 tests pass; one is renamed `test_quantum_excess_argument_checks`. Two small
  bench files fold the same way: the plan-record contracts into `tests/bench/test_plan_helpers.py` and the #807 spline
  shell check into `tests/bench/test_split_radial.py` (the same 19 tests pass).
- The CPU A/B bit-identity tests keep one home for each assertion that two tests made (#740). Removed: the Att conv's
  `TM_CONV_INPLACE=0` test in `test_kernel_attention.py` (att_mixed in `test_cpu_exact_radial.py` reads the same
  weights), the `TM_REX_BLOCK=0` run of the exact partial-fusion test, its 1/16-thread check (now made on the same
  runs by `test_cpu_conv_partial_fusion`), residual, three_layers and agnesi_zbl in the CPU fused-sender test, and
  the NUMA tiled test's `TM_CONV_TILE=1` run on one counter. Each home names what it now covers. The other claimed
  duplicates stay: they run another ISA module, BLAS setting, model or channel layout. By code, 5 fewer children
  in one process; under `-n 4` the exact partial-fusion test no longer starts thread runs of its own.
- Seven MD and PIMD statistical cases whose check is asserted elsewhere move to the slow tier (#741): the rigid-dimer
  gas under the piston, the three Eco integrator variants, the P = 8 exchange ladder, FixCom with Eco springs and the
  `td` direct fractionation. Each mark names the test that covers it.
- A passthrough PLUMED input that only prints `ENERGY` every third step is checked to read the model's energy on those
  steps alone, to leave the trajectory bit for bit unchanged and to add no model evaluations (#854).
- Gridded well-tempered METAD under the passthrough PLUMED policy, with two walkers and a resume, is checked against
  `plumed driver` replaying each walker's COLVAR: the same hills and the same bias at every step (#850).
- The three CPU domain-decomposition test files (`test_domain_cpu.py`, `test_longrange_domains_cpu.py`,
  `test_md_relax_domains_cpu.py`) are one file, `tests/domain_decomposition/test_domains_cpu.py`, with the same tests
  and port ranges (#744).
- Four more small test files fold into their feature's file (#744): `test_composition.py` (`SumModel` in the drivers)
  into `tests/interfaces/test_frontend_potentials.py`; the A/B child runner's own tests into
  `tests/backends/cpu/test_cpu_conv_numa.py`, whose two-share child they now start for the schedule test; the CUDA
  field-response tests into `tests/parity/test_polar_response.py`, on its dipole model and cases; and the
  GPU-checkpoint export tests into `tests/export/test_checkpoint.py` (formerly `test_metatrain.py`, now every test of
  `turbomace.export.checkpoint`). The same 11 tests pass.
- The MD and PIMD statistical tests take the exact references they share from one home (#741):
  `tests/support/exact_refs.py` holds the ideal gas's Gamma volume law (`gamma_law`, and `gamma_gas` for the PIMD
  starts drawn from it, with the same random numbers as before), the walker averages (`replicate_mean`,
  `walker_mean`), the harmonic trap's exact finite-P `<q^2>` and potential for Trotter or Eco springs (`trap_q2`,
  `trap_potential`, `quantum_q2`), and the H -> D substitution free energy and quantum excess. Eleven test files had
  their own copies. `support/md_helpers.py` holds the LJ argon state point and its CRescale (`ARGON_NPT`,
  `argon_crescale`) used by the Monte-Carlo and molecular barostat checks, and `support/pimd_helpers.hydrogens` holds the
  trapped-hydrogen walkers. Every test keeps its own runs, statistic and tolerance; the same tests pass.
- `PlumedBias` is checked against `plumed driver` on identical frames (#854): two walkers in a triclinic periodic
  cell, each with its own fixed charges, under the managed and the passthrough policy. The CVs, the bias energy,
  every atom's force and the virial agree to 1e-12 at every step; a dipole restraint reads the charges.
  `tests/support/plumed_replay.py` has the driver call (`drive_frames`).
- `turbomace.readout_fit` is checked in fp32: the features equal the fp64 ones, and a fit's exported program on the
  fp32 engine gives the fit's predictions, both to about 1e-6 relative (#804).
- The blue-moon tests of `test_pimd_cv.py` and `test_pimd_kie.py` draw the exact centroid density of the O-H-N traps
  from one helper, `support.pimd_helpers.ohn_centroids`, with the same random numbers as before (#741).
- The three `CompositionOffsets` tests move from `tests/interfaces/test_composition_offsets.py` into
  `tests/interfaces/test_training.py`, beside the other #805 tests (#744).
- PIMD on CUDA with a PLUMED bias runs PLUMED on the host while the device computes the model (centroids and cells copied ahead of the force call through a pinned buffer; `TM_PIMD_BIAS_OVERLAP=0` turns it off): 1.28 to 1.21 ms per step at 8 beads, 2.05 to 1.92 at 32 (#855).
- PLUMED in MD with replica exchange, for managed inputs without METAD (static biases such as RESTRAINT) (#853).
- Docs: a PLUMED options table in the configuration reference, an FAQ on existing PLUMED files, and `examples/pimd/plumed_passthrough.py` (one angle wall in MD and PIMD) (#846).
- OPES through passthrough PLUMED inputs in MD and PIMD, tested; `PLUMED_OPES=1` (and `PLUMED_MPI=1`) in `build_tools/install_plumed.sh` (#856).
- `PlumedBias(..., backend="native")`: an optional C++ PLUMED context (`turbomace._plumed_native`, built with `-DTURBOMACE_PLUMED_ROOT`), with the same kernel, files and results and about half the host cost per context (12.2 to 6.8 us per call and update) (#852).
- PLUMED in MD with `Ramp` target temperatures, for managed inputs without METAD (#853).
- Parallel-tempering metadynamics in MD: METAD with `exchange=ReplicaExchange(...)`, each bias tied to its temperature (#853).
- PLUMED in MD runs on the host while the device computes the model's forces: 24% faster per step at 32 structures on a
  B200 (#853, #855).
- PLUMED in MD runs with `MonteCarloBarostat`: trial volumes include the bias, without a PLUMED update (#853).
- PLUMED in MD continues a run with `first_step` and `PlumedBias(..., policy="passthrough", continuation=True)`, without
  repeating the PRINT row or hill of the continued step (#853).
- PLUMED in MD keeps one context per structure, so a run may split into batches; the bias is also cheaper per step (#853).
- `examples/water_metad_md.py`: batched well-tempered metadynamics in classical MD with PLUMED (#853).
- PLUMED in MD also runs under continuous barostats (tested against `Hookean` with CRescale and MTK) (#853).
- `turbomace bench plumed-md`: what a PLUMED bias costs classical MD end to end on CPU and CUDA, with a 16 December
  baseline (#853, #851).
- `MD.run(..., bias=PlumedBias(...))`: a PLUMED bias on classical MD at fixed cell, updated once per accepted step,
  with a `bias` log column and `result.bias` (#853).
- Umbrella analysis refuses a template whose CV definition changes between windows (a placeholder outside the
  `RESTRAINT` and `PRINT`), which the harmonic reweighting cannot combine (#849).
- A channel sweep of the projected training path (32–256 channels, #798): the peak reduction is independent of the
  channel count, and the 72-atom step is launch-bound at every width.
- `turbomace bench training-graph --contraction {projected,reference}` measures CUDA-graph replay with the projected
  contraction and convolution (#802): replay takes 17–23% less time with them, 3.5–6.3× faster than the reference
  eager step in fp32.
- `turbomace bench readout-stability` checks readout ridge fits away from their data (#803): the validation-selected
  penalty (λ ≈ 1e-10) breaks bonds at 1000 K in 3/16 ethanol and uracil replicas, while λ ≥ 1e-4 and the base model
  stay intact; NVE drift stays ≤ 0.014 meV/atom/ps.
- The projected training path's forces, virial, Hessian-vector products and force-loss weight gradients are checked
  against finite differences of its own energy and loss, not only against the reference contraction (#798).
- `centred_energy_mse(..., weights=1 / p)` handles batches drawn with unequal probabilities: a self-normalised
  weighted variance, exactly offset-invariant per batch and consistent for the training set's variance (#805).
- Report the wave vector, band and signed energies for the largest phonon discrepancies. Split the time spent
  on displacements and on band evaluation. Compare direct and interpolated spectra on the same mesh (#783).
- Use the requested CUDA device for indexed benchmark timings and memory readings. Report the Bloch process
  peak in MiB on macOS as well as Linux (#1211).
- `turbomace bench phonon-bloch` gains `--structures srtio3-triclinic` (SrTiO3 without symmetry) and `--mesh M`; the
  baseline shows supercell phonons converging to the Bloch result only at 8 × 8 × 8 on that cell (#783).
- The thermodynamic isotope estimator `isotope_fep(..., method="td")` is checked against i-PI's `isotope_zetatd` on a
  hydrogen in a harmonic trap (P = 8): both give the exact finite-P H -> D free energy within errors (slow, `TM_IPI`;
  #528).
- `turbomace bench training-symcon-orders` measures the projected symmetric contraction at correlation orders 1-4
  (#799): at order 4 with `1o` or `2e` hidden irreps the training step's CUDA peak falls 5-7× and the step is about
  2× faster (2.9× and 1.25× with `0e` alone); the dense plans stay below 34 MiB, and the shared monomials are the
  largest per-atom tensor at every order from 2.

### Gaudi2 (in development, branch `gaudi_dev`, #150)

- Gaudi2 after the 19 December merge of `main` (#151): `load(device="hpu")` runs inside main's `_preload_cuda`
  context (a no-op for `hpu`); `SkinGraphBuilder` keeps the host search's int32 lists in main's `_SkinRecord`
  (`engine_edges` copies nothing for them); `domains=` resolves a Gaudi model, or a simulation configuration
  holding one, to host tensors before main's CPU-rank checks; Gaudi cells for main's new capability rows;
  `GaudiModel.compute_torch` takes the `host_cells` main's batched evaluator passes with a dispersion correction
  (the D3/D4 MD and relaxation tests raised `TypeError` without it).
- Gaudi2 device-resident loops above `DGEO_MAX_EDGES` (#168): `md_nve`, `md_nvt` and `relax_fire` no longer refuse
  skin lists too large for the device geometry (or `device_geometry` off). On this host-geometry path u and v stay on
  the card, each force step forms the live edges on the host from x0 + u, and the asynchronous rebuild groups the next
  list on a thread (`GaudiModel.group_skin_list`, no model state written) that is installed at the swap. Rebuild steps
  on gaudi002 (one card, NVE 300 K, 0.5 Å skin): 2,916 atoms +57–62 ms in line against ≤ 2.4 ms swapped; 10,976
  +214–242 ms against +0–3 ms (two at +17–19); 97,556 +583–717 ms against +1–54 ms (mean step 486 → 468 ms). One or
  two steps per build run slower in their host preparation; the cause is open (not CPU contention or the GIL switch
  interval). At 97k the swap step frees the previous list, about 28 ms: those arrays were allocated on the thread and
  glibc maps them outside the heap. Host-geometry runs follow device-geometry runs to 1e-4 Å over 60
  steps and repeat bit for bit; models with host terms (ZBL, density) now raise for this reason instead.
- Gaudi2 runtime: the threaded host phases (neighbour list, graph preparation, live edges, sender sort) run on
  persistent workers, one set per calling thread, instead of starting new threads on every call (#168;
  `TM_GAUDI_POOL=0` or `Runtime.thread_pool(False)` for the old behaviour). Each start mapped a stack under the
  address-space lock, so while a skin list was built on the rebuild thread the main thread's starts queued behind
  its page faults. Per calling thread, so a step never waits for the rebuild thread's workers. A body's exception now
  reaches the caller instead of ending the process. gaudi002, one process, alternating blocks: at 10,976 atoms the
  slowest overlapped host preparation 83–91 → 32–38 ms and the idle one 5.2–5.4 → 3.5–3.8 ms; at 97,556 atoms the
  host preparation of every step 42 → 26 ms (median step 415 → 400 ms). The overlapped excess at 97k stays (about
  85 ms per build). About half of it is the build holding the GIL, 12–15 ms about three times per build with
  `tune_host_malloc` on: NumPy work in the skin-list build, and frees of temporaries that glibc mapped outside the heap
  at the end of the grouping. The rest is not identified. 3% gate in the same process: ASE skin path 864 atoms 1.000, 10,976 atoms 0.981,
  `compute` 8 × 864 atoms 0.996. `bench/gaudi/build.sh` builds the runtime as C++20, as CMake does (it failed with
  Sol's g++ 11 since #405).
- Gaudi2 `md_nve` takes a batch of structures (#168, step 4): one block-diagonal skin list of each structure's own
  list and cell, rebuilt together, with one log per structure. It follows each structure run alone to 1e-7 Å on both
  geometry paths. Per step against the sum of separate runs: 8 × 108 atoms 7.0 against 10.4 ms, 32 × 108 atoms 16.9
  against 41.1 ms, 8 × 864 atoms 33.3 against 39.4 ms. `md_nvt` takes a batch too, with Langevin and Bussi, and
  follows `MD(..., noise="hash")` on the same list: noise keyed by structure index and atom, centre-of-mass removal per
  structure, Bussi's factor per structure through a kick kernel that reads one factor per atom row (2e-7 Å over 40
  steps).
- Gaudi2 `relax_fire` takes a batch of structures (#168, step 4): FIRE state per structure and a live mask (each stops
  on its own at `fmax`, at `steps` or on non-finite values; its u is then frozen), one result per structure. Each
  takes the steps of its run alone (positions within 6e-6 Å). Rattled 108-atom cells to 0.05 eV/Å: 8 in 0.26 s
  against 0.45 s one at a time, 32 in 0.84 against 1.76 s.
- Gaudi2 after the 2 December merge of `main` (#151): `TurboMACECalculator` takes a loaded `GaudiModel` again
  (`resolve_potential`, #475, now accepts it as `as_model` does; 17 Gaudi tests raised `TypeError`), and
  `GaudiModel._compute_built` takes the `features` the calculator passes. Gaudi stresses follow #552: any cell with a
  positive volume has one (a molecule in a box), as on the engines; `MultiHPU.compute` stresses of such structures
  differed from the CPU engine by up to 1.3e-4.

#### Gaudi2: device-resident loops rebuild their skin lists on a thread (#168, step 2)

- **What.** `md_nve`, `md_nvt` and `relax_fire` start preparing the next skin list (neighbour list, grouping,
  device-geometry arrays: about 11.6 ms at 864 atoms) on a background thread once an atom has moved 0.6 of half the
  skin, keep stepping on the current list, and swap the new one in once an atom has moved 0.8 of it, waiting for
  the thread if needed: u on the card becomes the positions minus the new reference (rebuilt at once if the atoms
  have already moved half the skin from the new reference). The swap step depends on the trajectory alone, so runs
  repeat bit for bit (swapping as soon as the thread finished gave run-to-run differences of 3e-7 Å). A build starts only after a resident replay, so the steps it
  overlaps replay without the dry pass and read none of the model state it writes.
  `model.resident_async_rebuild = False` turns it off; `model.last_resident_stats` counts rebuilds and swaps.
- **Accuracy.** Against the synchronous rebuild over 200 steps (864 atoms, 300 K): 2e-7 Å
  (`test_md_async_rebuild_follows_sync`); FIRE still takes the driver's steps (1.5e-7 Å).
- **Speed** (gaudi005, MP-0 medium, 1 fs, in one process): `md_nve` 5.42 → 4.73 ms per step at 864 atoms
  (1.33 → 1.25 at 108). With it, 864 atoms: NVE 4.81, Langevin 4.93, Bussi 5.09 ms per step against 7.18 ms
  through `turbomace.md.MD`; `relax_fire` 4.90 against 8.15 ms through `Relaxation`. The card step alone is about
  4.1 ms.

#### Gaudi2: FIRE relaxation with the displacements on the card; MD replays without the dry pass (#168, step 4)

- **`GaudiModel.relax_fire(atoms, fmax=0.01, steps=1500, optimizer=None, skin=0.5)`** (`gaudi/md_device.py`):
  fixed-cell `turbomace.relax.FIRE` (its defaults, or a given instance) with u resident on the card and the force step
  replayed from the device-geometry plan. Each step reads the forces back for the convergence test and FIRE's power
  and norms, takes FIRE's step on the host in float64 as `Relaxation(model, FIRE(), NoCell())` does for one
  structure, and uploads u. It follows that driver to 1e-14 Å with the same step counts, rebuilds included (108 and
  864 rattled atoms, fmax 0.05 and 0.01). Warm, MP-0 medium on gaudi005: 1.80 against 3.21 ms per step (108 atoms),
  5.33 against 7.54 ms (864). Other optimisers raise `TypeError`.
- **Resident replays.** Between two skin-list rebuilds `md_nve`, `md_nvt` and `relax_fire` replay the previous
  step's plan key without the dry host pass (`GaudiModel._replay_resident`; `resident_fast_replay = False` for
  A/B): bitwise the same trajectories, 1.50 → 1.43 ms per step at 108 atoms and 5.85 → 5.72 ms at 864 in one
  process.
- `md_device._Resident` holds what the three loops share (skin list, u on the card, the force step).

#### Gaudi2: Langevin and Bussi thermostats in the device-resident MD loop (#168, step 3)

- **What.** `GaudiModel.md_nvt(atoms, steps, thermostat, temperature_K, timestep=1.0, skin=0.5, log_interval=0,
  seed=0, fix_com=True, step0=0)` (`gaudi/md_device.py`) runs `turbomace.md.Langevin` (BAOAB: kick, half drift,
  Ornstein-Uhlenbeck step and half drift in one kernel) or `turbomace.md.Bussi` (the rescaling folded into the next
  step's kick kernel) with u and v resident on the card, as `md_nve`. Other thermostats raise `TypeError`.
- **Noise.** `turbomace.md`'s counter-based noise (`noise="hash"`), drawn on the host in numpy int64 (the same
  integers as the torch hash; the torch form cost 0.5-2 ms per step on the node's 18 threads) for 32 steps at a time,
  the next block on a background thread. Langevin uploads 16 bytes per atom per step; Bussi reads v back for the
  kinetic energy and uploads one factor. With `fix_com` the noise's centre-of-mass part is removed before the upload.
- **Accuracy.** Against `MD(model, NVT(...), noise="hash")` with the same model and seed over 40 steps at 2 fs
  across skin-list rebuilds (108 atoms, 1000 K start, 600 K target): positions within 1.3e-7 Å (Langevin) and
  1.5e-7 Å (Bussi), velocities within 8e-8; another seed differs by 1e-2 Å and more. Both hold 300 K within 4% over
  600 steps (`test_md_nvt_on_card_*`).
- **Speed** (gaudi005, MP-0 medium, 1 fs, medians of 4 × 100 steps in one process): 108 atoms NVE 1.46, Langevin
  1.53, Bussi 1.60 ms/step, against 2.61 ms for `turbomace.md.MD` with Langevin on the card; 864 atoms 5.40 / 5.54 /
  5.67 against 6.72 ms.

#### Gaudi2: launch plans keyed on the model's own allocations (#179)

- Plan keys held the runtime-wide allocation generation, so another model's allocation or free (a second model for
  multiple time stepping, `compute_pipelined`'s twin, a larger call elsewhere) dropped every plan of this one. Each
  `Buffers` now counts its allocations and frees, and `GaudiModel._alloc_gen` sums them with the model's new pinned
  arrays (`test_other_models_allocations_keep_plans`).

#### Gaudi2: `MultiHPU.compute` caller time measured; split and reassembly vectorised (#406, step 3)

- **Measured** (gaudi008, job 2094305, MP-0 medium, `build/gaudi/s1121/t_caller406.py`, medians of 20 calls). The
  caller's serial work per `compute`: packing the shares 0.06–0.6 ms, sending 0.1–0.9 ms, unpickling the replies
  ≤ 0.05 ms (0.1–0.7 MB), and the work estimate plus reassembly outside the send/receive loop 0.4–2.9 ms. That is
  about 3% of a call on 2 cards (2 cards: 32 × 108 atoms 16.3 ms, 256 × 108 106 ms, 32 × 864 113 ms).
- **Changed.** `work_estimate` computes the fully periodic structures' volumes in one stacked determinant (256 × 108
  atoms: 1.5 → 0.7 ms, identical values), and the per-atom results go back through one index array instead of a
  slice per structure.
- **Step 2** (workers keep their structures and receive only positions) would save at most the packing, 0.06–0.6
  ms per call, so it is not built.

#### Gaudi2: `main` merged again; per-atom embedding features refused on the card (#151, #431)

- **Merge.** `origin/main` (3709d177, 113 commits: PIMD, polar CUDA tiling and domains, LAMMPS per-atom virials,
  per-atom features from `atoms.arrays` #431, `SumModel`, fixed-charge electrostatics) merged into `gaudi_dev`.
  Conflicts: `domain_decomposition/driver.py` (the Gaudi host halo next to main's polar all-reduce and `features=`;
  both kept), the README feature rows and the capability matrix.
- **Capability matrix.** Gaudi2 cells for main's new rows: `SumModel` and fixed-charge Ewald/PME/DSF are refused
  (`device="hpu"` is neither CPU nor CUDA), LAMMPS inputs are n/a, and joint embeddings are now **partial**.
- **Per-atom features.** A program with per-atom embedding features is now refused by `check_program` (so
  `GaudiModel` raises `NotImplementedError` at load). Before, such a model would have run with the feature rows in
  input order against the card's element-sorted nodes. Test: `test_per_atom_features_rejected`.

#### Gaudi2: `MultiHPU` workers can pipeline their share (#405, opt-in)

- **What.** `pool.pipeline_atoms = n` makes each worker run its share of a `compute` in chunks of about n atoms
  (`multi.chunk_by_atoms`, structures whole) through `GaudiModel.compute_pipelined`, so one chunk's host work
  overlaps the card's work on the previous one. The default stays 0 (one call per share).
- **Measured** (gaudi008, job 2094305, MP-0 medium, `build/gaudi/multi/multi_hpu_scale.py`): on one card with 9
  cores, 64 × 864 atoms 437–466 → 280–284 ms and 24 mixed cells 288–317 → 171–176 ms (chunks of 1728 atoms). On 2
  cards it pays only with enough CPUs per worker: with 4 CPUs each, 64 × 864 went 227 → 340–480 ms; with 8 each
  (hyperthread siblings), 219 → 195–203 ms and the mixed cells 165–169 → 109–112 ms. Table in `docs/guide/gaudi.md`.
- **Results** keep the batch layout and are bitwise those of one call per share, except chunks holding a single
  structure (rounding level, 2.2e-6 eV).
- **Tests.** `test_pipelined_compute_in_the_workers`, `test_chunk_by_atoms`. The 2-card hang of the first attempt
  was the shared neighbour-list state fixed in bb31da9e.

#### Gaudi2: `compute_pipelined` aborted on single-structure batches (fixed, #405)

- **Bug.** The runtime kept the last native neighbour list (`tmg_neighbors`, read by `tmg_graph_prep_last`) in one
  process-wide variable. `compute_pipelined` runs two models on two threads, and with single-structure batches
  both take that path: one thread's search resized the other's buffers mid-read. 16 cells of 864 atoms in chunks of
  one aborted with glibc `double free or corruption`. Batches of 2 or more build their graphs in Python and were
  not affected.
- **Fix** (`cpp/src/gaudi/runtime.cpp`). The list state is per thread (`thread_local`; the prep workers read it
  through a reference taken on the calling thread). The same audit found other shared state that two threads could
  corrupt: the pinned staging buffer of `tmg_h2d`/`tmg_h2d_const`/`tmg_d2h` (one thread could regrow and free it
  under another's copy; now a mutex from the size check to the copy's sync), the error string and the last
  recipe-cache path (now per thread), the recipe-cache statistics (atomic) and the cache key's version string
  (initialised once, thread-safely).
  A second pass found the list of pinned host buffers (`tmg_pinned`/`tmg_pinned_free`) unguarded too: both threads
  grow their buffers. It is now under a mutex, and freed slots are reused.
- **Test.** `test_compute_pipelined_single_structures` (8 cells of 864 atoms, equal sizes, 3 rounds, bitwise
  against `compute`). The reproducer `build/gaudi/s1120/pipe_repro.py` now runs chunks of 1 cell at 66 ms per
  round of 16 cells, bitwise equal to `compute`.

#### Gaudi2: density models replayed launch plans with another call's host data (fixed, #167)

- **Bug.** The host data of density normalisation (`node_div`: the node of every row, and recorded buffers) was one
  dict, refreshed only when a step ran its forward pass. A replayed launch plan used whichever call had last run
  its forward.
- **Reproducer** (64-atom `density` variant): a padded batch of 2 (136 nodes), then a skin-list call of 64 atoms
  that replays its plan. `_host_terms` raised `operands could not be broadcast together with shapes (136,) (64,)`.
  With equal node counts and a different graph, density gradients would have been wrong without an error.
- **Fix.** Each plan key keeps its recording's `node_div` data (`_plan_nd`), and a replay restores a copy of it.
- **Test.** `test_density_host_data_follows_the_replayed_plan` fails without the fix. The extended audit has 0
  mismatches on the density variant.
- **Affects:** models with density normalisation (MP-0b3, MPA-0, OMAT-0, MH-1) when one model mixes call sizes.

#### Gaudi2: the ASE calculator ignored charge and spin (fixed, #162)

- **Bug.** `GaudiModel._compute_built`, the ASE calculator's path, did not read `total_charge` and `total_spin`
  from `atoms.info`, as `compute()` does. A model with a joint embedding therefore used the features of its last
  `compute()` call, or the defaults (charge 0, spin 1). On the 64-channel embedding variant this was off by up to
  66 eV.
- **How it was found.** An extended plan-key audit, interleaving call modes on one model.
- **Fix.** `_compute_built` now sets the features from the structures.
- **Test.** `test_ase_calculator_passes_charge_and_spin` (`test_gaudi_variants.py`) fails without the fix.
- **Same audit, no mismatches:** card D3 (24 calls) and `md_nve` between calls (30 calls).

#### Gaudi2: the host malloc setting applies from the first large step (#404 follow-up)

- **Regression found.** A 3% gate run (`bench.suite`, `bench/configs/gaudi2.json`) compared HEAD with the start
  of the day (b56ae662) on one node (gaudi003, job 2085836). `molecule-e2e` (32 atoms) went 0.60 → 1.26 ms
  per call, reproducibly across reruns in both orders. With `TM_GAUDI_MALLOC=0` it passed (−1.3%). Every other
  case was within ±2%.
- **Fix.** `tune_host_malloc` now runs at a model's first step with at least `GaudiModel.MALLOC_MIN_EDGES` (2^18)
  edges, not at construction.
- **After the fix,** the gate passes on all 8 cases, within ±0.9% of b56ae662. The #404 gain stays: 16 × 864 atoms
  102.0 ms against 129.6 ms with the setting off, and 64 × 864 436.8 ms against 533.4 ms.

#### Gaudi2: `MultiHPU` relaxations from a shared queue, opt-in (#408, part 2)

- **What it does.** With `pool.relax_chunks = c` (c > 1), `relax` splits the batch into c work-balanced chunks per
  card and hands them out largest first. A worker that finishes takes the next chunk. `return_stats` merges each
  card's `RelaxStats`. All of this lives in `MultiHPU`; the shared relaxation driver is unchanged.
- **The default stays 1** (one fixed share per card) because of the measurement (gaudi003, job 2085836, 2 cards,
  two warm rounds):

  | Batch | Fixed split | 3 chunks per card |
  |---|---|---|
  | 8 × 864 Cu cells, 0.3 Å and 0.005 Å rattles alternating, so the fixed split gives one card every slow cell | 793–800 ms | 715–734 ms |
  | 20-step relaxation of the 24 mixed Cu cells | 1103–1173 ms | 1404–1520 ms |

  Each chunk is a smaller batch with more fixed cost per step. A per-structure queue inside the relaxation driver
  would avoid that, but it would change the driver all backends share.
- **Tests.** `test_relax_chunks_from_a_shared_queue`: same energies as the fixed split, in input order, with
  merged stats. `test_merge_relax_stats`.

#### Gaudi2: relaxations no longer re-permute the skin list's image shifts every step (#409)

- **Measured** (#409; gaudi003, job 2085836, MP-0 medium, one card). One card relaxing one 8-card worker's share
  of 4,284 atoms takes the same time per step as that worker in the 8-card run, so `MultiHPU` adds no per-step
  cost. Each model evaluation was about 43 ms wall, against about 20 ms of card kernels (launch-synced, an upper
  bound). The rest is host work:
  - live-edge compaction, about 14 ms (cProfile);
  - the L-BFGS step on CPU tensors, about 10 ms.
- **Cause.** About 9.4 ms of the compaction was re-permuting the 334k image shifts into the stored order on every
  evaluation. The relaxation driver forms a new shift tensor each step even with a fixed cell, and the cache
  matched it by identity.
- **Fix.** `compute_torch` now compares new shifts with the last call's by value (about 1 ms) and passes its
  private copy on when they match, so the stored grouping keeps its permuted shifts.
- **Effect.** Relaxations of the share 343–369 → 320–364 ms (−7 to −9%). Results are unchanged.
- **Not changed.** Setting torch to 1 thread for the L-BFGS step was 20% slower. Moving the optimiser onto the
  card is #168's open relaxation item.
- **Test.** `test_skin_shifts_compared_by_value` (host and device geometry).

#### Gaudi2: a device-geometry step could replay a host-geometry launch plan (fixed, #167)

- **What went wrong.** The launch-plan key did not record which geometry path a step took. A skin-list step with
  the geometry on the card and a step with host geometry could have the same sizes, and then shared one plan.
  The device-geometry step then replayed the host plan, which re-uploaded the last host call's edge vectors from
  its pinned buffer, and returned that call's energies and forces.
- **Reproduced** on MP-0 medium with 864 atoms (67k edges, below `DGEO_MAX_EDGES`):
  - `compute_torch` without a skin list, with strained image shifts;
  - then a skin list with the original shifts.

  The second call returned the strained energy (−4221.4287 against −4221.6719 eV). The full test suite showed it
  only through test order: `test_skin_device_geometry[mp0_864]` running before a host-path call of the same size.
- **Fix.** The path (`_dgeo_step`) is part of the plan key.
- **Test.** `test_plan_key_separates_geometry_paths` fails without the fix and passes with it.

#### Gaudi2: `MultiHPU` splits batches by estimated card work (#408, part 1)

- **What changed.** `MultiHPU` now weights each structure by atoms + `EDGE_COST` (1/13) × expected edges within
  r_max, where it used atoms alone (`work_estimate`). The edges come from the density: n²/V × (4/3)π r_max³, with
  extents along non-periodic directions. `pool.balance = "atoms"` restores the old split.
- **The estimate.** It gives bulk Cu fcc 76.9 edges per atom against the true 78, and a sparse periodic gas 12.2
  against 12.1.
- **The weight.** A least-squares fit of one card's time (MP-0 medium; bulk 4 and 8 cells, 26.6 and 50.9 ms; gas
  16 and 24 cells, 28.9 and 41.8 ms; every point above 2^17 edges) gives about 1.04 µs per atom and 0.082 µs per
  edge. A structure with a degenerate cell counts its atoms only.
- **Measured** (gaudi003, job 2085836, 2 cards, 4 bulk and 4 gas cells interleaved): one-shot `compute` takes
  21.5–22.6 ms against 27.1–28.1 ms, because the atom split gave one card every bulk cell. Results are bitwise
  the same. A 20-step relaxation was within noise (405–490 against 418–441 ms).
- **Not done.** The shared queue for relaxations (part 2 of the issue).

#### Gaudi2: `MultiHPU.compute` sends shares as arrays (#406, step 1)

- **What changed.** Each card's share goes to its worker as contiguous arrays (positions, numbers, cells, pbc,
  atom counts, plus each structure's `info`) instead of a list of pickled `ase.Atoms`. The worker rebuilds the
  structures (`turbomace.gaudi.multi.pack_structures` / `unpack_structures`).
- **Caller's pickling plus unpickling of one share** (the caller pickles every card's share in turn):

  | Share | Before | After |
  |---|---|---|
  | 16 × 108 atoms | 0.33 ms | 0.03 ms |
  | 128 × 108 atoms | 2.8 ms | 0.19 ms |
  | 32 × 864 atoms | 1.1 ms | 0.39 ms |

- **Wall time on 2 cards** (gaudi003, job 2085836; 32 × 108, 256 × 108 and 16 × 864, alternating processes):
  unchanged within the node's noise. Results are bitwise the same. The 8-card case, where the serial part is
  largest, has not been rerun.
- **Tests.** `test_pack_structures_round_trip`.

#### Gaudi2: batches no longer slow down per atom as they grow (host malloc, #404)

- **Cause.** One `compute` call grew faster than its batch: 864-atom cells cost 6.5 ms per cell up to about 13
  cells and 8.0–8.4 ms from 16 cells on. The device time is linear; the step was in the host's neighbour-list and
  graph work.
  - glibc maps large arrays with a fresh `mmap` and returns freed heap memory to the system. Every call therefore
    page-faulted its temporaries in again, in 4 KB pages, since transparent huge pages are off on Sol.
  - Which size crossed over depended on the heap's history (glibc's dynamic mmap threshold), so 13 cells took 84 ms
    in one process and 105 ms in another. That explains the reading in the issue that did not reproduce.
- **Fix.** `GaudiModel` calls `turbomace.gaudi.runtime.tune_host_malloc()` once per process:
  `mallopt(M_MMAP_MAX, 0)` and `mallopt(M_TRIM_THRESHOLD, INT_MAX)`, so the process keeps and reuses the memory
  it frees. `model.host_malloc_tuned` says whether it applied.
  - `TM_GAUDI_MALLOC=0` turns it off.
  - It is skipped when the user sets a glibc malloc variable (`MALLOC_MMAP_MAX_`, `MALLOC_MMAP_THRESHOLD_`,
    `MALLOC_TRIM_THRESHOLD_`, `MALLOC_TOP_PAD_`) or a `glibc.malloc` tunable, or when `mallopt` is missing.
- **Measured** (job 2085836, gaudi003, MP-0 medium, one card, 18 CPUs, same process order, medians of 5 calls):

  | Cells (atoms) | glibc default | heap kept |
  |---|---|---|
  | 8 (6,912) | 51.7 ms | 51.7 ms |
  | 16 (13,824) | 128.4 ms | 101.3 ms |
  | 32 (27,648) | 261.6 ms | 205.0 ms |
  | 64 (55,296) | 536.1 ms | 414.8 ms |

  - Host RSS after the 64-cell batch is 2.30 against 1.82 GiB.
  - Unchanged: 108 atoms 1.64 ms, 864 atoms 5.20 ms, 32 × 108 atoms 15.0 ms and 97,556 atoms 0.42 s.
  - The device's share was linear before too: launch-synced kernel times total 29.8 ms at 8 cells and 54.6 ms at
    16.
- **Effect on #157's figures.** The multi-card speed-ups measured before this change (64 × 864 8.04× on 8 cards,
  16 × 864 2.30× on 2) were inflated by the slow one-card baseline.
- **Tests.** `test_gaudi_malloc.py` runs in fresh processes and needs no card: tuned by default, applied once, and
  user settings win.

#### Gaudi2: `MultiHPU` keeps a core free for the caller (#407)

- **What changed.** When the workers' CPU shares would cover every CPU the caller may use, `MultiHPU` now holds
  the last physical core back for the caller: `reserve_caller=True` (the default), `caller_reserve`, and the held
  CPUs in `caller_cpus`. This happens with no hyperthreading, or with a booking of one thread per core.
- **Why.** On gaudi003, a caller confined to the CPUs of 8 workers made one-shot `compute` 1.5–3.6× slower.
- **Sol is unchanged.** Its default shares take one CPU per core, so the siblings stay free and nothing is held
  back.
- **Measured** (job 2085836, gaudi003, 2 cards, the caller on 9 cores with one thread each, 12 mixed Cu cells,
  two alternating rounds):
  - one-shot `compute`: 213–238 ms with a core held back, 218–269 ms without;
  - a 20-step relaxation: 814–864 ms with, 789–908 ms without;
  - so no difference beyond the node's noise at 2 cards, and results are bitwise the same.
- **Tests.** `test_gaudi_multi_cpus.py` covers fake topologies with and without hyperthreading.

#### Gaudi2: a call that runs out of memory with kept workspace is repeated (#403)

- **The problem.** `GaudiModel` buffers never shrink, and the first call of each launch-plan key keeps the buffers
  that grew while it recorded. A call that fits on its own could therefore run out of device memory after
  earlier calls, and `compute` freed the workspace but did not retry.
- **Retry.** `compute`, `compute_graph`, `compute_torch` and the ASE calculator's path (`_compute_built`) now
  release the workspace and repeat the call once, with a `TurboMACEWarning` once per model.
  - **Only if the release freed memory held before the call:** a call too large for the card fails once, and
    the drivers' back-off takes over.
  - **Never** under a domain halo, or in `md_nve`.
  - `oom_retry = False` turns it off.
- **`MultiHPU`.** New `release_workspace()` and `memory_report()` for every worker.
- **Testing.** `Runtime` counts the bytes it allocates (`held`), and `mem_limit` / `TM_GAUDI_MEM_LIMIT` (GiB) cap
  them, so the out-of-memory paths can be tested on small systems (`test_gaudi.py`, `test_gaudi_multi.py`).
- **The issue's reproducers** (gaudi004, MP-0 medium, one card):
  - 48 mixed Cu cells (68k atoms) after 64 × 864 atoms now run in 3.3 s, ending at 57.2 GiB held, the
    fresh-process figure;
  - 64 × 864 after 16 and 32 × 864 (as one call and in calls of 8) now runs.
  - Without the retry, both still fail, needing 25.62 GiB and 20.62 GiB more.

#### Gaudi2: one structure over several cards, domain decomposition (#178)

- **Halo hooks in `GaudiModel`.** `set_halo` / `clear_halo` (host buffers and an exchange callback),
  `set_owned_rows` (energy seed on owned atoms only), `prepare_graph` (a graph kept for `compute_torch` without
  edges), `halo_width` and `halo_dtype`.
  - **Forward.** Before every conv whose input is not an element embedding, the input's owned rows go to the
    neighbours, and the ghost rows come back into the device buffer.
  - **Backward.** After that conv's backward, the ghost rows' gradients go to their owners, are added, and the
    ghost rows are zeroed.
  - **Plans.** Launch plans are bypassed while a halo is set.
  - **Layout.** Node values are TPC `[C, N*(2l+1)]`, so each (node, m) row has its C channels contiguous.
- **`DomainSystem` on Gaudi.** The model's host path takes host tensors instead of device pointers, the
  `torch.cuda` calls only run for CUDA devices, and the buffers are float32. The CPU neighbour list now applies
  `receiver_limit`; it used to be ignored there.
- **Accuracy.** A rattled 2,048-atom Cu cell on 2, 4 and 8 cards (grids 1×1×2, 1×2×2, 2×2×2) matches one card:
  |ΔE| ≤ 6e-9 eV/atom, |ΔF| ≤ 2.5e-6 eV/Å, stress 2e-9.
- **Tests.** `tests/backends/gaudi/test_gaudi_domains.py` checks 2 domains on 2 cards against the fp64 CPU engine,
  and `receiver_limit` on the CPU list.
- **Speed.**
  - **`pin_rank(rank, size)`** (`turbomace.gaudi.multi`) binds each rank to its own cores and sizes its thread
    pools. Unpinned, 8 ranks spent 1.4 of 1.8 s per call in oversubscribed gloo copies.
  - **Host staging** now uses pinned buffers, and owners add ghost gradients per direction instead of with
    `np.add.at`. On 131k atoms on 8 cards, a call went from 1.78 to 0.27 s.
  - **Measured** (Cu fcc, gaudi003): 131,072 atoms take 0.69 s on 1 card, then 1.31× / 1.97× / 2.49× on
    2 / 4 / 8 cards. 442,368 atoms take 1.09 s on 4 cards and 0.75 s on 8. 1,048,576 atoms take 1.68 s on
    8 cards (6.2e5 atoms/s), against a single-card limit of about 256k.
- **Ghost-row uploads.** The forward exchange uploads only the ghost rows' contiguous runs, not the whole conv
  input; results are bitwise unchanged. At 1.05M atoms on 8 cards a call went from 1.67 to 1.61 s. Host
  staging is still about 0.55 s of that: row gathers 0.18 s, copies 0.28 s, gloo 0.12 s.
- **MD and relaxation over several cards.** `domains=` (in `domain_decomposition/execution.py`) takes a
  `GaudiModel`: tensors stay on the CPU device. `run_md` worked unchanged.
  - 40 NVE steps on 2 and 8 cards follow the one-domain run to 1.1e-7 Å.
  - `MD(domains="auto")` and `Relaxation(domains="auto")` on 2 cards agree with 1 card to 8e-8 (new test in
    `test_gaudi_domains.py`).
- **Seed fix.** The owned-only energy seed now applies only while a halo is set. Before, a later
  `compute_graph` on the same model seeded only the last domain's owned atoms. `set_halo` refuses models
  with dispersion.
- **More cases** (gaudi004, 2 cards):
  - a Cu/Ni alloy at 131,072 atoms: 3.2e-10 eV/atom and 6.0e-7 eV/Å against one card;
  - the exchange in column chunks (`halo_buffer_mb=0.05`): 2.2e-9 eV/atom;
  - 40 NVE steps with 3 list rebuilds: 2.4e-8 Å against one domain.
  - New tests in `test_gaudi_domains.py`:
    - density-normalised and Agnesi+ZBL models (host terms over edges) against one card;
    - a variable-cell `ExpCell` relaxation on 2 cards against 1.
- **HCCL evaluated (step 3).** Point-to-point `hcclSend`/`hcclRecv` work between two cards from TurboMACE's own
  runtime, at 33.7 GB/s (`build/gaudi/dd/hccl_smoke.py`).
  - On 2 cards at 131k atoms, host staging is about 0.26 s of a 0.50 s call; an exchange over HCCL would take
    about 1 ms.
  - The on-card exchange is not implemented yet. The guide lists what it needs.

#### Gaudi2: device-resident NVE, first step (#168)

- **What it does.** `GaudiModel.md_nve(atoms, steps, timestep, skin, log_interval)` (`gaudi/md_device.py`) runs
  velocity Verlet with the atoms' displacements since the last skin-list rebuild and their velocities on the card.
  - The kicks and drift are generated kernels.
  - The skin check reads the displacements back (16 bytes per atom).
  - The force step is the device-geometry launch plan of #167, reading the displacements where they lie (no
    per-step upload; the plan key carries the resident flag).
  - At a rebuild the state comes back to the host, which rebuilds the list from x0 + u in float64.
- **Accuracy.** Follows ASE's `VelocityVerlet` with the same model to 1.7e-7 Å and 7e-8 in velocity after 100
  steps (864 atoms, 300 K). `test_md_nve_on_card` runs 40 steps at 1,500 K with rebuilds.
- **Speed** (same process, alternating blocks of 50 steps, against ASE with device geometry): 108 atoms 2.08 →
  1.62 ms per step, 864 atoms 6.63 → 6.13 ms. The 864-atom step is the card's 4.1 ms plus the rebuilds and
  Python. Thermostats, batches and on-card skin checks remain (#168).

#### Gaudi2: NaN at random steps for models below lmax 3 (fixed, #167)

- The geometry kernel wrote only the model's (l+1)² harmonic rows and left the rest of the 16 as stale device
  memory. The conv kernels load an edge's 16 harmonics as one vector, and a NaN bit pattern times a zero
  coefficient is NaN.
- A `max_ell = 2` model gave NaN at a random MD step on the host skin path with launch plans.
- The rows past lmax are now written as zeros. `test_skin_device_geometry_variants[corr2_lmax2-64]` covers it.

#### Gaudi2: largest structure per card measured (#176)

- MP-0 medium on rattled Cu fcc n³ cells (78 edges per atom), one 96 GB card, gaudi002. All chose R0
  automatically:
  - 219,488 atoms: 76.2 GiB, 1.19 s per step;
  - 237,276 atoms: 82.8 GiB, 1.30 s;
  - 256,000 atoms: 89.5 GiB, 1.41 s (182k atom-steps/s).
- 275,684 and 292,668 atoms raise `GaudiOutOfMemory`, and the same model runs the next size.
- The layer-2 conv's `P` takes 33 GiB at 256k atoms.

#### Gaudi2: skin-list edge geometry on the card (#167)

- **What it does.** A Verlet-skin list (ASE calculator, batched drivers, torch-sim) with fewer than 2^17 listed
  edges keeps its topology on the card from one rebuild to the next. Each step uploads only the atoms'
  displacements since the rebuild. The card forms vec = vec0 + u[rcv] − u[snd], the spline locations and the R1
  backward's strided copy (`_upload_dgeo`; kernels `generate_dvec_rows`, `generate_spline_loc` and two exact
  GEMMs). A replayed MD step has no host edge work left.
- **Edges.** Every listed edge stays in the graph. Edges between r_max and r_max + skin contribute exactly zero:
  the host path with and without live compaction is bitwise the same.
- **Precision.** The reference vectors are stored as float32 plus their rounding error, so a vector is rounded
  once. t comes from r − k h. Against the fp64 CPU engine the forces are within about 3e-6 eV/Å, against 9e-7
  on the host path (r is formed in float32 on the card). Energies are within 3e-8 eV/atom on both.
- **Speed** (ASE velocity Verlet, MP-0 medium, same process, alternating blocks): 108 atoms 2.24 → 2.08 ms per
  step, 864 atoms 7.75 → 6.44 ms. The #167 target of 4.5 ms at 864 atoms is not met. The card's step grows
  by the 27% more edges, and Python/ASE overhead remains.
- **Size gate.** Above 2^17 listed edges the host's live compaction stays (10,976 atoms: 67.3 ms on the host
  path, 76.7 ms with every skin edge on the card). On-card live compaction is the open part of #167.
- **Switch.** `TM_GAUDI_DGEO=0` or `model.device_geometry = False`. It is off for models with host terms that
  read the call's edge vectors (ZBL, density sums) and for element-pair radials.
- **Tests.** `test_skin_device_geometry` covers R0 (108 atoms) and R1 with the Z path (864 atoms), across list
  rebuilds and cell changes, against the host geometry. `test_skin_device_geometry_variants` covers seven synthetic
  architectures. It is also off when the radial table does not vanish at r_max.

#### Gaudi2: D3(BJ) dispersion on the card (#191)

- **What it does.** With `dispersion=tm.Dispersion(model="d3", ...)` and no three-body term, `GaudiModel`
  evaluates D3(BJ) on the card (`turbomace/gaudi/d3.py`) instead of on the host. D4 and ATM stay on the host;
  `dispersion_on_card=False` or `TM_GAUDI_D3=host` keeps D3 there too.
- **How.** Atoms are grouped into 64-atom clusters by recursive bisection, so the 64 lanes of a TPC vector are
  one cluster's atoms. Each cluster lists the sites (atoms and periodic images) within the cutoff plus a skin
  of its bounding box, per element. Three generated kernels do the coordination numbers, the pair term and the
  CN-mediated gradient over those lists, each lane summing its own atom's directed pairs (no scatter). The host
  forms the reference weights in float64 between the first two kernels. The lists are rebuilt when an atom has
  moved by half the dispersion skin, or the cell or species change.
- **Kernel lessons** (D3 alone at 6,912 atoms). Per listed site, one vector load of a 16-float site record with
  lane broadcasts replaced a dozen scattered scalar loads (145 → 88 ms). Kernels using two special functions
  (exp with rsqrt) overflowed the TPC's LUT cache and ran ~4x slower; rsqrt is now a bit-pattern seed and three
  Newton steps (88 → 36 ms). Partial sums per block of 128 sites keep the float32 energy within 1e-7 eV/atom.
- **No host round trip.** The reference weights, their C6 contractions and each site's weights are formed on
  the card too (`generate_weights`, `generate_wgather`), so a call queues every D3 kernel before the network's
  step. Each cluster's site lists are split into parts (partial outputs summed on the card or the host), so
  small systems fill the 24 TPCs (D3 alone at 108 atoms 6.5 → 2.6 ms).
- **Accuracy** against the float64 host engine: about 1e-7 eV/atom, 2e-7 eV/Å and 1e-8 eV/Å³ in stress (bulk
  Cu, a Cu(111) slab with benzene, an open molecule).
- **Timings** per `compute` call, MP-0 medium + D3(BJ), Cu fcc, gaudi002, host D3 → card D3: 108 atoms
  10.5 → 5.2 ms (2.4 ms without D3); 864 atoms 42.6 → 14.6 ms (6.6 ms without); 6,912 atoms 274.2 → 67.3 ms
  (34.0 ms without). The acceptance target of #191 (at most 10% over
  the step) is not met: with the default 60 bohr pair cutoff each atom has about 11,000 pairs, so D3 is as
  much work as the network.
- **Cell changes.** Sites are stored as atoms plus integer image vectors, and the lists are kept under a
  changing cell by the host engine's rule (rebuild unless 2u + ε R < skin, u from the affinely deformed
  reference positions), so cell relaxations and NPT do not rebuild them every call.
- **Tests.** `test_dispersion_matches_cpu_engine` runs D3 on the card (with a strained cell that keeps the
  lists), D3 on the host and D4.
- **Native.** `turbomace._core.d3_reference_tables(numbers)` exports the D3 reference tables for device ports.

#### Gaudi2: `MultiHPU`, batches across a node's cards (#157)

- **What it does.** `turbomace.gaudi.MultiHPU(program, cards=None, **model_kwargs)` gives `compute`, `relax` and
  `md` over several cards. It starts one worker subprocess per card (`turbomace.gaudi._hpu_worker`), each talking
  to the caller over a socket pair. Batches are split with `split_by_work`, and results come back in input order.
- **MD and relaxation.** These go through the drivers' `MultiGPU` path (MultiHPU subclasses `MultiGPU`). MD keeps
  each structure's global `structure_ids` stream.
- **Constraints.** Options and results are pickled. A callback runs in the worker, and an unpicklable option raises
  `TypeError`.
- **Tests.** `tests/backends/gaudi/test_gaudi_multi.py` passes on one card (3 tests). It skips when the test
  process already holds the only card, so run it in its own pytest process.
- **Overhead on one card.** About 2 ms per batch of 16 × 108 atoms; nothing measurable at 4 × 864.
- **Scaling, 2 cards against 1** (18 CPUs, MP-0 medium, gaudi002, after the per-worker CPU shares of 14cf438;
  results bitwise the same): 16 × 864 atoms 141.6 → 82.6 ms (1.71×); a 20-step relaxation of 12 mixed Cu cells
  1,523 → 878 ms (1.74×); 32 × 108 atoms 0.84× (IPC about 2 ms against an 18 ms step); a one-shot `compute` of the
  12 mixed cells 1.09×, limited by the host neighbour list on each worker's half of the CPUs.
- **CPU shares by physical core.** `turbomace.gaudi.multi.cpu_shares` gives each worker whole cores, one CPU per
  core (sysfs `thread_siblings_list`; the contiguous cut of the CPU numbers stays as the fallback). The earlier cut
  gave one worker the hyperthread siblings of another's cores whenever siblings are numbered apart, which on Sol is
  every booking (whole cores; `i` and `i + 76`). gaudi003, job 1762763, against the earlier cut: 2 cards 11–27%
  faster (relaxation of 24 mixed Cu cells 1,502 → 1,294 ms), 4 cards 4–12%, 8 cards 0–6%; with 18 CPUs per
  card 2–13%. Giving each worker both hyperthreads of its cores was never faster (5–11% slower on
  relaxations). The free siblings also leave the caller room: with the caller confined to the workers' CPUs,
  one-shot `compute` of 24 mixed Cu cells on 8 cards took 145 instead of 43 ms (the caller's own thread counts at
  1 did not help).
  `tests/backends/gaudi/test_gaudi_multi_cpus.py` checks the split on fake topologies (no card needed).
- **Scaling to 8 cards** (gaudi003, 152 CPUs, MP-0 medium; against one card with 19 cores): 64 × 864 atoms
  2.03× / 3.79× / 8.04× on 2 / 4 / 8 cards; 16 × 864 2.30× / 4.23× / 6.26×; 256 × 108 2.28× / 3.93× / 5.68×;
  32 × 108 1.74× / 2.37× / 3.10×; 20-step relaxations of 24 mixed Cu cells 1.96× / 3.46× / 6.09×. Above N× on N
  cards where a share is 8 cells of 864 atoms: one card runs 8 of them in 46 ms but 16 in 113 ms (cause not yet
  known). Results are
  bitwise those of one card except where a share takes another path (a single structure, the R0 radial path below
  `R1_MIN_EDGES`, device geometry in relaxations), at rounding level (≤5e-6 eV, ≤7e-7 eV/Å).

#### Gaudi2: host dispersion overlapped with the card's step (#191)

- **Change.** The host D3/D4 of a `compute`, `compute_graph` or `compute_torch` call on `device="hpu"` now runs
  on a thread while the card runs the network (`GaudiModel._start_dispersion`; the native contexts release the
  GIL). Its float64 terms are added afterwards, so results are bitwise those of the sequential path.
- **Timings** (MP-0 medium + D3(BJ), Cu fcc, gaudi002, shared node):
  - 6,912 atoms: 285 → 247 ms per call (34 ms without D3);
  - 108 atoms: 12.9 → 10.5 ms;
  - 864 atoms: unchanged within noise (40–55 against 54–59 ms).
- **Still open.** The host D3 is already OpenMP-parallel (233 ms on 18 threads, 2.4 s on one), so the 10%
  target needs the device version of the pair sums.

#### Gaudi2: results bitwise reproducible across processes (#164)

- **Cause.** About one process in four gave results that differed at float32 rounding level. The spline
  tables are built on the host with the torch reference executor. The first multi-threaded float64 `torch.sin`
  of a process sometimes returned values up to 7e-9 off in one thread's rows. That is a torch 2.8 CPU bug that
  also affects `cos`, `exp` and `sqrt` with plain torch; loading other OpenMP/BLAS libraries makes it more
  frequent. The tables built in that call then differed by up to 5e-4.
- **Fix.** The host tables (`spline_table`, `hidden_table`, species tables, `spline_error`) are evaluated on
  one torch thread. The table build costs no measurable extra time.
- **Checks.** 16 of 16 cache-off processes now agree bitwise (108 and 864 atoms, eager and planned).
  `test_host_tables_reproducible_across_processes` guards it.

#### Gaudi2: first call records its launch plan, background fusion (#166)

- **First call recorded.** A new shape's launch plan is now recorded in its first call, so the second call
  already replays it.
  - Constant buffers filled on first use (identity and selection matrices, element tables) are uploaded with
    `tmg_h2d_const` (`Runtime.h2d_const`, used by `Buffers.put`). These uploads neither enter nor spoil a
    recording.
  - A buffer that grows while recording keeps its old allocation until the plan key is dropped
    (`Runtime.defer_free`), because launches recorded before the growth hold its address.
- **Frees while recording.** Any other free while recording (`tmg_free`) now spoils the plan. Before, a buffer
  that grew mid-recording left recorded launches pointing at freed memory.
- **Background fusion.** Fusing a key's segments into recipes runs on a thread (`GaudiModel.fuse_async`,
  default on). The key keeps replaying its unfused segments, and the call after the thread finishes swaps the
  fused plans in. Threads are joined before the runtime shuts down.
  - A background fusion starts as soon as the key is reused; the thread waits for the recipe reads itself.
    Fusing in place still waits for the prefetch to land.
  - Effect: short runs fuse even when scratch is slow. Before, benchmark cases of about 40 calls sometimes never
    fused and measured the unfused step, about 2× slower for tiny systems.
  - 108 atoms: fusion starts at call 3 instead of 5–6, and the worst call after the first is 1.75–1.80× the
    step.
- **Timings** (fresh process, warm recipe cache, gaudi002):
  - 108 atoms: call 2 takes 2.0–2.5 ms (was 4.2–4.7 ms), and every call after the first is within
    1.92–1.95× the 1.28 ms step (was 3.3–3.7×).
  - 864 atoms: within 1.10–1.18× (was 1.3–1.5×).
  - Cold cache: no call after the first stalls on the 0.3 s fusion compile.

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
