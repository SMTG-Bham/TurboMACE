# Sparse sender reduction on SM100

Retain production dispatch. Even with paired fp32 arithmetic, the added receiver and geometry costs outweighed the faster reduction. The grouped schedules also rebuild a CPU map. Neither is suitable as a low-memory fallback because the planner must first admit full per-edge rows.

## Method

Baskerville B200, CUDA 13.3, driver 610.57.04, SM100, shared nodes, uncontrolled clocks. One GPU per job. TurboMACE `9c9a3748`, OMAT medium fp32, 6 Å cutoff. Model SHA-256 `3a099c99b58620e533abd237e7bac46faba9dcdc68103fde34478ea832582776`. Explicit `repeated=False` isolates the convolution. Each native call returns energy, forces and strain derivatives. Graph replacement includes a force call but excludes host neighbor search.

Job 1011726 used separate processes in the order rows, eight, paired, atomic, recompute, fusion request, then reversed. Each entry is the median of two process medians after 30 warmups and 40 wall samples per process. Rows uses default deterministic scheduling, recompute disables `TM_CONV_GHBUF`, and the fusion request sets `TM_CONV_FUSE=1` with its normal eligibility checks. Atomic uses the default non-deterministic policy. Eight and paired use the same sparse map with scalar or paired FMAs. The percent column compares paired against the fastest production deterministic setting. A dash means the reuse guard rejected grouping.

Cases use 0.02 Å rattles on cubic SrTiO3 (sto), diamond Si and fcc Cu. Slab is Cu with vacuum. The small oxide includes repeated images. Skin and liquid_skin move positions within 0.35 Å skins. Other cases use fixed coordinates. Liquid Al snapshots used MP-0 medium, 2.32 g/cm³, a 3 fs Langevin step with 0.01/fs damping, 2.4 ps at 2400 K and 4.2 ps at 1250 K from fcc. SHA-256 for the 4,000- and 32,000-atom fixtures respectively

- `6992439fb8832eecbf153deb1777454dde1e576bdd613f56cc32756bd9c14dd4`
- `432057cf8d0712b7b9a20934fb8a059f199c5d3771bf62dc7bcd2650a437a23a`

## Native call times in ms

|Case|Atoms|Edges|Sparse rows|Atomic|Rows|Recompute|Fusion request|Eight|Paired|Paired change|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|sto16|20480|1515520|538112|8.3434|9.9333|12.6921|17.4384|10.6653|10.4399|+5.1%|
|si14|21952|1009304|388662|6.2271|7.2725|8.8714|11.7900|8.1138|7.9174|+8.9%|
|cu17|19652|1532856|504334|7.8734|9.4391|11.8788|16.1465|10.1150|9.9002|+4.9%|
|liquid|4000|187860|–|1.4147|1.6419|2.1048|2.5565|1.6436|1.6445|+0.2%|
|liquid_skin|4000|218746|–|1.4270|1.6674|2.1302|2.4992|1.6691|1.6703|+0.2%|
|slab|6912|512640|144576|2.6887|3.2327|4.0414|5.4777|3.5014|3.4124|+5.6%|
|skin|1715|159838|60195|1.0403|1.1904|1.3989|1.6847|1.2746|1.2595|+5.8%|
|sto2|40|2960|200|0.1685|0.2003|0.3579|0.1959|0.2692|0.2681|+36.8%|

For sto16, the first case in each process, device use is the largest sampled allocation and RSS is the process high-water mark up to that case. The device samples do not bound transient peak use. Graph replacement uses eight samples per mode. Here atom is the default, send is recomputation, fuse is the fusion request, group is scalar eight and pair is paired eight.

|Mode|Atom-steps/s|Device GB|RSS GiB|Replacement ms|
|---|---:|---:|---:|---:|
|atom|2454632|2.890|1.301|14.683|
|fuse|1174418|5.993|1.302|24.057|
|group|1920245|4.408|1.231|32.181|
|pair|1961712|4.408|1.231|32.011|
|rows|2061758|5.993|1.268|16.647|
|send|1613607|2.890|1.293|19.207|

## Cost of grouping

Job 1011740, 30 profiled calls after warmup, sto16, ms per call for the affected kernels. CUDA reports 2048 threads per SM. The target row kernel permits four 128-thread blocks per SM and both grouped kernels permit two 256-thread blocks. Each has a 25% occupancy ceiling at these launch sizes. Function attributes report 128, 114 and 116 registers per thread respectively and zero local bytes. This provides no evidence of local spill storage. Nsight Compute returned `ERR_NVGPUCTRPERM` for DRAM read/write and achieved occupancy metrics. Actual bus traffic, achieved occupancy and dynamic spill counters remain unknown.

|Mode|Receiver|Geometry|Sender sum|Total|
|---|---:|---:|---:|---:|
|rows|3.9645|0.0000|0.5988|4.5633|
|group|4.9300|0.1546|0.2011|5.2857|
|pair|4.7054|0.1546|0.2012|5.0612|

A conservative capacity model for uncompressed scratch assumes separate write and read passes, write-back and the entire L2 available at the pass boundary. Of W bytes, at most L = 132,644,864 bytes can survive in L2. At least 2 max(0, W − L) bytes would cross the interface under those assumptions. For E edges and R sparse rows, W is 2048 E ordinarily and 2048 R + 256 E with grouping, including geometry. Metadata is extra and excluded from the bound. This only models scratch, excluding inputs, outputs, cache-line overhead and metadata transfers. The atomic and recompute methods avoid this full-row scratch. Independent SciPy counts from job 1011767 give the following decimal GB figures for zero skin.

|Case|Width|Records|Full-group edges|Rows W|Sparse W|Metadata|Rows floor|Sparse floor|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|sto16|4|774144|339968|3.1038|1.9734|0.0278|5.9423|3.6816|
|sto16|8|538112|151552|3.1038|1.4900|0.0231|5.9423|2.7148|
|si14|4|541129|187124|2.0671|1.3666|0.0191|3.8688|2.4679|
|si14|8|388662|24840|2.0671|1.0544|0.0160|3.8688|1.8434|
|cu17|4|735026|442284|3.1393|1.8977|0.0271|6.0133|3.5302|
|cu17|8|504334|115032|3.1393|1.4253|0.0225|6.0133|2.5853|

The independent count and the CUDA map both give 504,334 Cu records, six fewer than the issue estimate. The retained fraction still rounds to 32.9%. For sto16 the grouped scratch uses about 983 bytes per edge before metadata. Only 10% of edges fill an entire eight-receiver group, limiting regular work per warp.

## Four-receiver variation

Job 1011750 tested smaller groups to shorten inner loops and halve shared memory to 20 KiB. It admits records up to 75% of edge count. Both widths use paired FMAs. Rows, four and eight ran in both orders. Values are ms per call. Zero records indicate fallback. Halving shared memory did not increase the resident block count. The four-receiver build still used 116 registers and zero local bytes per thread with two 256-thread blocks per SM.

|Case|Four records|Rows|Four|Eight|
|---|---:|---:|---:|---:|
|sto16|774144|9.8626|10.6100|10.3562|
|si14|541129|7.2226|8.0848|7.8476|
|cu17|735026|9.3815|10.0962|9.8229|
|liquid|135330|1.6307|1.8288|1.6305|
|liquid_skin|152937|1.6553|1.8633|1.6570|
|slab|208512|3.2149|3.4341|3.3908|
|skin|80720|1.1771|1.2501|1.2461|
|sto2|400|0.1996|0.2214|0.2687|

## Liquid, halo and dynamics controls

Large liquid Al, 32,000 atoms, job 1011740. Two processes per schedule in opposite orders. In contrast to the smaller liquid, spatial ordering makes grouping eligible.

|Skin Å|Edges|Records|Rows ms|Paired ms|Rows replacement ms|Paired replacement ms|
|---|---:|---:|---:|---:|---:|---:|
|0|1503094|564708|10.7579|11.6739|17.097|37.233|
|0.35|1751104|631844|10.9177|11.9672|17.202|40.110|

Explicit-image Si with 512 owned and 991 ghost atoms and 23,538 edges retained production dispatch. The halo test includes setup and local exchange. Baseline and patched times were 1.647 and 1.643 ms untiled, 2.368 and 2.364 ms with 128-row tiles. The test compared owned energies, ghost-folded forces and strain derivatives with an ordinary periodic system. It covers one GPU with a device copy, excluding network transfer.

Each NVE sample used a fresh 60-step run following ten warmup steps at 0.5 fs and 0.5 Å skin, with identical starting velocities for each structure. The oxide was initialized at 300 K, the liquid at 1250 K. These single runs measure the overall cost including rebuilds. Coordinate differences are relative to deterministic rows.

|System|Schedule|Rebuilds|ms/step|Atom-steps/s|Max Δx Å|Conserved range eV/atom|
|---|---:|---:|---:|---:|---:|---:|
|sto|rows|2|10.7052|1913093|0|5.38e-06|
|sto|atom|2|8.9812|2280324|2.07e-08|5.38e-06|
|sto|group|2|12.4316|1647416|1.85e-08|5.38e-06|
|sto|pair|2|12.1985|1678893|1.85e-08|5.38e-06|
|liquid|rows|4|11.5676|2766337|0|1.13e-06|
|liquid|atom|4|9.8343|3253920|6.22e-09|1.14e-06|
|liquid|group|4|14.5082|2205652|7.01e-09|1.14e-06|
|liquid|pair|4|14.2476|2246000|7.01e-09|1.14e-06|

## Peak memory and 40,000 atoms

Job 1011772 sampled GPU memory every 10 ms with `nvidia-smi` in a separate run to avoid perturbing the paired timings. Each fresh process evaluated sto16 then sto20. The sampled peak covers both cases including graph replacements. Shorter allocation spikes may be missed. Values for sto20 use 2,960,000 edges, 1,203,239 grouped records and 48,084,792 bytes of metadata when grouped. Send denotes recomputation. Wall time here is a single process median.

|Schedule|Sampled peak GPU MiB|Peak RSS MiB|Sender + geometry GB|ms/call|Atom-steps/s|
|---|---:|---:|---:|---:|---:|
|rows|10438|1528|6.062|19.0996|2094286|
|send|4640|1525|0.000|24.5585|1628765|
|atom|4594|1527|0.000|16.0537|2491634|
|group|7718|1525|3.222|20.5384|1947567|
|pair|7720|1525|3.222|20.1219|1987883|

Running the same 1,715-atom oxide with 128-row receiver tiles or sender chunks retained the production kernels. Two processes per mode ran in reverse orders, without memory sampling.

|Mode|Rows ms|Paired build ms|
|---|---:|---:|
|tile|5.2979|5.2942|
|chunk|1.3471|1.3478|

## Numerical checks

Job 1011740 covered OMAT, MP-0 and MPA-0 medium for both eight-receiver schedules. Cases include repeated images, a partial final group, shuffled atoms, moving oxide, liquid, moving liquid, slab, receiver tiling and sender chunks. Each model and schedule passed 18 array comparisons including graph replacement with permuted edges. Deterministic repeats and restoring the original graph were bitwise exact. Job 1011750 additionally compared four- and eight-receiver schedules on the timed cases. Energies matched exactly. Forces and strain derivatives used a per-output absolute tolerance of 2e−5 times the larger of one and the peak absolute reference. Regrouping changes the summation order. Below are maximum absolute differences, including displaced frames.

|Job|Model|Schedule|Files|Max ΔF eV/Å|Max Δstrain derivative eV|
|---|---:|---:|---:|---:|---:|
|1011740|mp0_medium|group|18|8.71e-07|2.02e-05|
|1011740|mp0_medium|pair|18|8.71e-07|2.02e-05|
|1011740|mpa0|group|18|8.54e-07|1.54e-05|
|1011740|mpa0|pair|18|8.54e-07|1.54e-05|
|1011740|omat|group|18|1.02e-06|2.22e-05|
|1011740|omat|pair|18|1.02e-06|2.22e-05|
|1011750|omat|four-2|8|9.87e-07|6.3e-05|
|1011750|omat|four-5|8|9.87e-07|6.3e-05|
|1011750|omat|pair-3|8|1.02e-06|8.5e-05|
|1011750|omat|pair-4|8|1.02e-06|8.5e-05|

Existing sampled fp32 spline warnings occurred in both builds. No tolerances or production sources changed. A future implementation would need to avoid host map construction and recover receiver throughput before these storage savings can justify a dispatch rule.
