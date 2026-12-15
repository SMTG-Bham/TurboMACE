# Issue 772 · Sparse deterministic CUDA sender reduction

This benchmark patch targets the SM100 sender signature in `31cf8ec7`. The runs below used `a7a562f0`. It exercises the actual CUDA receiver backward, including spline weights, CG products, angular and radial derivatives, forces and virial. The patch is deliberately separate from the engine. It reduced the sender workspace but slowed full calls and fixed-cell MD.

## Reproduce in an isolated checkout

Use two isolated builds of `31cf8ec7` with the same CUDA toolkit, architecture 100,
compiler settings and Python environment. This revision contains the scripts and the
patch. Only patch application was checked on this revision. Build the control unchanged.
From the root of the other checkout, run the following before rebuilding CUDA.

```sh
p=scripts/experiments/group8_772/native.patch
git apply --check "$p" && git apply "$p"
```

To reproduce the measured revision instead, use `a7a562f0` for both builds. Supply
the patch from `31cf8ec7` and replace `k_conv_gh_sum<4, false>` with
`k_conv_gh_sum<4>` in that copy before applying it. The additional template argument
selects the same non-resuming sum after the signature change.

Run the commands below from the root of the checkout containing the scripts.
Set `MODEL` to an MP-0 medium export and `BASE` and `NEW` to the two staged Python
package roots. Only the patched build recognises `TM_BENCH_GROUP8` and the extra
memory fields. Run each mode in a fresh process.

```sh
driver=scripts/experiments/group8_772
mkdir -p build/772
export TM_GRAPH=1
for mode in edge group; do
    package="$BASE"
    if [ "$mode" = group ]; then package="$NEW"; fi
    PYTHONPATH="$package:$PWD" python "$driver/run.py" "$MODEL" "$mode" \
        sto2 odd skin shuffled si14 sto16 tile chunk --validate --save "build/772/$mode"
done
python "$driver/check.py" build/772/edge build/772/group
unset TM_GRAPH
for mode in edge group atomic atomic group edge; do
    package="$BASE"
    if [ "$mode" = group ]; then package="$NEW"; fi
    PYTHONPATH="$package:$PWD" python "$driver/run.py" "$MODEL" "$mode" \
        sto16 si14 cu17 skin slab disordered sto20
done
PYTHONPATH="$NEW:$PWD" python "$driver/run.py" "$MODEL" group sto16 --profile
PYTHONPATH="$NEW:$PWD" TM_DETERMINISTIC=1 TM_BENCH_GROUP8=1 python "$driver/dynamics.py" "$MODEL" build/772/group.npy
PYTHONPATH="$BASE:$PWD" TM_DETERMINISTIC=1 python "$driver/dynamics.py" "$MODEL" build/772/edge.npy
```

The validation cases include repeated images, incomplete receiver groups, a moving 0.35 Å skin, low locality, tiles and sender chunks. The driver rebuilds with permuted edge IDs and restores the old graph. It checks bitwise determinism on each repeated call and after restoring the original graph. The comparison script checks exact energies and scaled fp32 tolerances for forces and the strain derivative. Repeat validation with MPA-0. The benchmark cases without a skin keep the same geometry. The rebuild column measures a fresh device graph and force call from the same host graph, excluding the host neighbor search.

## Kernel and limits

A host map indexed by the internal graph epoch builds one record per group of eight receivers and distinct sender. Each record stores a receiver mask and an explicit ordered list of edge IDs and local receiver indices. The list carries every repeated image. A block stages eight receivers × 40 output components × 32 channels, 40 KiB. Its eight warps each process a sender record at a time and accumulate dH across that record. Each four-component 128-channel dH row is written once. The final sender sum reads the partials in increasing receiver-group order. Angular and radial derivatives use four slices of 16 floats per original edge, with the radial derivative in the constant harmonic slot.

Selection requires the full deterministic row path, one eligible fp32 spline convolution with 128 channels and 16 harmonics, a single system and at most half as many sparse rows as edges. The ordinary paths remain available for poor reuse, halo exchange, tiled or chunked execution, mixed precision, unsupported models and disabled NVRTC. Planning still requires space for the original full rows. CPU graph transfers, metadata caching across memory release and interactions with low-memory fallback need more work before production use. Check the sender signature before applying to another revision. Do not use this patch as a runtime option in a release.

## B200 measurements

MP-0 medium, fp32, energy/forces/virial, one B200 per comparison. Two processes per mode in reverse order, each with 30 warmups and 40 samples per structure. Median of process medians. The device reports are snapshots. Allocations can retain an earlier, larger case.

|Cell|Edges|Sparse rows|Atomic ms|Deterministic ms|Grouped ms|Grouped change vs deterministic|
|---|---:|---:|---:|---:|---:|---:|
|SrTiO3 20,480|1,515,520|538,112|9.1460|10.1502|10.9642|+8.02%|
|Si 21,952|1,009,304|388,662|7.6246|8.2796|9.1740|+10.80%|
|Cu 19,652|1,532,856|504,334|9.6322|10.6284|11.3750|+7.03%|
|SrTiO3 40,000|2,960,000|1,203,239|18.6906|20.6152|22.2110|+7.74%|

The first SrTiO3 case used 1.513 GB of dH, geometry scratch and sparse metadata against 3.104 GB for ordinary per-edge dH. Its sender reduction fell from 0.481 to 0.178 ms. The receiver rose from 3.961 to 4.928 ms, and a geometry reduction cost another 0.158 ms. The grouped kernel used 114 registers and zero local bytes. The occupancy API reported two 256-thread blocks per SM. The host map raised median graph replacement plus force time from 16.45 to 31.88 ms. No hardware DRAM counters were collected.

For 60 NVE steps from identical velocities at 300 K, timestep 0.5 fs and skin 0.5 Å, with two rebuilds, full MD time rose from 10.987 to 12.855 ms/step. The maximum final coordinate difference was 1.77e−8 Å. The existing atomic path took 9.871 ms/step. Keep the production dispatch unchanged.
