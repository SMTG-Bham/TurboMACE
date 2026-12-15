# Issue 772 · Sparse deterministic CUDA sender reduction

The [OMAT measurements](measurements.md) compare the deterministic planner, recomputation, fusion request, default atomic scheduling and three grouped variants on B200. Reducing sender workspace slowed full force calls and NVE. These patches are for isolated experiments only. Nothing in this directory activates a production option.

## Reproduce in isolated checkouts

Use three builds of `9c9a3748` with the same CUDA 13.3 toolkit, architecture 100,
compiler settings and Python environment. Copy this directory into each before
building. Leave the control engine unchanged. In the other two builds apply
`git apply scripts/experiments/group8_772/native.patch`. In the four-receiver
build only, follow with `git apply scripts/experiments/group8_772/four.patch`.
The latter keeps the switch names but stages four receivers per block and
raises the maximum retained fraction to 75%. For either grouped build set
`TM_BENCH_GROUP8_PAIR=1` to use the existing paired fp32 receiver FMA generator
for eligible grouped kernels. Use `TM_DEBUG=1` for registers, local bytes and
resident block counts.

Run the commands below from the root of the checkout containing the scripts.
Set `MODEL` to an OMAT medium export and `BASE` and `NEW` to the control and eight-receiver staged Python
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

The validation cases include repeated images, incomplete receiver groups, a moving 0.35 Å skin, low locality, tiles and sender chunks. The driver rebuilds with permuted edge IDs and restores the old graph. It checks bitwise determinism on each repeated call and after restoring the original graph. The comparison script checks exact energies and scaled fp32 tolerances for forces and the strain derivative. Repeat validation with MP-0 and MPA-0. The benchmark cases without a skin keep the same geometry. The rebuild column measures a fresh device graph and force call from the same host graph, excluding the host neighbor search.

For the complete native matrix, set `AL` to a periodic liquid Al snapshot and
`FOUR` to the four-receiver staged package root. Repeat in reverse order. Use a
fresh package directory without an editable installation shadowing it.

```sh
for arm in rows group pair atomic recompute fuse four; do
    (
        unset TM_CONV_GHBUF TM_CONV_FUSE TM_BENCH_GROUP8_PAIR
        package="$BASE"
        mode=edge
        case "$arm" in
            atomic) mode=atomic ;;
            recompute) export TM_CONV_GHBUF=0 ;;
            fuse) export TM_CONV_FUSE=1 ;;
            group) package="$NEW"; mode=group ;;
            pair) package="$NEW"; mode=group; export TM_BENCH_GROUP8_PAIR=1 ;;
            four) package="$FOUR"; mode=group; export TM_BENCH_GROUP8_PAIR=1 ;;
        esac
        PYTHONPATH="$package:$PWD" python "$driver/run.py" "$MODEL" "$mode" sto16 si14 cu17 liquid liquid_skin slab skin sto2 --liquid "$AL"
    )
done
python "$driver/traffic.py" --l2 132644864 --liquid "$AL"
PYTHONPATH="$NEW:$PWD:$PWD/tests" TM_DETERMINISTIC=1 TM_BENCH_GROUP8=1 TM_BENCH_GROUP8_PAIR=1 python "$driver/halo.py" "$MODEL"
```

Supply the target device's L2 size in bytes. For liquid NVE append `--liquid "$AL"`
to the dynamics commands above. Use the same snapshot for both schedules.
For a hardware counter check on a permitted GPU run the patched `group sto16`
command under `ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active`.
Include the receiver, geometry and sender kernels when attributing traffic.

## Kernel and limits

A host map indexed by the internal graph epoch builds one record per group of eight receivers and distinct sender. Each record stores a receiver mask and an explicit ordered list of edge IDs and local receiver indices. The list carries every repeated image. A block stages eight receivers × 40 output components × 32 channels, 40 KiB. Its eight warps each process a sender record at a time and accumulate dH across that record. Each four-component 128-channel dH row is written once. The final sender sum reads the partials in increasing receiver-group order. Angular and radial derivatives use four slices of 16 floats per original edge, with the radial derivative in the constant harmonic slot.

Selection requires the full deterministic row path, one eligible fp32 spline convolution with 128 channels and 16 harmonics, a single system and at most half as many sparse rows as edges. The ordinary paths remain available for poor reuse, halo exchange, tiled or chunked execution, mixed precision, unsupported models and disabled NVRTC. Planning still requires space for the original full rows. CPU graph transfers, metadata caching across memory release and interactions with low-memory fallback need more work before production use. Check the sender signature before applying to another revision. Do not use this patch as a runtime option in a release.

## Earlier MP-0 measurements

These historical measurements used `a7a562f0`. See `31cf8ec7` for its corresponding experiment and patch adaptation instructions.

MP-0 medium, fp32, energy/forces/virial, one B200 per comparison. Two processes per mode in reverse order, each with 30 warmups and 40 samples per structure. Median of process medians. The device reports are snapshots. Allocations can retain an earlier, larger case.

|Cell|Edges|Sparse rows|Atomic ms|Deterministic ms|Grouped ms|Grouped change vs deterministic|
|---|---:|---:|---:|---:|---:|---:|
|SrTiO3 20,480|1,515,520|538,112|9.1460|10.1502|10.9642|+8.02%|
|Si 21,952|1,009,304|388,662|7.6246|8.2796|9.1740|+10.80%|
|Cu 19,652|1,532,856|504,334|9.6322|10.6284|11.3750|+7.03%|
|SrTiO3 40,000|2,960,000|1,203,239|18.6906|20.6152|22.2110|+7.74%|

The first SrTiO3 case used 1.513 GB of dH, geometry scratch and sparse metadata against 3.104 GB for ordinary per-edge dH. Its sender reduction fell from 0.481 to 0.178 ms. The receiver rose from 3.961 to 4.928 ms, and a geometry reduction cost another 0.158 ms. The grouped kernel used 114 registers and zero local bytes. The occupancy API reported two 256-thread blocks per SM. The host map raised median graph replacement plus force time from 16.45 to 31.88 ms. No hardware DRAM counters were collected.

For 60 NVE steps from identical velocities at 300 K, timestep 0.5 fs and skin 0.5 Å, with two rebuilds, full MD time rose from 10.987 to 12.855 ms/step. The maximum final coordinate difference was 1.77e−8 Å. The existing atomic path took 9.871 ms/step. Keep the production dispatch unchanged.
