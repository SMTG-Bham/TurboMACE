# Classical MD with a native distance restraint on one A100 (#729)

A native harmonic O–H distance restraint took 0.387 ms per complete MD step for a single 96-atom box. Across 32 boxes it took 2.063 ms for the whole batch. The native bias adds 33–75 µs to the unbiased step over these batch sizes. Both PLUMED host interfaces were measured with the same restraint and kernel.

| Boxes × 96 atoms | Unbiased (ms) | Device restraint (ms) | PLUMED Python (ms) | PLUMED C++ (ms) | Speedup vs faster PLUMED host interface |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.354 | 0.387 | 1.473 | 1.491 | 3.80× |
| 8 | 0.714 | 0.784 | 1.796 | 1.623 | 2.07× |
| 32 | 1.988 | 2.063 | 2.954 | 2.940 | 1.42× |

## Measurement

Each system is a periodic, 32-water box at 300 K. MACE-OFF23 small used fp32 features on an A100-SXM4-80GB. Langevin MD used a 0.5 fs timestep. The O–H restraint had a centre of 0.96 Å and a stiffness of 20 eV/Å². PyTorch was 2.13.0, with a CUDA 12.6 native build. The host backends used the same PLUMED 2.10.2 kernel on one thread. The Python binding came from the 2.9.3 module and the C++ interface linked the 2.10.2 wrapper. Timings exclude COLVAR output.

The reported time is the difference between 220-step and 20-step runs divided by 200, measured after warm-up and reported as the median of three repeats. In a separate allocation, the device and default PLUMED paths took 0.365 and 1.212 ms at one box, 0.759 and 1.612 ms at eight, and 2.054 and 2.922 ms at 32. Forcing an unbiased run to synchronize each step in that allocation cost 0.884, 0.968 and 2.189 ms respectively.

```bash
python -m bench.plumed_md --model off23-small.tmace --device cuda --structures 1 8 32 \
    --variants none native plumed plumed-cpp --output bias-comparison.json
```

## Correctness

The native path uses the same device step counter in a moving protocol on eager steps and graph replay. The CUDA regression checks bitwise equality of trajectories, bias, CV, work and conserved-energy logs across both modes, with equal graph-chunk and host-sync counts for the biased and unbiased runs. CPU tests check energy, force, stress and volume against PLUMED for both walls, a moving restraint and restrained NPT with continuous and Monte Carlo barostats. Central differences of the full bias energy check forces and isotropic pressure. Five umbrella windows on a harmonic trap recover the quadratic free-energy profile with both WHAM and MBAR within the test's sampling and binning tolerance.

## Unbiased performance

On the same A100, four interleaved comparisons ran the pre-change driver from `929e5f56` and the native-bias driver with the bias argument omitted. Each arm used three repeats, subtracting a 20-step run from an 820-step run. The medians of the four round medians were 0.2825 ms for both drivers at one box and 0.6315 ms for both drivers at eight boxes (round medians rounded to 0.001 ms). Both comparisons meet the 3% regression threshold. The whole-step timings above were also collected on this base before the integration rebase.
