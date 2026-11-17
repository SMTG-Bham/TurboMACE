# Apple M1 Max, 17 November 2026 (#354)

TurboMACE `0ea829c5` (main after #392-#402 and #411-#412, plus the `metal-very-wide-1728` case) on an Apple M1 Max
(32-core GPU, 32 GB). No other benchmark, build or test process ran during the sets (checked with `ps`). The desktop
session kept about one core of background load. `manifest.json` lists the files, versions and conditions.

## Metal suite (`bench/configs/metal.json`, two rounds)

`metal-round1.json` and `metal-round2.json` are `bench.suite` reports. `summary-metal.txt` puts both rounds beside
the 28 October record. Medians of the two rounds agree within 0-7% in every case except `metal-torchsim-64` (18.5%).
Against 28 October most cases are 0-17% faster and `metal-att-64` 37% faster. `metal-64-energy` is 8% slower
(0.92 to 1.00 ms, near the launch floor).
`metal-round1.json` replaces `../m1max-metal.json` as the gate baseline.

The system of the published "Typical speed" row, `metal-very-wide-1728` (synthetic 128-channel model, diamond,
1728 atoms, engine call on host arrays with a cached graph), runs at **111,858 atom-steps/s** (15.45 and 15.50 ms
in the two rounds).

## TurboMACE Metal against Symmetrix-XL Metal (`bench.compare_serial`, two rounds)

MACE-MP-0 medium, rattled diamond cells from `bench.compare_common.make_structures`, energy + forces + stress
through ASE calculators, median of 20 steps after 3 warm-up steps, fp32. Both codes run on the Apple GPU in one
process, in Symmetrix-XL's virtual environment (TurboMACE built into it at this commit). Symmetrix-XL is run as a
black box through its public `Symmetrix(..., metal=True)` calculator with its default execution profile
(`execution_profile="speed"` was 2.5x slower on Metal in an earlier check).

| atoms | Symmetrix-XL (atom-steps/s) | TurboMACE (atom-steps/s) | ratio |
|---|---|---|---|
| 64 | 10,812 / 10,977 | 20,951 / 21,223 | 1.9x |
| 216 | 19,552 / 19,399 | 40,225 / 40,965 | 2.1x |
| 512 | 27,871 / 27,689 | 58,825 / 58,626 | 2.1x |
| 1000 | 30,870 / 31,185 | 67,473 / 68,284 | 2.2x |
| 1728 | 33,570 / 33,761 | 73,578 / 74,141 | 2.2x |

(round 1 / round 2). The two codes' forces differ by 1.8-3.1e-4 eV/A. TurboMACE is within about 2e-6 eV/A of
mace-torch, and Symmetrix-XL's default compact export is about 2e-4 eV/A from it on both its Metal and fp64 CPU
paths.

## CPU (`cpu-serial.json`, 10 threads)

MACE-MP-0 medium, same structures and protocol, 10 threads for every tool.

| atoms | mace-torch fp64 | TurboMACE fp64 | TurboMACE fp32 | symmetrix fp64 | symmetrix fp32 |
|---|---|---|---|---|---|
| 64 | 186 | 7,269 | 11,587 | 7,050 | 13,172 |
| 216 | 212 | 11,145 | 18,518 | 9,454 | 19,953 |
| 512 | 221 | 11,821 | 21,732 | 10,622 | 25,603 |
| 1000 | 205 | 12,307 | 23,108 | 10,669 | 27,067 |

`symmetrix` is wcwitt/symmetrix 0.3.0 (`0fb57e7`), built with GCC 16 and Kokkos Serial + OpenMP, through
`symmetrix.experimental.MACEFoundation` (the calculator symmetrix 0.3 uses for foundation models). TurboMACE fp64 is
1.03-1.18x symmetrix fp64 and 39-60x mace-torch. TurboMACE fp32 is 0.85-0.93x symmetrix fp32. TurboMACE was built
without `TURBOMACE_NATIVE` (generic arm64), symmetrix with `-mcpu=native`. Symmetrix-XL's CPU path on macOS is
single-threaded Kokkos Serial, so it is not in this table.

## Reproduce

```bash
python -m bench.suite run --config bench/configs/metal.json --output metal-round1.json --require-all
python -m bench.compare_serial --model mace128L1_epoch199.model --sizes 64,216,512,1000,1728 --steps 20 \
    --warmup 3 --threads 8 --tools symmetrix:gpu,turbomace:gpu --baseline symmetrix:gpu:fp32   # Symmetrix-XL venv
python -m bench.compare_serial --model mace128L1_epoch199.model --sizes 64,216,512,1000 --steps 20 --warmup 3 \
    --threads 10 --tools mace:cpu,turbomace:cpu:fp64,turbomace:cpu:fp32,symmetrix:cpu:fp64,symmetrix:cpu:fp32
```
