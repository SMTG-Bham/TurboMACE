# Single-element fp32 spline convolution on RTX 3060

18 December 2026. GeForce RTX 3060 12 GB, WSL2, CUDA 12.3 build,
GCC 11.4, PyTorch 2.8.0+cu128. These are desktop measurements. The
shared desktop was outside the suite's controlled CPU environment.

Both builds used `37ec70192d5f97af315a13550fcff29132b540b9`. The
candidate compiled the fp32 translation unit against `cuda_conv.cu`
with only the SM86 lower bound and species check changed (file SHA-256
`23a9c6b4eb520266201f5bdbfeabe12399632f354af7a4745cf030657bb6c581`).
The fp64 object was reused. The independent SM100 and AVX-512 changes
were absent from both builds. Extension SHA-256 in control → candidate order

- `0aee57a935bf700021177bd8d87a73274184c4fd7275c65274fb761ff8ef5797`
- `79b7c9b240eb6d8defad3f7eb3e7e53f2a17d4a9d993f9d6a5be3931321f737a`

## Resident-graph calls

The r2SCAN program had SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.
Both processes used one host thread, default fp32 spline settings and
cached CUDA graph inputs. Timing includes allocation, energy, forces and
virial. It excludes graph construction and host transfers.

The launcher supplied the following Si fixture to the `bench.suite` worker
in place of the standard random three-species bulk fixture.

```python
from ase.build import bulk

for repeat in [(3, 3, 3), (4, 4, 3)]:
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    atoms.rattle(0.05, seed=13)
```

Use the model cutoff without skin. The 216-atom graph has 9,668 directed
edges and the 384-atom graph has 17,100. Each worker ran 32 warm-ups and
seven synchronised blocks of 30 calls. The control ran first at 216 and
second at 384. Both rows passed `python -m bench.suite compare` at 3%.
Peak process RSS excludes the subsequent CPU oracle.

| Atoms | Wall ms | Saved | Atom-steps/s | Peak RSS MiB | PyTorch peak bytes |
|---:|---:|---:|---:|---:|---:|
| 216 | 1.0285 → 0.9699 | 5.70% | 210,017 → 222,714 | 4,239.9 → 4,241.9 | 331,264 |
| 384 | 1.5941 → 1.5120 | 5.15% | 240,895 → 253,975 | 4,240.6 → 4,241.2 | 580,608 |

PyTorch peaks were unchanged and exclude native engine allocations.
The device-wide snapshots after timing stayed at 2,012.5 and 2,022.5 MiB.
Maximum candidate errors against CPU fp64 exact radial inference were
1.023e-7 eV/atom, 1.152e-6 eV/Å and 4.372e-9 eV/Å³. Both builds warned
about sampled fp32 spline error of 1.25e-7 at the 1e-7 table tolerance.

Separate CUDA event medians over three blocks of 30 calls after 32
warm-ups gave 1.008 → 0.943 ms and 1.629 → 1.492 ms respectively.
Energies matched exactly between builds. The maximum force difference
on the two affected sizes was 2.86e-7 eV/Å. The unchanged 512 and 4,096
atom controls differed by less than 1%. A broader trial slowed down
64 atoms, which retain their original schedule.

## Profile

Separate 40-call `TM_PROFILE=1` runs, candidate/control/control/candidate,
put median forward convolution at 0.253–0.254 → 0.197–0.202 ms for
216 atoms and 0.426–0.447 → 0.325–0.327 ms for 384. Backward convolution
was 0.360 → 0.349 ms and 0.563 → 0.565–0.566 ms respectively.
The fp32 Si replay test checked the 511-atom dispatch, changed positions,
an isolated atom and explicit scheduling overrides. On this WSL2 installation
PyTorch must load before the extension so its CUDA 12.8 nvJitLink library
is available.
