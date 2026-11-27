# MACE-MP-0 medium CPU comparisons

The serial ASE and native batched drivers evaluated the same trained model and rattled eight- and
64-atom cells against serial mace-torch on 27 November 2026. Each tool used one CPU thread and fp64.
The batched driver also evaluated two independent cells per call. The table gives the largest absolute
differences over the unperturbed structures.

| TurboMACE interface | Energy (eV/atom) | Force component (eV/Å) | Stress component (eV/Å³) |
| --- | ---: | ---: | ---: |
| ASE | 1.03e-9 | 2.87e-7 | 1.34e-8 |
| Native batch | 1.03e-9 | 4.41e-7 | 1.34e-8 |

The [serial](serial.json) and [batched](batched.json) records include timings from three calls after
one warm-up on a shared desktop. Controlled throughput comparisons and the GPU runs remain open.
The model field records the source checkpoint filename. Its SHA-256 is
`01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`.

Set `checkpoint` to the local model file before running these commands.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bench.compare_serial --model "$checkpoint" --sizes 8,64 --tools mace:cpu,turbomace:cpu \
  --threads 1 --steps 3 --warmup 1 --output serial.json
python -m bench.compare_batched --model "$checkpoint" --sizes 8,64 --batches 1,2 --device cpu \
  --tools mace-serial,turbomace-batch --baseline mace-serial --threads 1 --steps 3 --warmup 1 --output batched.json
```
