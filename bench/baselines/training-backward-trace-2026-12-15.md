# What `loss.backward(inputs=trainable)` removes, PyTorch 2.3–2.9 (15 December 2026, #800)

`python -m bench.training_backward_trace ~/models/omat-0-medium.tmace --device cpu|cuda --repeats 6` (12 on CUDA)
on Baskerville `ncr-gpu06`: 8 threads of a Xeon Platinum 8568Y+ (shared node) and one NVIDIA B200. MACE-OMAT-0
medium in `TrainableProgram`, one step of the training guide (energies and forces with `create_graph=True`, energy +
force MSE against seeded targets, then the backward). PyTorch 2.3.1, 2.5.1 and 2.7.1 are the CPU wheels from
download.pytorch.org in a job-local overlay over the development environment (2.3.1 with numpy 1.26.4 and scipy
1.13.1); 2.8.0 is the CPU environment and 2.9.1+cu130 the CUDA one. The `torch>=2.3` floor is in `pyproject.toml`.
Raw rows: [`training-backward-trace-2026-12-15.json`](training-backward-trace-2026-12-15.json).

Nodes are the autograd engine's evaluated functions in one step (`autograd::engine::evaluate_function` events
under `torch.profiler`). The gradient difference is the largest over the trainable weights of
max |restricted − full| / max |full|. Times are medians of alternating steps.

| PyTorch | device | dtype | structure | nodes, `backward()` | nodes, `inputs=trainable` | weight-gradient difference | ms, `backward()` | ms, restricted |
|---|---|---|---|---:|---:|---:|---:|---:|
| 2.3.1 | cpu | fp32 | Si-64 | 2194 | 1973 | 2.5e-07 | 454.1 | 444.1 |
| 2.3.1 | cpu | fp32 | ethanol | 2194 | 1973 | 0.0e+00 | 49.3 | 48.1 |
| 2.3.1 | cpu | fp64 | Si-64 | 2194 | 1973 | 0.0e+00 | 727.1 | 709.0 |
| 2.3.1 | cpu | fp64 | ethanol | 2194 | 1973 | 0.0e+00 | 70.9 | 69.6 |
| 2.5.1 | cpu | fp32 | Si-64 | 2194 | 1973 | 2.5e-07 | 449.9 | 439.5 |
| 2.5.1 | cpu | fp32 | ethanol | 2194 | 1973 | 0.0e+00 | 49.5 | 48.1 |
| 2.5.1 | cpu | fp64 | Si-64 | 2194 | 1973 | 0.0e+00 | 759.1 | 736.8 |
| 2.5.1 | cpu | fp64 | ethanol | 2194 | 1973 | 0.0e+00 | 74.6 | 72.2 |
| 2.7.1 | cpu | fp32 | Si-64 | 2194 | 1973 | 2.8e-07 | 446.7 | 436.4 |
| 2.7.1 | cpu | fp32 | ethanol | 2194 | 1973 | 0.0e+00 | 49.5 | 48.3 |
| 2.7.1 | cpu | fp64 | Si-64 | 2194 | 1973 | 0.0e+00 | 768.1 | 736.8 |
| 2.7.1 | cpu | fp64 | ethanol | 2194 | 1973 | 0.0e+00 | 66.4 | 65.5 |
| 2.8.0 | cpu | fp32 | Si-64 | 2194 | 1973 | 2.4e-07 | 453.9 | 441.2 |
| 2.8.0 | cpu | fp32 | ethanol | 2194 | 1973 | 0.0e+00 | 49.6 | 48.1 |
| 2.8.0 | cpu | fp64 | Si-64 | 2194 | 1973 | 0.0e+00 | 761.0 | 724.2 |
| 2.8.0 | cpu | fp64 | ethanol | 2194 | 1973 | 0.0e+00 | 65.9 | 63.9 |
| 2.9.1 | cpu | fp32 | Si-64 | 1832 | 1639 | 2.5e-07 | 440.8 | 431.6 |
| 2.9.1 | cpu | fp32 | ethanol | 1832 | 1639 | 0.0e+00 | 47.8 | 46.3 |
| 2.9.1 | cpu | fp64 | Si-64 | 1832 | 1639 | 0.0e+00 | 701.8 | 678.9 |
| 2.9.1 | cpu | fp64 | ethanol | 1832 | 1639 | 0.0e+00 | 63.0 | 61.2 |
| 2.9.1 | cuda | fp32 | Si-64 | 1832 | 1639 | 1.6e-05 | 48.3 | 43.0 |
| 2.9.1 | cuda | fp32 | ethanol | 1832 | 1639 | 4.4e-06 | 51.3 | 45.1 |
| 2.9.1 | cuda | fp64 | Si-64 | 1832 | 1639 | 2.9e-14 | 49.3 | 44.3 |
| 2.9.1 | cuda | fp64 | ethanol | 1832 | 1639 | 1.6e-14 | 48.3 | 43.5 |

## Findings

- **The same branch is pruned on every version.** The restricted backward never runs a node the full one
  does not ("added" is 0 everywhere). It skips 221 of 2,194 nodes on 2.3–2.8 and 193 of 1,832 on 2.9.1, whose
  graph has fewer slicing nodes. The count does not depend on the structure.
- **What is pruned:** the geometry chain that ends in the position gradient. That is the edge vectors and lengths
  (`Sub`, `LinalgVectorNorm`, `Index`, `Slice`, `Select`), the radial basis and cutoff (`Exp`, `Pow`, `Sin`,
  `Cos`, `ClampMin`, `Reciprocal`, `MaskedFill`, 9 fused TorchScript graphs), and the final `AccumulateGrad`
  into the position leaf. The mixed weight–position derivatives that force matching needs stay.
- **Gradients:** bitwise identical in fp64 on the CPU for every version, and equal to 3e-14 on CUDA (whose
  scatter sums are unordered). In fp32 the difference is summation-order noise (≤ 3e-7 CPU, ≤ 2e-5 CUDA).
- **Time:** −1.3% to −4.8% per step on 8 CPU threads, and −9.9% to −12.0% on the B200 (launch-bound at these
  sizes), on every version. These are single-node figures on a shared machine; #885 has the idle-core rerun for
  2.8 and 2.9.1.
- **Memory:** no change on the CPU on any version beyond the noise of a resident-set measurement (table below), and
  peak allocation on the B200 is unchanged (242 → 241 MiB for ethanol, 3,107 → 3,107 MiB for Si-64 in
  fp64).

## CPU memory

`--memory`: the growth of the peak resident set over one step, each mode in a fresh process (4 threads). One sample
each, so differences of a few percent are noise; the one larger gap (2.5.1, fp64 Si-64) has the restricted step
higher and is not repeated by any other version.

| PyTorch | dtype | structure | MiB, `backward()` | MiB, restricted |
|---|---|---|---:|---:|
| 2.3.1 | fp64 | ethanol | 135 | 146 |
| 2.3.1 | fp64 | Si-64 | 1473 | 1480 |
| 2.3.1 | fp32 | ethanol | 70 | 67 |
| 2.3.1 | fp32 | Si-64 | 721 | 734 |
| 2.5.1 | fp64 | ethanol | 133 | 131 |
| 2.5.1 | fp64 | Si-64 | 1276 | 1487 |
| 2.5.1 | fp32 | ethanol | 69 | 76 |
| 2.5.1 | fp32 | Si-64 | 752 | 736 |
| 2.7.1 | fp64 | ethanol | 130 | 131 |
| 2.7.1 | fp64 | Si-64 | 1475 | 1475 |
| 2.7.1 | fp32 | ethanol | 68 | 69 |
| 2.7.1 | fp32 | Si-64 | 713 | 735 |
| 2.8.0 | fp64 | ethanol | 129 | 128 |
| 2.8.0 | fp64 | Si-64 | 1475 | 1468 |
| 2.8.0 | fp32 | ethanol | 70 | 67 |
| 2.8.0 | fp32 | Si-64 | 718 | 717 |
| 2.9.1 | fp64 | ethanol | 129 | 129 |
| 2.9.1 | fp64 | Si-64 | 1350 | 1377 |
| 2.9.1 | fp32 | ethanol | 74 | 68 |
| 2.9.1 | fp32 | Si-64 | 751 | 753 |
