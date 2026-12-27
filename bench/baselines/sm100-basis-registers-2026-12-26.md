# SM100 basis and mixed linear registers across five CUDA releases

26 December 2026, #1024. Source at `873370f6`. These are compiler
measurements. No GPU was used. Keep the current launch bounds pending
numerical checks and matched full-call timings on an idle B200.

## Basis kernels

Each cell gives registers per thread. Parentheses give nonzero spill
store/load bytes as reported by `ptxas`. The selected fp32 paths use 72
registers on all four CUDA 13 builds. The spills differ by view.
CUDA 12.9 builds the earlier implementation because the specialised fp32
path requires `__CUDA_ARCH__ == 1000` and CUDA 13 or newer.

| CUDA release | NVCC | One forward | One reverse | Grouped forward | Grouped reverse |
|---|---|---:|---:|---:|---:|
| 12.9.1 | 12.9.86 | 78 | 80 | 83 | 83 |
| 13.0.2 | 13.0.88 | 72 (16/16) | 72 | 72 | 72 |
| 13.1.1 | 13.1.115 | 72 | 72 | 72 | 72 |
| 13.2.0 | 13.2.51 | 72 | 72 | 72 | 72 |
| 13.3.0 | 13.3.33 | 72 | 72 | 72 (8/8) | 72 |

For fp64 the two reverse columns for each view separate the ordinary
and tensor-core derivative specialisations. None of the 30 entries
reported spill stores or loads.

| CUDA | One forward | One reverse | One tensor | Grouped forward | Grouped reverse | Grouped tensor |
|---|---:|---:|---:|---:|---:|---:|
| 12.9.1 | 130 | 148 | 128 | 128 | 150 | 128 |
| 13.0.2 | 130 | 150 | 134 | 128 | 146 | 128 |
| 13.1.1 | 132 | 150 | 128 | 130 | 146 | 128 |
| 13.2.0 | 132 | 150 | 128 | 132 | 150 | 128 |
| 13.3.0 | 132 | 148 | 128 | 132 | 150 | 128 |

In a disposable copy, reduce the fp32 forward launch bound from seven to
six minimum blocks per SM for these shapes. Both CUDA 13.0 and 13.1 then
use 80 registers and report 28/40 bytes on the single-element forward
kernel. Both 13.2 and 13.3 use 80 and report 8/8. The grouped forward
kernel uses 79, 80, 79 and 80 registers respectively with no spills.
All four reverse pairs still use 72 registers without spills. The change
therefore trades one view against the other on 13.3 and introduces
spills on the single-element view on 13.1 and 13.2.

## Mixed 128-column linear layers

For the 128 × 128 mixed specialisations the current bound is 256 threads
and two minimum blocks per SM. Both shapes use 128 registers
across all five releases. The table reports spill store/load bytes. The last two columns
come from a second build changing only these shapes to one minimum block.
Both then use **255 registers**. The reduction in spills for multiple
terms does not establish a speedup at the lower potential occupancy.

| CUDA | One term | Multiple terms | One term, one block | Multiple terms, one block |
|---|---:|---:|---:|---:|
| 12.9.1 | 176/188 | 160/172 | — | — |
| 13.0.2 | 20/20 | 104/216 | 8/8 | 12/8 |
| 13.1.1 | 8/8 | 72/188 | 12/12 | 4/4 |
| 13.2.0 | 12/12 | 40/88 | 12/12 | 4/4 |
| 13.3.0 | 12/12 | 40/88 | 12/12 | 4/4 |

The CUDA 13.3 pair reproduces the [December 15 measurements](b200-mixed-linear-2026-12-15.md).
The full-width warp choice also depends on CUDA major version. The
12.9 row is a compatibility measurement of the earlier path.
As a control, the separate-cross-term instantiations retained their
register counts and spill bytes in each modified CUDA 13 build.

## Reproduction

Use the TurboMACE sources at the commit above and a configured CUDA CMake
tree for the generated headers. Each release used its matching NVCC,
NVVM, CRT, runtime headers, CCCL and `cuobjdump` on Linux x86-64 with
GCC 14.2 and glibc 2.36 headers. The host-only cuBLAS and NVRTC declarations
came from CUDA 12.9. No CUDA runtime was linked. For each release set
`CUDA_ROOT`, `BUILD` and `HOST_HEADERS` to those locations and use a
separate output directory. The baseline commands from the repository root are

```bash
for unit in conv_f32 conv node_ops_f32; do
    "$CUDA_ROOT/bin/nvcc" --cubin --resource-usage -arch=sm_100 \
        -DCUB_WRAPPED_NAMESPACE=turbomace_cub -DTURBOMACE_OPENMP \
        -Icpp/include -I"$BUILD/generated" -Icpp/src/mesh \
        -isystem "$CUDA_ROOT/include" -isystem "$CUDA_ROOT/include/cccl" \
        -isystem "$HOST_HEADERS" -O3 -DNDEBUG -std=c++20 -Xcompiler=-fPIC \
        --expt-relaxed-constexpr -lineinfo -Xcompiler=-fopenmp -x cu \
        "cpp/src/cuda/cuda_$unit.cu" -o "$unit.cubin" 2>"$unit.log"
    "$CUDA_ROOT/bin/cuobjdump" --dump-resource-usage -arch sm_100 \
        "$unit.cubin" | c++filt >"$unit.resources"
    c++filt <"$unit.log" >"$unit.demangled"
done
```

Match complete template arguments between the compiler and cubin reports.
For each match check the register count and stack frame independently.
Use `ptxas` for spill bytes. Stack size, reported spill bytes and actual
device memory traffic are different quantities.

- For `k_basis_fwd<16, 2, SEG, Stripe, Single>` use `false, false, true`
  for one element and `true, true, false` for grouped senders. Follow
  `basis_launch` in `cuda_conv.cu`. The full single-element view needs
  at least 4,096 atoms. The striped grouped view needs at least 2,000.
- For `k_basis_bwd` take `16, 2, false, true, T, false, 1, true, Tensor`
  for one element and `16, 2, true, true, T, true, 0, false, Tensor` for
  grouped senders. Use fold zero and a false last argument. Use
  `T = float` with `Tensor = false` and `T = double` with both values.
  A compiled fp32 tensor variant is outside the selected paths.
- For `k_lin_mx` take `128, 0, 2, true, 128, 128, Multi` followed by
  four false flags, 128 rows and readout zero. Vary `Multi` only.
  The separate-cross-term control sets the `Separate` flag instead.

For the next hardware check use the moving Si and BaTiO₃ inputs of
the linked mixed linear study. For basis timing include unequal species
counts on either side of 2,000 atoms and complete one-element views on
either side of 4,096. Check dispatch, compare forces and strain with the
same radial path, and time full calls in both initial orders. Record
GPU clocks, wall time, atom-steps/s and peak process and device memory.
Profiler counters need a separate run.
