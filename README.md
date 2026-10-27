# TurboMACE

Fast, standalone inference for [MACE](https://github.com/ACEsuit/mace) interatomic potentials. The backend is C++/CUDA, and you call it from Python directly, through ASE, or as a torch-sim model.

```bash
pip install -e .                                  # builds the C++ (and CUDA, if nvcc is found) backend
turbomace-export mace.model -o model.tmace        # needs torch + mace-torch, once
```

```python
import turbomace as tm
model = tm.load("model.tmace", device="cpu")      # or "cuda"
res = model.compute(positions, numbers, cell, pbc) # energy, forces, stress
model32 = tm.load("model.tmace", device="cuda", precision="fp32")  # float32 features, float64 API
calc = tm.TurboMACECalculator(model)              # ASE
ts_model = tm.TorchSimModel(model)                # torch-sim
```

See `CONTRIBUTING.md` for the speed-first and clean-room rules.

## Status

| Area | State |
|---|---|
| Exporter + torch reference executor | 20 architecture variants match mace-torch to ~1e-15 |
| CPU engine (OpenMP + BLAS/Accelerate) | Exact mode within 1e-10 eV/atom of mace-torch. Spline mode ~1e-8 eV/atom, ~2e-6 eV/Å |
| ASE calculator, torch-sim model (Verlet skin), torch autograd op, native cell-list neighbour list | Done and tested |
| CUDA engine | Written, and passes clang host/device checks (`scripts/check_cuda_syntax.sh`). **Not yet compiled with nvcc or run.** Use `scripts/cluster/build.sh` then `test.slurm` |
| Charge/spin `embedding_specs` (from `atoms.info`, torch-sim state, or `features=`), AttResidual block | Done (CPU tested; CUDA syntax-checked) |
| Not supported yet | LAMMPS pair style, Metal backend, CUDA graphs |

MACE-MP-medium, fp64, M1 Max (10 threads), energy + forces + stress:

| Atoms | 64 | 216 | 512 | 1000 |
|---|---|---|---|---|
| Speedup vs mace-torch | 20× | 28× | 30× | 33× |

Profile any run with `TM_PROFILE=1`.

Note: mace-torch's Chebyshev radial basis has no autograd, so its forces omit the radial term. TurboMACE's forces are the true derivative, checked against finite differences.
