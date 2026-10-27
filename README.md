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
calc = tm.TurboMACECalculator(model)              # ASE
ts_model = tm.TorchSimModel(model)                # torch-sim
```

See `CONTRIBUTING.md` for the speed-first and clean-room rules.
