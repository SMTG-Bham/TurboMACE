"""torch-sim batched MD step time: TurboMACE vs mace-torch's torch-sim model (CPU, fp64)."""

import os
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch_sim as ts  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from bench_cpu import structure  # noqa: E402

from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.torchsim import TorchSimModel  # noqa: E402


def md_time(model, state, n_steps=10):
    integ = ts.integrators.nvt_langevin_init(state, model, kT=torch.tensor(0.025), seed=0) \
        if hasattr(ts.integrators, "nvt_langevin_init") else None
    st = integ
    step = ts.integrators.nvt_langevin_step
    st = step(st, model, dt=torch.tensor(1e-3 * 10.18), kT=torch.tensor(0.025))
    t0 = time.perf_counter()
    for _ in range(n_steps):
        st = step(st, model, dt=torch.tensor(1e-3 * 10.18), kT=torch.tensor(0.025))
    return (time.perf_counter() - t0) / n_steps, st


def main():
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/.cache/mace/20231203mace128L1_epoch199model")
    torch.set_default_dtype(torch.float64)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    prog = export_model(raw)
    for n_sys, rep in [(1, 3), (8, 2), (4, 3)]:
        atoms = [structure(rep) for _ in range(n_sys)]
        n_atoms = sum(len(a) for a in atoms)
        res = {}
        for name, model in [
            ("mace", MaceTorchSimModel(raw, device=torch.device("cpu"), dtype=torch.float64,
                                       compute_stress=False)),
            ("turbomace", TorchSimModel(load(prog), compute_stress=False, skin=0.5)),
        ]:
            state = ts.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
            t, _ = md_time(model, state, n_steps=5 if name == "mace" else 20)
            res[name] = t
        print(f"{n_sys:3d} systems, {n_atoms:5d} atoms: mace-torch {res['mace']*1e3:8.1f} ms/step"
              f"   turbomace {res['turbomace']*1e3:7.1f} ms/step   x{res['mace']/res['turbomace']:.1f}"
              f"   ({n_atoms/res['turbomace']:.0f} atom-steps/s)")


if __name__ == "__main__":
    main()
