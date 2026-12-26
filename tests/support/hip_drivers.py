"""Exercise the HIP simulation policy at the graph boundary with real CPU kernels."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ase import Atoms

from turbomace import _hip_backend, load

CHECKPOINT = Path(__file__).resolve().parents[2] / "python/turbomace_doctor/data/doctor.tmace"


class NativeAllocationFailure(RuntimeError):
    pass


def structures():
    a = Atoms("HOH", positions=[[1., 1., 1.], [1.9, 1.2, 1.], [2.3, 2., 1.2]],
              cell=[[5.2, .1, -.1], [.4, 5.8, .2], [-.1, .5, 6.]], pbc=True)
    b = Atoms("CO", positions=[[.1, .2, .4], [4., .3, .2]], cell=[5., 5., 6.], pbc=True)
    for atoms in (a, b):
        atoms.set_velocities(np.arange(len(atoms) * 3).reshape(-1, 3) * .002)
    return [a, b]


def host_policy(monkeypatch, *, allow_explicit=False):
    # Select the HIP policy, keep real CPU kernels at the prepared-graph boundary.
    model = load(CHECKPOINT, radial="exact")
    cpu = load(CHECKPOINT, radial="exact")
    model.is_hip, model.device = True, "hip:2"
    observed = SimpleNamespace(memory=[], graphs=[], calls=[], released=[], fail_at=None, error=NativeAllocationFailure)

    def memory(index):
        observed.memory.append(index)
        return 64 << 30, 80 << 30

    def prepare(species, system, i, j, images, count, version):
        assert images.dtype == torch.int32
        observed.graphs.append(version)
        cpu.prepare_graph(species, system, i, j, images, count, version)

    def compute(pos, species, system, i, j, shifts, count, version, **kwargs):
        if i is None:
            assert j is None and shifts is None
            assert kwargs["cells"].is_contiguous()
            assert version == observed.graphs[-1]
        else:
            assert allow_explicit and i.dtype == j.dtype == torch.int32
            assert shifts.dtype == torch.float64 and shifts.is_contiguous()
        observed.calls.append((len(pos), version))
        if observed.fail_at == len(observed.calls):
            raise observed.error("injected")
        outputs = kwargs.pop("out", None)
        result = cpu.compute_torch(pos, species, system, i, j, shifts, count, version, **kwargs)
        if outputs is not None:
            # CPU has no static output buffers. Mirror resident writes so the
            # integrator reads the same buffers that its snapshots point to.
            for key, out in zip(("energy", "forces", "dE_dstrain"), outputs, strict=True):
                if out is not None:
                    out.copy_(result[key])
                    result[key] = out
        return result

    engine = model.engine
    model.engine = SimpleNamespace(synchronize=lambda: observed.released.append("wait"),
                                   release_workspace=lambda: observed.released.append("release"),
                                   set_present_elements=engine.set_present_elements)
    backend = SimpleNamespace(OutOfMemoryError=NativeAllocationFailure, mem_get_info=memory)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: backend)
    monkeypatch.setattr(_hip_backend, "resident_backend", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(model, "compute_torch", compute)
    monkeypatch.setattr(model, "prepare_graph", prepare)
    monkeypatch.setenv("TM_HIP_SIMULATION", "1")
    return model, observed
