"""Compare device history updates to the CPU reference, including chunk rejection."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from turbomace.cv import Distance
from turbomace.md import OPES, GridMetadynamics, Metadynamics


def replay(spec, device, *, interpret=False):
    b = SimpleNamespace(
        S=2,
        items=[SimpleNamespace(index=i, pbc=np.zeros(3, bool)) for i in range(2)],
        pos=torch.zeros((6, 3), dtype=torch.float64, device=device),
        cell=torch.eye(3, dtype=torch.float64, device=device)[None].repeat(2, 1, 1),
        offsets=np.array([0, 3, 6]),
        system=torch.arange(2, device=device).repeat_interleave(3),
    )
    spec.start(2, 0, 26, 1.0)
    state = spec.init_state(b)
    b.comp_state = [state]
    bound = spec.bind(b)
    if interpret and isinstance(spec, OPES) and spec.compression:
        from turbomace.md._opes_cuda import Compression

        bound.cuda_compression = Compression(spec, b.pos)
    forces = torch.zeros_like(b.pos)
    energy = torch.zeros(2, dtype=torch.float64, device=device)
    strain = torch.zeros_like(b.cell)
    outputs = []
    saved = {}
    for step in [*range(16), *range(11, 27)]:
        if step == 11 and len(outputs) == 16:
            for k, v in saved.items():
                state[k].copy_(v)
            if hasattr(bound, "restore_grid"):
                bound.restore_grid()
        b.step = step
        for i in range(2):
            b.pos[i * 3 + 1, 0] = 1 + 0.17 * np.sin(step * 0.33 + i)
            b.pos[i * 3 + 2, 1] = 1 + 0.12 * np.cos(step * 0.5 - i)
        bound.apply(
            b, step, energy.zero_(), forces.zero_(), strain.zero_(), initial=step == 0
        )
        outputs.append(
            torch.cat(
                [
                    energy,
                    forces.flatten(),
                    strain.flatten(),
                    *(state[k] for k in spec.fields),
                ]
            )
        )
        if step == 10:
            saved = {k: v.clone() for k, v in state.items()}
    return torch.stack(outputs).cpu(), bound.data.cpu()


@pytest.mark.cuda
@pytest.mark.parametrize("method", ["direct", "grid", "opes", "explore", "adaptive"])
@pytest.mark.parametrize("walkers", [None, (0, 0)])
def test_device_sampling(method, walkers):
    capacity = 34 if walkers else 17
    interpret = os.getenv("TRITON_INTERPRET") == "1"
    if not torch.cuda.is_available() and not interpret:
        pytest.skip("CUDA unavailable")
    cv = [Distance(0, 1, mic=False), Distance(0, 2, mic=False)]
    if method in ("direct", "grid"):
        cls = GridMetadynamics if method == "grid" else Metadynamics
        options = {"axes": [np.linspace(0, 2, 51)] * 2} if method == "grid" else {}
        spec = cls(
            cv,
            [0.1, 0.15],
            0.02,
            300.0,
            5.0,
            2,
            capacity=capacity,
            walkers=walkers,
            **options,
        )
    else:
        spec = OPES(
            cv,
            [0.1, 0.15],
            300.0,
            5.0,
            0.3,
            2,
            capacity=capacity,
            walkers=walkers,
            compression=1.0,
            explore=method == "explore",
            adaptive=4 if method == "adaptive" else 0,
            minimum=0.025,
        )
    reference = replay(spec, "cpu")
    actual = replay(spec, "cpu" if interpret else "cuda", interpret=interpret)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b, atol=1.0e-12, rtol=1.0e-10)
