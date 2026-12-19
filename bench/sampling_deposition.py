"""CUDA event timings for a single fp64 walker, excluding the model and CV."""

from types import SimpleNamespace

import numpy as np
import torch
from turbomace.cv import Distance
from turbomace.md import OPES, GridMetadynamics


def measure(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    samples = []
    for _ in range(5):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(100):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 10)
    return np.median(samples)


def run(spec, n):
    b = SimpleNamespace(
        S=1,
        items=[SimpleNamespace(index=0, pbc=np.zeros(3, bool))],
        pos=torch.zeros((2, 3), device="cuda", dtype=torch.float64),
        cell=torch.eye(3, device="cuda", dtype=torch.float64)[None],
        offsets=[0, 2],
    )
    spec.start(1, 0, n + 1, 1.0)
    state = spec.init_state(b)
    bound = spec.bind(b)
    x = b.pos.new_full((1, len(spec.cvs)), 0.5)
    if n:
        # Synthetic active centres, unit weight, fixed sigma and no compression.
        centres = torch.linspace(0.0, 1.0, n, dtype=x.dtype, device=x.device)
        bound.data[0, :n, 5] = centres
        bound.data[0, :n, 6] = 0.03
        bound.data[0, :n, 7] = 1.0
        state["count"].fill_(n)
        state["weights"].fill_(n)
        state["squares"].fill_(n)
    step = torch.tensor(n + 1, device=x.device)

    def evaluate():
        return bound.potential(x[:, None], state, step)

    evaluation = measure(evaluate)
    bound.pending = (
        state,
        step,
        x,
        evaluate()[0][:, 0],
        torch.ones(1, dtype=torch.bool, device=x.device),
    )

    def deposit():
        # Overwrite the same slot. Timing includes resetting the cursor; all
        # other scalar accumulators advance, without changing tensor shapes.
        state["count"].fill_(n)
        bound.commit()

    return evaluation, measure(deposit)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    print("method,dimension,kernels,evaluation_us,deposition_us")
    with torch.cuda.stream(torch.cuda.Stream()):
        cv = Distance(0, 1, mic=False)
        for n in (10, 100, 1000, 10000):
            spec = OPES(cv, 0.03, 300, 5, 0.3, 1, capacity=n + 1, fixed=True)
            print(f"OPES,1,{n},%.3f,%.3f" % run(spec, n))
        for d in (1, 2, 3):
            spec = GridMetadynamics(
                [cv] * d,
                [0.03] * d,
                0.01,
                300,
                5,
                1,
                capacity=2,
                axes=[np.linspace(0.0, 1.0, 65)] * d,
            )
            print(f"grid,{d},0,%.3f,%.3f" % run(spec, 0))
