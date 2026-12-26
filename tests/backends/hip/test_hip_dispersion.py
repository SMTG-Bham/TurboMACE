"""Exercise the HIP dispersion boundary with actual CPU contexts, then gate device work on ROCm."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from turbomace import Dispersion, _core, _hip_backend, _hip_torch, load
from turbomace.dispersion import _DispersionState, _host_module
from support.hip_drivers import CHECKPOINT


@pytest.mark.parametrize("device", ["hip:", "hip:1.0", "hip:-1", "hip:²", "hip:2147483648"])
def test_malformed_index_fails_before_import(monkeypatch, device):
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: pytest.fail("unexpected HIP load"))
    with pytest.raises(ValueError, match="device"):
        Dispersion(method="pbe").create_context([1], device)


def test_build_without_device_dispersion(monkeypatch):
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: SimpleNamespace())
    with pytest.raises(RuntimeError, match="rebuild"):
        Dispersion(method="pbe").create_context([1], "hip")


@pytest.fixture
def contexts(monkeypatch):
    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("requires the CPU dispersion reference")
    host = _host_module()
    created = []

    class Context:
        def __init__(self, numbers, kind, parameters, device, skin, charge, ewald, indices):
            assert device == 2
            self.ctx = host.HostDispersionContext(numbers, kind, parameters, skin, charge, ewald, indices=indices)
            self.calls = []
            self.fail = False
            created.append(self)

        def set_charge(self, value):
            self.ctx.set_charge(value)

        def evaluate(self, *args):
            return self.ctx.evaluate(*args)

        def compute_ptr(self, *args):
            self.calls.append(args)
            assert args[-2:] == (71, True)
            if self.fail:
                raise RuntimeError("EEQ convergence failure")
            # All pointers are to real CPU tensors in this test.
            self.ctx.compute_ptr(*args[:-2], 0, True)

    backend = SimpleNamespace(has_experimental_dispersion=True, DispersionContext=Context)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: backend)
    monkeypatch.setattr(_hip_backend, "resident_backend", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: SimpleNamespace(cuda_stream=71))
    return created


def _batch():
    # The two systems have disjoint, nonconsecutive indices and different periodicity.
    x = torch.tensor([[1., 1., 1.], [0., 0., 0.], [1.96, 1., 1.], [.87, .3, 0.],
                      [.76, 1.93, 1.], [-.45, 1., .1]], dtype=torch.float64)
    z = torch.tensor([8, 8, 1, 1, 1, 1], dtype=torch.int32)
    sy = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.int32)
    cell = torch.tensor([[[10., 1., 0.], [0., 9., 0.], [.1, .2, 11.]],
                         [[9., 0., .4], [0., 10., 0.], [.1, .6, 12.]]], dtype=torch.float64)
    pbc = torch.tensor([[False, False, False], [True, True, False]])
    return x, z, sy, cell, pbc


def _dispersion(kind):
    return Dispersion(model=kind, method="pbe", atm=True, skin=.8, cutoff={"disp2": 7., "cn": 6., "disp3": 5.})


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("forces,virial,node", [(False, False, False), (True, False, True), (False, True, True),
                                               (True, True, True)])
def test_host_and_resident_interleaved_updates(contexts, kind, forces, virial, node):
    config = _dispersion(kind)
    x, z, sy, cell, pbc = _batch()
    sp = (z == 8).int()
    state = _DispersionState(config, [1, 8], "hip:2")
    cpu = _DispersionState(config, [1, 8], "cpu")
    shapes = [(2,), (6, 3), (2, 3, 3), (6,)]
    buffers = [torch.empty(shape, dtype=torch.float64) if need else None
               for shape, need in zip(shapes, (True, forces, virial, node))]
    fences = []

    def short_range(*args):
        assert args[12:16] == tuple(v.data_ptr() if v is not None else 0 for v in buffers)
        for val in buffers:
            if val is not None:
                val.fill_(.125)

    engine = SimpleNamespace(compute_ptr=short_range, wait_stream=lambda stream: None, record_stream=fences.append)
    model = SimpleNamespace(engine=engine, _hip_dispersion=True, _dispersion_state=state, dispersion=config,
                            _prepared=(10, 6, 8, 2), _hx_id=None, _flush_notices=lambda: None)

    def evaluate(charge, numbers=z):
        return _hip_torch.compute(model, x, sp, sy, None, None, None, 2, 10, forces, virial, None,
                                  node, False, cell, buffers, pbc=pbc, total_charges=charge, atomic_numbers=numbers)

    for step, charges in enumerate(([0., .5], [-1., 0.], [0., .5])):
        x[0, 2] += .01
        cell[1, 1, 0] += .02
        result = evaluate(charges)
        assert result["energy"] is buffers[0]
        assert len(contexts) == 2
        assert all(len(c.calls) == step + 1 for c in contexts)
        assert fences == [71] * (step + 1)
        expected = [np.full(v.shape, .125) if v is not None else None for v in buffers]
        synchronous = [a.copy() if a is not None else None for a in expected]
        for target, values in ((cpu, expected), (state, synchronous)):
            data = target.prepare(sp, sy, 2, 10, cell, pbc, z, charges)
            target.add_host(*data, x.numpy(), *values)
        for res, sync, ref in zip(buffers, synchronous, expected):
            if ref is not None:
                np.testing.assert_allclose(res.numpy(), ref, atol=1e-12, rtol=0.)
                np.testing.assert_allclose(sync, ref, atol=1e-12, rtol=0.)

    old = buffers[0].clone()
    with pytest.raises(ValueError, match="disagree"):
        evaluate([0., .5], z + 1)
    torch.testing.assert_close(buffers[0], old, atol=0, rtol=0)
    contexts[1].fail = True
    with pytest.raises(RuntimeError, match="EEQ convergence failure"):
        evaluate([0., .5])
    assert len(fences) == 5
    contexts[1].fail = False
    evaluate([0., .5])
    torch.testing.assert_close(buffers[0], old, atol=1e-12, rtol=0)


@pytest.mark.hip
@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_combined_model_on_amd(monkeypatch, kind, precision):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD device")
    if not getattr(_hip_backend.load_backend(), "has_experimental_dispersion", False):
        pytest.skip("HIP dispersion disabled at build time")
    from turbomace.neighbors import batched_neighbor_list

    monkeypatch.setenv("TM_HIP_DISPERSION", "1")
    config = _dispersion(kind)
    dev = torch.device("cuda", torch.cuda.current_device())
    model = load(CHECKPOINT, device=f"hip:{dev.index}", precision=precision, dispersion=config)
    reference = load(CHECKPOINT, device="cpu", precision=precision, dispersion=config)
    x, z, sy, cell, pbc = _batch()
    sp = torch.tensor(model.species_of(z.numpy()), dtype=torch.int32)
    i, j, _, images = batched_neighbor_list(x, cell, pbc, model.r_max + .4, sy.long(), 2, compact=True)
    images = images.int()
    reference.prepare_graph(sp, sy, i, j, images, 2, 663)
    species, system = sp.to(dev), sy.to(dev)
    model.prepare_graph(species, system, i.to(dev), j.to(dev), images.to(dev), 2, 663)
    stream = torch.cuda.Stream(device=dev)
    buffers = tuple(torch.empty(shape, dtype=torch.float64, device=dev)
                    for shape in ((2,), (6, 3), (2, 3, 3), (6,)))
    stream.wait_stream(torch.cuda.current_stream(dev))
    for step, q in enumerate(([0., .5], [-1., 0.], [0., .5])):
        x[2, 1] += .01
        cell[1, 1, 0] += .02
        args = dict(pbc=pbc, total_charges=q, atomic_numbers=z, node_energy=True)
        cpu = reference.compute_torch(x, sp, sy, None, None, None, 2, 663, cells=cell, **args)
        with torch.cuda.stream(stream if step != 1 else torch.cuda.current_stream(dev)):
            result = model.compute_torch(x.to(dev), species, system, None, None, None, 2, 663, out=buffers,
                                         cells=cell.to(dev), host_cells=cell, **args)
            values = {k: v.cpu() for k, v in result.items()}
        tol = 2e-5 if precision == "fp32" else 2e-9
        for key in cpu:
            torch.testing.assert_close(values[key], cpu[key], atol=tol, rtol=tol)
