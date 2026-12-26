"""Resident timing contracts. CPU tensors and a simulated runtime require no GPU."""
import json
from types import SimpleNamespace

import pytest

from bench import hip, suite


@pytest.mark.parametrize("device", ["hip", "hip:3", "cuda", "cuda:1"])
def test_resident_matrix(device, capsys):
    assert hip.main(["--list", "--device", device, "--scopes", "resident", "e2e", "ase"]) == 0
    listing = capsys.readouterr().out.splitlines()
    assert len(listing) == 24
    assert sum(f"{device} resident" in row for row in listing) == 8


@pytest.mark.parametrize("args", [["--scopes", "graph"], ["--scopes", "resident", "--sender", "wave"],
                                  ["--scopes", "resident", "--event-calls", "3"]])
def test_reject_unequal_host_and_cuda_graph_or_hip_flags(args):
    with pytest.raises(SystemExit):
        hip.main(["--list", "--device", "cuda:1", *args])


def test_resident_config_rejects_other_devices(tmp_path):
    config = tmp_path / "cases.json"
    config.write_text(json.dumps(hip.make_config(device="cpu", scopes=("resident",))))
    with pytest.raises(ValueError, match="resident requires"):
        suite.load_config(config)


@pytest.mark.parametrize("force,stress", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("version", [-1, 5])
def test_reuse_device_inputs_and_requested_outputs(force, stress, version):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    graph = SimpleNamespace(positions=np.zeros((4, 6))[:, ::2], species=np.arange(4),
                            system=np.array([0, 0, 1, 1]), sender=np.array([0, 3]),
                            receiver=np.array([1, 2]), shifts=np.zeros((2, 3)),
                            version=version, n_systems=2)
    calls = []

    def compute(*args, **kwargs):
        assert args[-1] == 2
        assert all(t.is_contiguous() for t in args[:-1])
        assert [t.dtype for t in args[:-1]] == [torch.float64] + 4 * [torch.int32] + [torch.float64]
        outputs = kwargs.pop("out")
        assert kwargs == dict(version=version, forces=force, virial=stress, check_geometry=False)
        for value, shape in zip(outputs, [(2,), (4, 3) if force else None, (2, 3, 3) if stress else None]):
            if shape is None:
                assert value is None
            else:
                assert value.shape == shape and value.dtype == torch.float64
        calls.append((*args[:-1], *outputs))
        return outputs[0].fill_(len(calls))

    run = suite._resident_call(torch, SimpleNamespace(compute_torch=compute), graph, "cpu", force, stress)
    first = run()
    assert first.tolist() == [1, 1]
    assert run() is first and first.tolist() == [2, 2]
    assert all(a is b for a, b in zip(*calls))


def test_hip_resident_requires_rocm_before_device_access(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA access"))
    with pytest.raises(suite.UnsupportedCase, match="ROCm PyTorch"):
        suite._worker({**suite.DEFAULTS, "device": "hip:2", "scope": "resident"})
