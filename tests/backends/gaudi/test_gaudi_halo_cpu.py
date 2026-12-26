"""Gaudi domain row movement with the real TPC kernels compiled on the CPU (#433)."""
from types import SimpleNamespace

import numpy as np
import pytest

from turbomace.gaudi import GaudiModel, halo


class _Runtime:
    def __init__(self, directory):
        from support.tpc_kernels import Kernels

        src = {a: halo._kernel(a) for a in ("pack", "return_grad", "add", "unpack")}
        self.names = {s: a for a, s in src.items()}
        self.compiled = Kernels(directory, src)
        self.copies = 0

    def kernel(self, src):
        return self.names[src]

    def node(self, name, space, scalars, args, inputs):
        assert inputs == (1 if name == "return_grad" else 2)
        return name, space[0], scalars, args

    def launch(self, node, buffers):
        name, space, scalars, args = node
        tensors, params = self.compiled.signatures[name]
        assert len(tensors) == len(buffers) == len(args) and len(params) == len(scalars)
        values = {}
        for key, buf, (shape, dtype) in zip(tensors, buffers, args):
            arr = buf.view(np.float32 if dtype == "f32" else np.int32)
            values[key] = arr[:np.prod(shape)].reshape(shape[::-1])
        self.compiled.run(name, space, **values, **dict(zip(params, scalars)))

    def h2d(self, x, dst):
        self.copies += 1
        dst[:len(x)] = x


@pytest.fixture(scope="module")
def rt(tmp_path_factory):
    return _Runtime(tmp_path_factory.mktemp("halo"))


class _Buffers(dict):
    def get(self, key, size):
        if key not in self or self[key].nbytes < size:
            dtype = np.int32 if key in ("halo_owned", "halo_ghost") else np.float32
            self[key] = np.empty(size // 4, dtype=dtype)
        return self[key]


def _model(rt, columns, counts, blocks=None):
    """Two directions can share an atom, the third is empty. Ghost and owned IDs are interleaved on the card."""
    model = GaudiModel.__new__(GaudiModel)
    model.rt, model.buf = rt, _Buffers()
    model.bmeta = {"input": blocks or [(64, 0), (128, 1), (64, 2)]}
    n, (a, b, g) = 40, counts
    model.g = {"N": n + g + 3}
    model._n_owned = n
    model._node_sel = np.delete(np.arange(n + g + 3), [2, 5, 23])
    perm = np.random.default_rng(7).permutation(n + g)
    send, ghost = np.r_[np.arange(a), np.arange(b)], np.arange(n, n + g)
    model._halo = dict(send_idx=send, recv_idx=ghost, send_off=[0, a, a + b, a + b],
                       recv_off=[0, g // 2, g, g], cap=max(1, a + b, g) * columns)
    model._halo_rows = model._halo_device_rows(perm)
    return model


@pytest.mark.parametrize("columns", [64, 191, 512])
@pytest.mark.parametrize("counts", [(33, 21, 17), (0, 0, 4), (5, 1, 0), (0, 0, 0)])
def test_both_directions_match_host_order(rt, columns, counts):
    rng = np.random.default_rng(37)
    model = _model(rt, columns, counts)
    start = rt.copies
    owned, ghosts, mask = model._halo_rows
    assert mask.sum() == 40
    assert np.all(mask[owned] == 1) and np.all(mask[ghosts] == 0)
    for reverse in (False, True):
        data = rng.standard_normal(model._size("input")).astype(np.float32)
        reference = data.copy()
        packets = []
        for block in model._halo_blocks("input", reference):
            view = block.reshape(len(block), -1)
            send, recv = (ghosts, owned) if reverse else (owned, ghosts)
            incoming = rng.standard_normal((len(recv), view.shape[1])).astype(np.float32)
            size = columns // 64 * 64
            for c in range(0, view.shape[1], size):
                packets.append((view[send, c:c + size].copy(), incoming[:, c:c + size]))
            if reverse:
                np.add.at(view, owned, incoming)
                view[ghosts] = 0
            else:
                view[ghosts] = incoming

        def exchange(backward, w, out, dest):
            expected, source = packets.pop(0)
            assert backward == reverse and w == expected.shape[1] <= columns
            np.testing.assert_array_equal(out[:expected.size], expected.ravel())
            dest[:source.size] = source.ravel()

        model._halo["transport"] = SimpleNamespace(exchange=exchange)
        assert halo.move(model, "input", data, reverse)
        assert not packets
        np.testing.assert_array_equal(data, reference)
    assert rt.copies - start == int(len(owned) > 0) + int(len(ghosts) > 0)


@pytest.mark.parametrize("columns,channels", [(63, 64), (256, 48)])
def test_unsupported_shapes_stay_on_host_before_any_launch(rt, columns, channels):
    model = _model(rt, columns, (3, 4, 9), blocks=[(64, 0), (channels, 1)])
    for reverse in (False, True):
        assert not halo.move(model, "input", None, reverse)
    assert not model.buf
