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
        assert halo._move(model, "input", data, reverse)
        assert not packets
        np.testing.assert_array_equal(data, reference)
    assert rt.copies - start == int(len(owned) > 0) + int(len(ghosts) > 0)


@pytest.mark.parametrize("columns,channels", [(63, 64), (256, 48)])
def test_unsupported_shapes_stay_on_host_before_any_launch(rt, columns, channels):
    model = _model(rt, columns, (3, 4, 9), blocks=[(64, 0), (channels, 1)])
    for reverse in (False, True):
        assert not halo._move(model, "input", None, reverse)
    assert not model.buf


@pytest.mark.parametrize("dims", [(2, 1, 1), (2, 2, 1), (2, 2, 2)])
def test_domain_system_routes_owner_rows_and_ghost_gradients(rt, monkeypatch, dims):
    """Actual DomainSystem graphs and kernels, with messages copied between CPU threads."""
    import threading

    import torch
    from ase import Atoms

    from support.thread_comm import run_ok
    from turbomace.domain_decomposition import DistributedAtoms, DomainSystem, Grid
    from turbomace.gaudi import hccl

    class Wire:
        def __init__(self, runtime, comm):
            self.comm = comm
            self.count = self.builds = 0
            self.closed = False

        def configure(self, send_rank, recv_rank, send_off, recv_off):
            self.send = send_rank, send_off
            self.recv = recv_rank, recv_off
            self.builds += 1

        def exchange(self, backward, width, send, recv):
            def pieces(buf, side):
                peers, off = side
                t = torch.from_numpy(buf)
                return [t[i * width:j * width] for i, j in zip(off, off[1:])], peers

            a, b = (self.recv, self.send) if backward else (self.send, self.recv)
            self.comm.exchange(*pieces(send, a), *pieces(recv, b))
            self.count += 1

        def close(self):
            self.closed = True

    monkeypatch.setattr(hccl, "_HcclHalo", Wire)
    # The CPU intrinsics share their emulated launch dimensions.
    lock, launch = threading.Lock(), rt.launch

    def serial(*args):
        with lock:
            launch(*args)

    monkeypatch.setattr(rt, "launch", serial)
    at = Atoms("C100", scaled_positions=np.random.default_rng(42).uniform(size=(100, 3)),
               cell=[11., 12., 9.], pbc=True)
    ranks = int(np.prod(dims))

    def rank_main(rank, comm):
        grid = Grid(at.cell.array, ranks, 3.2, dims=dims)
        local = DistributedAtoms.from_replicated(at, grid, rank, "cpu")
        engine = GaudiModel.__new__(GaudiModel)
        engine.rt, engine.buf, engine._node_sel, engine.dispersion = rt, _Buffers(), None, None
        engine.bmeta, engine.steps, engine.species_vals = {"input": [(64, 0), (64, 1)]}, [("conv", 0, 0, "input")], ()
        model = SimpleNamespace(engine=engine, device="hpu", r_max=3.2, species_of=np.asarray,
                                prepare_graph=lambda *a: None)
        dom = DomainSystem(model, local, comm, halo_transport="hccl", halo_buffer_mb=.04)
        wire = dom._hccl

        def compute(pos, *args, **kwargs):
            n = len(pos)
            engine.g = {"N": n}
            perm = np.random.default_rng(rank).permutation(n)
            engine._halo_rows = engine._halo_device_rows(perm)
            data = np.zeros(engine._size("input"), np.float32)
            ids = np.r_[local.ids.numpy(), dom.ghost_ids.numpy()]
            values = (ids[:, None] * 512 + np.arange(256)[None, :]).astype(np.float32)
            values = values[perm]
            slices = [(0, 64), (64, 256)]
            blocks = engine._halo_blocks("input", data)
            for block, (i, j) in zip(blocks, slices):
                view = block.reshape(n, -1)
                view[perm < len(local)] = values[perm < len(local), i:j]
            engine._halo_forward("input", data)
            for block, (i, j) in zip(blocks, slices):
                np.testing.assert_array_equal(block.reshape(n, -1), values[:, i:j])
            engine._halo_backward("input", data)
            counts = np.bincount(dom._send_idx.numpy(), minlength=len(local))
            factors = np.r_[counts + 1, np.zeros(dom.n_gh)][perm]
            for block, (i, j) in zip(blocks, slices):
                np.testing.assert_array_equal(block.reshape(n, -1), factors[:, None] * values[:, i:j])
            return {"node_energy": torch.ones(n, dtype=torch.float64)}

        model.compute_torch = compute
        try:
            for _ in range(2):
                dom.build()
                assert dom.compute(forces=False, stress=False)["energy"] == len(at)
                assert engine._halo is None
            assert wire.builds == 2 and wire.count >= 8
        finally:
            dom.close()
        assert wire.closed and dom._hccl is None
        dom.close()
        return wire.count

    assert len(set(run_ok(ranks, rank_main))) == 1


def test_ranks_reject_mismatched_transports_before_initialisation():
    from support.thread_comm import run_ranks
    from turbomace.domain_decomposition import DomainSystem, Grid

    def rank_main(rank, comm):
        model = SimpleNamespace(device="hpu", engine=SimpleNamespace(halo_host=True))
        grid = Grid(np.eye(3) * 12., 2, 3.)
        DomainSystem(model, SimpleNamespace(grid=grid), comm, halo_transport="hccl" if rank else "host")

    _, errors = run_ranks(2, rank_main)
    assert set(errors) == {0, 1}
    assert all(isinstance(e, ValueError) and "agree" in str(e) for e in errors.values())
