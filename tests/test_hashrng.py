"""Pins of the counter-based hash generators (F03): MD, DD and PIMD normals (``normals``) and the replica-exchange
uniforms (``hash_uniform``).

Checkpoints and restarts replay these counters, so their bits must not change. The normals are compared with a
frozen copy of the generator (log and cos may differ in the last bit between platforms, so no float goldens); the
uniforms and the integer mixing use only integer operations and power-of-two scaling, so they are pinned by their
bit patterns.
"""

import numpy as np
import pytest
import torch

from support.devices import requires_cuda
from turbomace._hashrng import STEP_MUL, fold_step, normals
from turbomace.domain_decomposition.system import _hash_normal
from turbomace.md.exchange import hash_uniform
from turbomace.md.integrators import hashed_normals
from turbomace.pimd.noise import counter_tag, hashed_keys, seed_tag, stage_seed


def _frozen_hash_normal(ids, seed, dim=3):
    """Verbatim copy of ``_hash_normal`` as it was before the generators shared a core."""
    real = torch.float32 if ids.device.type == "mps" else torch.float64
    out = []
    for k in range(2 * dim):
        x = ids.to(torch.int64) * 0x2545F491 + (seed * 2 * dim + k) * 0x632BE5AB + 0x9E3779B9
        for _ in range(3):
            x = x ^ (x >> 29)
            x = (x * 0x5851F42D4C957F2D) & 0x7FFFFFFFFFFFFFFF
            x = x ^ (x >> 31)
        out.append(((x >> 11).to(real) + 0.5) / float(1 << 52))
    u = torch.stack(out, dim=1)
    r = torch.sqrt(-2.0 * torch.log(u[:, :dim]))
    return r * torch.cos(2.0 * np.pi * u[:, dim:])


def _ids(device="cpu"):
    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 1 << 62, (4096,), generator=gen, dtype=torch.int64)
    ids = torch.cat([ids, torch.tensor([0, 1, 2, 3, (1 << 40) + 5, (1 << 63) - 1], dtype=torch.int64)])
    return ids.to(device)


KEYS = [0, 1, 2, 7, 12345, -3, (1 << 40) + 5, (1 << 62) - 1]


@pytest.mark.parametrize("stream", [0, 1, 5, (1 << 22), (1 << 22) + 2, 123456])
def test_pimd_normals_equal_the_dd_generator_bit_for_bit(stream):
    ids, out = _ids(), torch.empty((4102, 3), dtype=torch.float64)
    assert torch.equal(normals(ids, stream), _hash_normal(ids, stream, dim=3))
    assert torch.equal(normals(ids, stream, out=out), _frozen_hash_normal(ids, stream, dim=3))
    assert torch.equal(out, normals(ids, stream))


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2 * 11 + 1, (1 << 20) + 3, (1 << 23) + 9])
def test_hash_normal_matches_the_frozen_generator(dim, seed):
    ids = _ids()
    assert torch.equal(_hash_normal(ids, seed, dim), _frozen_hash_normal(ids, seed, dim))


@pytest.mark.metal
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch with the MPS backend")
@pytest.mark.parametrize("seed", [0, 3, (1 << 21) + 4])
def test_hash_normal_on_mps_matches_the_frozen_generator(seed):
    ids = _ids("mps")
    got = _hash_normal(ids, seed)
    assert got.dtype == torch.float32
    assert torch.equal(got.cpu(), _frozen_hash_normal(ids, seed).cpu())


def test_hashed_normals_take_a_device_step_counter():
    keys = _ids()[:256]
    for step in (0, 1, 999):
        assert torch.equal(hashed_normals(keys, torch.tensor(step), 41), hashed_normals(keys, step, 41))
        assert torch.equal(hashed_normals(keys, step, 41), _frozen_hash_normal(keys * 1_000_003 + step, 41))


def test_cpu_noise_follows_the_keys_in_another_default_device_context():
    keys = torch.arange(5, device="cpu")
    expected = _frozen_hash_normal(keys * STEP_MUL + 21, 17)
    with torch.device("meta"):
        actual = hashed_normals(keys, 21, 17)
    assert actual.device == keys.device and torch.equal(actual, expected)


def test_noise_checks_the_vector_and_output_before_dispatch():
    keys = torch.arange(5)
    with pytest.raises(ValueError, match="one-dimensional"):
        hashed_normals(keys[:, None], 21, 17)
    for bad in (torch.empty((5, 1)), torch.empty((1, 5, 3)), torch.empty((5, 3), device="meta")):
        with pytest.raises(ValueError, match="out"):
            hashed_normals(keys, 21, 17, out=bad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_noise_writes_only_the_requested_view(device, dtype):
    keys = torch.arange(9, device=device)
    whole = torch.full((len(keys), 3, 2), 5., device=device, dtype=dtype)
    for out in (whole[:, :, 0], whole[:, :, 0].contiguous()):
        want = hashed_normals(keys, 21, 17).to(dtype)
        assert hashed_normals(keys, 21, 17, out=out) is out
        torch.testing.assert_close(out, want, rtol=1.e-14, atol=1.e-15)
        assert (whole[:, :, 1] == 5.).all()


def test_noise_keeps_a_vector_of_steps_one_per_key():
    keys = torch.arange(6)
    out = torch.full((len(keys), 3), 5., dtype=torch.float64)
    for bad in (keys[:, None], keys[None, :], keys[:-1]):
        with pytest.raises(ValueError, match="step"):
            hashed_normals(keys, bad, 17)
        with pytest.raises(ValueError, match="step"):
            hashed_normals(keys, bad, 17, out=out)
    with pytest.raises(TypeError, match="integer"):
        hashed_normals(keys, keys.double(), 17, out=out)
    assert (out == 5.).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
def test_narrow_step_is_promoted_before_the_block_offset(device):
    """The first block fits in int32, the first offset above it does not."""
    keys = torch.arange(5, device=device)
    steps = torch.tensor([-1, 0, STEP_MUL - 1, STEP_MUL, 5 * STEP_MUL + 3], device=device, dtype=torch.int32)
    for step in (steps, steps[3], steps[3:4]):
        assert torch.equal(hashed_normals(keys, step, 17), hashed_normals(keys, step.long(), 17))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
def test_noise_reads_shared_storage_before_writing(device):
    """Both keys and the tensor-valued clock can be views of an output workspace."""
    from turbomace import _core

    for overlap in ("keys", "step"):
        buf = torch.full((1026, 3), 5., dtype=torch.float64, device=device)
        out = buf[1:-1]
        keys = torch.arange(len(out), device=device)
        want = hashed_normals(keys, STEP_MUL, 17)
        if overlap == "keys":
            keys = out.view(torch.int64).flatten()[:len(out)].copy_(keys)
            step = STEP_MUL
        else:
            step = out.view(torch.int64)[0, 0].fill_(STEP_MUL)
        if device == "cuda" and hasattr(_core, "_cuda_hash_normals"):
            # A direct write could race another thread's read of these inputs.
            from turbomace._hashrng import _native

            assert _native(keys, 17, 3, step, out) is None
        assert hashed_normals(keys, step, 17, out=out) is out
        torch.testing.assert_close(out, want, rtol=1e-14, atol=1e-15)
        assert (buf[[0, -1]] == 5.).all()


@pytest.mark.parametrize("dim", [1, 3])
@pytest.mark.parametrize("step", [None, 0, 17, STEP_MUL - 1, 5 * STEP_MUL + 3, 10**12, -5])
def test_cpu_loop_matches_the_tensor_operations_bit_for_bit(dim, step, monkeypatch):
    from turbomace import _hashrng

    ids, stream = _ids(), (1 << 22) + 2
    native = _hashrng._native(ids[::2], stream, dim, step, None)
    per_key = normals(ids[::2], stream, dim, step=None if step is None else torch.full((len(ids[::2]),), step))
    monkeypatch.setattr(_hashrng, "_native", lambda *a: None)
    want = normals(ids[::2], stream, dim, step=step)
    assert torch.equal(native, want) and torch.equal(per_key, want)
    assert torch.equal(normals(ids[::2], stream, dim, step=step, out=torch.empty_like(want)), want)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("step", [None, 0, 17, STEP_MUL - 1, 5 * STEP_MUL + 3, 10**12, -5])
def test_cuda_kernel_matches_the_tensor_operations(step, monkeypatch):
    """The kernel's integers are those of the tensor operations; its log and cos may round the last bit differently."""
    from turbomace import _core, _hashrng

    ids, stream = _ids("cuda"), (1 << 22) + 2
    steps = [step] if step is None else [step, torch.tensor(step, device="cuda")]
    calls = []
    kernel = _core._cuda_hash_normals
    monkeypatch.setattr(_core, "_cuda_hash_normals", lambda *a: calls.append(1) or kernel(*a))
    out = torch.empty((len(ids), 3), dtype=torch.float64, device="cuda")
    drawn = [normals(ids, stream, step=s) for s in steps] + [normals(ids, stream, step=steps[-1], out=out)]
    # (every second key is not contiguous)
    assert drawn[-1] is out and torch.equal(normals(ids[::2], stream, step=step), out[::2]) and len(calls) == len(steps) + 2
    monkeypatch.setattr(_hashrng, "_native", lambda *a: None)
    want = normals(ids, stream, step=step)
    for z in drawn:
        torch.testing.assert_close(z, want, rtol=1e-14, atol=1e-15)


def test_noise_does_not_come_back_on_the_next_atom():
    """Atom ``j + 1`` at step ``s`` and atom ``j`` at step ``s + 1,000,003`` once shared their numbers (#1092)."""
    keys = torch.arange(9)
    for step in (0, 17, STEP_MUL - 1, 5 * STEP_MUL + 3):
        now, later = (hashed_normals(keys, s, 41) for s in (step, step + STEP_MUL))
        assert not (now[1:] == later[:-1]).any()
        now, later = (hash_uniform(keys, s, 41) for s in (step, step + STEP_MUL))
        assert not (now[1:] == later[:-1]).any()


def test_fold_step_keeps_the_first_block_and_separates_the_others():
    first = [-5, -1, 0, 1, 999, STEP_MUL - 1]
    assert [fold_step(s) for s in first] == first
    steps = first + [STEP_MUL, 7 * STEP_MUL + 11, 10**9, 10**12]
    folded = [fold_step(s) for s in steps]
    assert fold_step(np.array(steps, dtype=np.int64)).tolist() == folded
    assert fold_step(torch.tensor(steps)).tolist() == folded
    assert [fold_step(torch.tensor(s)).item() for s in steps] == folded
    # The counters of block e of structure s fill [start, start + atoms * STEP_MUL): the smallest gap between two
    # starts is the number of atoms per structure up to which no counter repeats (10^9 steps, 64 structures here).
    starts = np.sort(np.array([(fold_step(e * STEP_MUL) + (s << 32) * STEP_MUL) % 2**64
                               for e in range(1000) for s in range(64)], dtype=np.uint64))
    assert np.diff(starts).min() / STEP_MUL > 1.6e7


def test_normals_take_keys_of_another_integer_type():
    """The native loop and kernel read int64 keys. Others take the tensor operations and give the same numbers."""
    keys = torch.arange(3, 40)
    assert torch.equal(normals(keys.int(), 2, step=7), normals(keys, 2, step=7))


def test_gaudi_noise_matches_across_a_block_boundary():
    from turbomace.gaudi.md_device import _Noise

    noise = _Noise(4, np.ones(4), 300.0, 5, False, "langevin")
    start = STEP_MUL - 16
    drawn = noise._draw(noise.keys, start, 12)
    for i in (0, 15, 16, noise.BLOCK - 1):
        np.testing.assert_allclose(drawn[i], hashed_normals(torch.arange(4), start + i, 12).numpy(), rtol=1e-12)


# bit patterns (float64 viewed as int64) of hash_uniform(KEYS, step, stream), captured before F03
UNIFORM_GOLDEN = {
    (0, 0): [4606786116850414149, 4603458039481306975, 4599387703022343786, 4590032402033504680,
             4605022724037693163, 4605898086571784281, 4603210582495181357, 4605264616159424317],
    (17, (1 << 23) + 4): [4606510101280354177, 4576403629125702464, 4595409626549840396, 4594228537890222884,
                          4602817491990867033, 4599953558622282626, 4602449949480610474, 4605145449341607709],
    (1000, 123456789): [4605100444321203387, 4597852651815489460, 4599672672832885978, 4594835811404362388,
                        4599061145757878306, 4602940896830699379, 4603837549458312579, 4598386538043455974],
}


@pytest.mark.parametrize("step_stream", list(UNIFORM_GOLDEN))
def test_exchange_uniforms_are_pinned(step_stream):
    step, stream = step_stream
    u = hash_uniform(torch.tensor(KEYS, dtype=torch.int64), step, stream)
    assert u.dtype == torch.float64
    assert u.view(torch.int64).tolist() == UNIFORM_GOLDEN[step_stream]


def test_pimd_key_mixing_is_pinned():
    assert [seed_tag(s) for s in (0, 1, 42, 2**40)] == [0, 4638492657455338183, 7520350252061745846,
                                                         1961748312491342770]
    assert [stage_seed(s, k) for s, k in ((0, 0), (5, 1), (5, 2), (123, 7))] == [
        0, 1822145782993319538, 3311074036835616275, 3904298805876552377]
    assert hashed_keys(torch.tensor(KEYS, dtype=torch.int64)).tolist() == [
        0, 4638492657455338183, 6741216715318752284, 2315982097350512167, 4008602489343238574,
        6741216715318752284, 8194109727456061010, 2976097721879460894]
    assert counter_tag(seed_tag(42), torch.tensor(9)).item() == 8607016947626192905
