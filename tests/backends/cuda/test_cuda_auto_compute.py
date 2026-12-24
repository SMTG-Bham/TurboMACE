"""Automatic list reuse is exclusive to eligible single-structure CUDA calls."""
import os

import numpy as np
import pytest
from ase.build import bulk

from support.devices import requires_cuda
from turbomace import load

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(autouse=True)
def narrow_lists(monkeypatch):
    """These tests follow the narrow lists. ``_check_wide`` turns the 2 A ones on."""
    monkeypatch.setenv("TM_SKIN_ROWS", "0")


@pytest.fixture(scope="module", params=["synthetic", "TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def potential(request):
    if request.param == "synthetic":
        from support.helpers import make_model
        from turbomace.export.mace_export import export_model

        source = export_model(make_model(seed=9, zs=(6, 8, 14, 22, 56), r_max=6.,
                                         num_interactions=2, avg_num_neighbors=50.))
    else:
        source = os.getenv(request.param)
        if not source:
            pytest.skip(f"set {request.param} to an exported model")
    model = load(source, device="cuda", precision="fp64")
    # Establish process-wide reduction settings before testing the dispatch switch.
    model.compute(_atoms(), skin=0.)
    return model


@pytest.fixture
def model(potential, monkeypatch):
    monkeypatch.setattr(type(potential), "_sm100_repeated", lambda self: True)
    for name in ("TM_DETERMINISTIC", "TM_PACKED_IO", "TM_CRYSTAL_AUTO"):
        monkeypatch.delenv(name, raising=False)
    potential._auto_nl = potential._auto_probe = None
    potential._auto_skip = potential._auto_backoff = 0
    return potential


def _atoms(repeat=4):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    atoms.rattle(.025, seed=1)
    return atoms


@pytest.mark.parametrize("export", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_sm80_mixed_auto_compute(monkeypatch, export):
    """Bare and singleton calls share a checked list, even across stream and output changes."""
    import torch
    from turbomace import _auto_skin

    path = os.getenv(export)
    if torch.cuda.get_device_capability() != (8, 0) or not path:
        pytest.skip(f"requires SM80 and {export}")
    m = load(path, device="cuda", precision="mixed", radial="spline")
    a = _atoms(3)
    m.compute(a, skin=0.)  # initialise the process-wide native reduction mode
    for key in ("TM_DETERMINISTIC", "TM_PACKED_IO", "TM_CG_LEAN", "TM_SM80_AUTO_SKIN"):
        monkeypatch.delenv(key, raising=False)

    # Delay fresh evaluations until after replay so they cannot displace
    # the prepared graph or hide stale data in an earlier returned array.
    frames = []

    def record(arg, stress=True):
        out = m.compute(arg, stress=stress)
        frames.append((a.copy(), arg is a, stress, out))

    monkeypatch.setenv("TM_SM80_AUTO_SKIN", "0")
    record(a)
    record([a])
    assert getattr(m, "_auto_probe", None) is None and getattr(m, "_auto_nl", None) is None
    monkeypatch.delenv("TM_SM80_AUTO_SKIN")
    record([a])
    assert m._auto_probe is not None and getattr(m, "_auto_nl", None) is None
    a.positions[0, 0] += .001
    record(a)
    nl = m._auto_nl
    assert nl is not None and nl.n_builds == 1
    for i, arg in enumerate(((a,), a, [a], iter([a]))):
        a.positions[-1, 1] += .001
        with torch.cuda.stream(torch.cuda.Stream()):
            record(arg, stress=i != 2)
        assert m._auto_nl is nl and m._auto_hits == i + 1

    # Re-establish the stress layout after changing the output shape.
    record(a)
    record(a)
    fixed = m._skin_rec["fixed"]
    from turbomace import _core
    with monkeypatch.context() as ctx, torch.cuda.stream(torch.cuda.Stream()):
        ctx.setenv("TM_STATIC_IO", "0")
        ctx.setattr(_core, "_skin_fixed_motion", lambda *_: pytest.fail("missed mixed native hit"))
        a.positions[0, 0] += .001
        record([a])
        assert m._skin_rec["fixed"] is fixed

    # The last atom falls outside the admission sample. Only an all-site
    # check detects its displacement and the subsequent label change.
    a.positions[-1, 1] += .35
    record(a)
    assert m._auto_nl is not nl
    for change in ("species", "cell", "pbc"):
        record([a])
        nl = m._auto_nl
        assert nl is not None
        if change == "species":
            a.numbers[-1] = 8
        elif change == "cell":
            a.set_cell(a.cell.array * .94, scale_atoms=True)
        else:
            a.pbc[1] = False
        record(a)
        assert m._auto_nl is not nl

    # A cached model decision cannot mask a live opt-out.
    record([a])
    assert m._auto_nl is not None
    with monkeypatch.context() as ctx:
        ctx.setattr(_auto_skin, "_run", lambda *_: pytest.fail("disabled automatic list"))
        ctx.setenv("TM_SM80_AUTO_SKIN", "0")
        record(a)
        record([a])
        ctx.setenv("TM_SM80_AUTO_SKIN", "1")
        ctx.setenv("TM_DETERMINISTIC", "1")
        record(a)

    for atoms, single, stress, result in frames:
        fresh = m.compute(atoms if single else [atoms], stress=stress, skin=0.)
        assert result.keys() == fresh.keys()
        for key, value in fresh.items():
            assert np.shape(result[key]) == np.shape(value)
            tol = {"energy": len(atoms) * 1e-6, "forces": 1e-5, "stress": 1e-7}[key]
            np.testing.assert_allclose(result[key], value, rtol=0, atol=tol)


@pytest.fixture(scope="module", params=["TM_REPEATED_MP0", "TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def portable_model(request):
    path = os.getenv(request.param)
    if not path:
        pytest.skip(f"set {request.param} to an exported model")
    model = load(path, device="cuda", precision="fp32")
    # As for fp64 above, initialise the process-wide CUDA reduction mode
    # before individual tests toggle the Python dispatch setting.
    model.compute(_atoms(), skin=0.)
    return model


@pytest.fixture
def portable_fp32(portable_model, monkeypatch):
    # The suite enables deterministic mode, which bypasses automatic lists.
    # Restore the public default for each call-path test, including isolated runs.
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    portable_model._auto_nl = portable_model._auto_probe = None
    portable_model._auto_skip = portable_model._auto_backoff = 0
    return portable_model


def test_portable_auto_compute(portable_fp32, monkeypatch):
    """The same checked list serves bare, sequence and generator calls."""
    from turbomace._testing import bulk_structures

    m = portable_fp32
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    monkeypatch.setattr(type(m), "_sm100_repeated", lambda self: False)
    monkeypatch.setattr(m, "_auto_skin_supported", None, raising=False)
    m._auto_nl = m._auto_probe = None
    a, = bulk_structures(216, 1, [1, 6, 8], seed=13)

    def check(arg, single=False, stress=True):
        out = m.compute(arg, stress=stress)
        tight = m.compute(a if single else [a], skin=0, stress=stress)
        assert out.keys() == tight.keys()
        for k in out:
            assert np.shape(out[k]) == np.shape(tight[k])
            tol = {"energy": len(a) * 1e-6, "forces": 1e-5, "stress": 1e-7}[k]
            np.testing.assert_allclose(out[k], tight[k], rtol=0, atol=tol)
        return out

    check([a])
    assert m._auto_nl is None
    first = check((a,))
    assert first["energy"].shape == (1,) and first["stress"].shape == (1, 3, 3)
    nl = m._auto_nl
    assert nl is not None
    saved = {k: v.copy() for k, v in first.items()}
    a.positions[-1, 1] += .002
    check(a, single=True, stress=False)
    check(iter([a]))
    assert m._auto_nl is nl and m._auto_hits == 2
    for k in saved:
        np.testing.assert_array_equal(first[k], saved[k])
    a.set_cell(a.cell.array * 1.0001, scale_atoms=True)
    check([a])
    assert m._auto_nl is nl
    # The last atom is outside the admission sample.
    a.positions[-1, 1] += .35
    check([a])
    assert m._auto_nl is not nl
    for change in ("species", "cell", "pbc"):
        check([a])
        nl = m._auto_nl
        assert nl is not None
        if change == "species":
            a.numbers[-1] = 8 if a.numbers[-1] != 8 else 1
        elif change == "cell":
            a.set_cell(a.cell.array * .94, scale_atoms=True)
        else:
            a.pbc[0] = False
        check([a])
        assert m._auto_nl is not nl


@pytest.mark.parametrize("repeat", [3, 6])
def test_portable_current_cell(portable_fp32, monkeypatch, repeat):
    """An expired list can keep labels, but never stale images, shifts or volume."""
    from turbomace import _auto_skin

    m = portable_fp32
    for name in ("TM_DETERMINISTIC", "TM_CG_LEAN", "TM_ASE_DEVICE_LIST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_auto_skin, "_build_width", lambda *args: .12)
    m._auto_nl = m._auto_probe = None
    a = _atoms(repeat)
    m.compute([a])
    first = m._auto_nl._ref
    species = m._topo_dev[1]
    a.cell[1, 0] += .017
    a.positions[-1] += a.cell[1]  # wrapped site forces a new image search
    rebuilt = m.compute([a])
    ref = m._auto_nl._ref
    assert ref is not first and ref["dev"][2] is not first["dev"][2]
    assert ref["direct"] != ref["version"] and m._topo_dev[1] is species
    assert "search_prep" not in ref
    frames = [(a.copy(), rebuilt)]
    for factor in (1.001, .9995, 1.):
        a.set_cell(ref["cell"] * factor, scale_atoms=True)
        frames.append((a.copy(), m.compute([a])))
        assert m._auto_nl._ref is ref and m._prepared is None
    # A new label outside the sample must invalidate the device rows.
    a.numbers[-1] = 8
    frames.append((a.copy(), m.compute([a])))
    assert m._topo_dev[1] is not species
    for atoms, out in frames:
        tight = m.compute([atoms], skin=0)
        for key, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(out[key], tight[key], rtol=0, atol=tol)


def test_portable_auto_bypass_and_oom(portable_fp32, monkeypatch):
    import torch

    m = portable_fp32
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    m._auto_nl = m._auto_probe = None
    a = _atoms(3)
    for _ in range(2):
        m.compute([a[:7]])
        m.compute([a, a])
        m.compute([a], node_energy=True)
        m.compute([a], max_atoms=len(a))
        m.compute([a], skin=0)
    assert m._auto_nl is None and m._auto_probe is None
    fresh = m.compute([a])

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(type(m), "_compute_skin_cuda", fail)
    out = m.compute([a])
    assert m._auto_nl is None and m._auto_probe is None
    for k in fresh:
        np.testing.assert_allclose(out[k], fresh[k], rtol=0, atol=1e-5)


def test_portable_auto_size_limits(portable_fp32, monkeypatch):
    """A cached layout decision must never admit an out-of-range sequence."""
    from turbomace import _auto_skin

    m = portable_fp32
    monkeypatch.setattr(_auto_skin, "_run", lambda *args: True)
    monkeypatch.setattr(m, "_auto_skin_supported", (False, True), raising=False)
    a = _atoms(17)
    for n, expected in [(7, None), (8, True), (63, True), (64, True), (215, True), (216, True),
                        (13824, True), (13825, True), (17576, True), (17577, True),
                        (32768, True), (32769, None)]:
        assert _auto_skin.evaluate(m, a[:n], stress=True, single=False) is expected


@pytest.mark.parametrize("n", [8, 32, 63, 64, 127, 128, 192, 215])
def test_portable_small_reuse(portable_fp32, monkeypatch, n):
    m = portable_fp32
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    m._auto_nl = m._auto_probe = None
    a = _atoms(3)[:n]
    m.compute([a])
    assert m._auto_nl is None
    # A large independent displacement should not seed a padded list.
    a.positions[0, 0] += .09
    m.compute([a])
    assert m._auto_nl is None
    a.positions[-1, 0] += .001
    m.compute(a)
    nl = m._auto_nl
    assert nl is not None
    for step in (.001, .35):
        a.positions[-1, 2] += step
        out = m.compute([a])
        assert (m._auto_nl is nl) == (step == .001)
        fresh = m.compute([a], skin=0)
        for key, tol in (("energy", n * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(out[key], fresh[key], atol=tol, rtol=0)


def test_portable_bounded_motion(portable_fp32, monkeypatch):
    from turbomace import _auto_skin

    m = portable_fp32
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    m._auto_nl = m._auto_probe = None
    a = _atoms(3)
    x = a.positions.copy()
    m.compute([a])
    a.positions[::2, 0] += .2
    m.compute([a])
    wide = m._auto_nl
    assert wide is not None and wide.skin == .8
    a.positions[:] = x
    # The two largest centred residuals still sum to less than .8
    # at .6. A larger excursion outside the sample must expire the list.
    for move in (0., .6, .9):
        a.positions[-1, 1] = x[-1, 1] + move
        out = m.compute([a])
        assert (m._auto_nl is wide) == (move < .8)
        fresh = m.compute([a], skin=0)
        for key, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(out[key], fresh[key], atol=tol, rtol=0)

    for change in ("cell", "pbc", "large"):
        a = _atoms(3)
        m._auto_probe = None
        assert _auto_skin._build_width(m, a, None, True) is None
        a.positions[0, 0] += .5 if change == "large" else .2
        if change == "cell":
            a.cell[0, 0] += .001
        elif change == "pbc":
            a.pbc[1] = False
        assert _auto_skin._build_width(m, a, None, True) is None
    m._auto_nl = m._auto_probe = None


def test_portable_width_after_expiry(portable_fp32, monkeypatch):
    from turbomace import _auto_skin

    m = portable_fp32
    a = _atoms(3)
    nl = _auto_skin.SkinGraphBuilder(m.r_max, m.species_of, skin=.64, backend="cuda")
    nl.topology(a)
    a.positions[0, 0] += .35
    for hits, width in [(11, 1.), (12, .8), (19, .8), (20, .64)]:
        monkeypatch.setattr(m, "_auto_hits", hits, raising=False)
        assert _auto_skin._build_width(m, a, nl, True) == width
    m._auto_probe = None


def test_portable_large_oom(portable_fp32, monkeypatch):
    """A failed padded search must fall back without a cached topology."""
    import torch
    from turbomace import _auto_skin

    m = portable_fp32
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    m._auto_nl = m._auto_probe = None
    a = _atoms(16)
    m._auto_probe = len(a), a.cell.array.copy(), a.positions[::len(a) // 16].copy()
    attempted = []

    def fail(*args, **kw):
        attempted.append(True)
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(_auto_skin.SkinGraphBuilder, "topology", fail)
    assert _auto_skin.evaluate(m, a, stress=True, single=False) is None
    assert attempted and m._auto_nl is None and m._auto_probe is None


def test_portable_admission_preserves_bare_policy(portable_fp32, monkeypatch):
    from turbomace import _auto_skin

    m = portable_fp32
    monkeypatch.setattr(m, "_auto_skin_supported", (True, True))
    monkeypatch.setattr(_auto_skin, "_run", lambda m, a, stress, portable: portable)
    a = _atoms(2)
    assert _auto_skin.evaluate(m, a[:8], stress=True, single=True) is True
    monkeypatch.setattr(m, "_auto_skin_supported", (True, False))
    assert _auto_skin.evaluate(m, a[:8], stress=True, single=True) is False
    assert _auto_skin.evaluate(m, a[:7], stress=True, single=True) is None
    monkeypatch.setattr(m, "_auto_skin_supported", (True, True))
    assert _auto_skin.evaluate(m, a, stress=True, single=True) is False
    assert _auto_skin.evaluate(m, a, stress=True, single=False) is True
    for portable, expected in [(False, .32), (True, None)]:
        m._auto_probe = len(a), a.cell.array.copy(), a.positions[::4].copy()
        a.positions[0, 0] += .09
        assert _auto_skin._build_width(m, a, None, portable) == expected
    m._auto_probe = None


def _compare(model, a, **kw):
    got = model.compute(a, **kw)
    fresh = model.compute(a, skin=0., **kw)
    assert got.keys() == fresh.keys()
    for key in fresh:
        np.testing.assert_allclose(got[key], fresh[key], rtol=0, atol=1.e-10 * (len(a) if key == "energy" else 1))
    return got


@pytest.mark.parametrize("repeat", [2, 4, 8])
def test_automatic_build_and_reuse(model, repeat):
    a = _atoms(repeat)
    _compare(model, a)
    assert model._auto_nl is None
    a.positions += .001
    first = _compare(model, a)
    nl = model._auto_nl
    assert nl is not None and nl.n_builds == 1
    first["forces"].fill(np.nan)
    a.positions[-1] += .002
    _compare(model, a, stress=False)
    assert model._auto_nl is nl and model._auto_hits == 1
    model.compute(a, skin=.5)
    explicit = model._skin_nl
    _compare(model, a)
    assert model._skin_nl is explicit and model._auto_nl is nl
    assert model._auto_hits == 2


def test_auto_revalidates_all_atoms_and_cell(model):
    a = _atoms()
    model.compute(a)
    _compare(model, a)
    nl = model._auto_nl
    # The last site is outside the admission sample. Its motion can
    # bring a previously omitted neighbour through the physical cutoff.
    a.positions[-1, 0] += .4
    _compare(model, a)
    assert model._auto_nl is not nl
    nl = model._auto_nl
    a.set_cell(a.cell.array * .999, scale_atoms=True)
    _compare(model, a)
    assert model._auto_nl is nl
    a.set_cell(a.cell.array * .90, scale_atoms=True)
    _compare(model, a)
    assert model._auto_nl is not nl
    for field in ("species", "pbc"):
        _compare(model, a)
        nl = model._auto_nl
        assert nl is not None
        if field == "species":
            a.numbers[-1] = 6
        else:
            a.pbc[1] = False
        _compare(model, a)
        assert model._auto_nl is not nl


def test_sm100_singleton_limits(model, monkeypatch):
    from turbomace import _auto_skin

    monkeypatch.setattr(model, "_auto_skin_supported", (True, False), raising=False)
    monkeypatch.setattr(_auto_skin, "_run", lambda m, a, stress, portable: not portable)
    a = _atoms(26)
    for n in (7, 8, 64, 32768, 32769, 131072, 131073):
        assert _auto_skin.evaluate(model, a[:n], True, False) is (True if 8 <= n <= 131072 else None)


def test_sm100_singleton_reuses_checked_topology(model):
    """Mix all three sequence forms, bare calls and changing output flags."""
    a = _atoms()
    model.compute([a])
    a.positions += .001
    previous = None
    for i, arg in enumerate(((a,), [a], iter([a]), a, [a])):
        stress = i != 2
        a.positions[-1, 0] += .001
        result = model.compute(arg, stress=stress)
        nl = model._auto_nl
        assert nl is not None and (previous is None or nl is previous)
        previous = nl
        expected = model.compute(a if arg is a else [a], skin=0., stress=stress)
        assert result.keys() == expected.keys()
        for key, value in expected.items():
            assert np.shape(result[key]) == np.shape(value)
            np.testing.assert_allclose(result[key], value, rtol=0, atol=1e-10 * (len(a) if key == "energy" else 1))
        result["forces"].fill(np.nan)
    a.positions[-1, 0] += .4
    got = model.compute([a])
    assert model._auto_nl is not previous
    fresh = model.compute([a], skin=0.)
    np.testing.assert_allclose(got["forces"], fresh["forces"], rtol=0, atol=1.e-10)


def test_auto_ignores_ineligible_calls(model, monkeypatch):
    a = _atoms()
    for _ in range(2):
        model.compute([a, a])
        model.compute([a], skin=0.)
        model.compute(a, skin=0.)
        model.compute(a, max_atoms=len(a))
        model.compute(a, node_energy=True)
        model.compute(a, forces=False)
        for key, value in (("TM_DETERMINISTIC", "1"), ("TM_PACKED_IO", "0")):
            with monkeypatch.context() as m:
                m.setenv(key, value)
                model.compute(a)
    assert model._auto_nl is None and model._auto_probe is None
    model.compute(a)
    _compare(model, a)
    assert model._auto_nl is not None
    # Unrelated structures and a change in size must not reuse the graph.
    _compare(model, a[np.arange(len(a))[::-1]])
    assert model._auto_nl is None
    _compare(model, _atoms(2))
    assert model._auto_nl is None


def test_auto_prioritises_crystal_and_recovers_from_oom(model, monkeypatch):
    import torch

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    model.compute(a)
    model.compute(a)
    assert model._crystal_plan is not None and model._auto_nl is None
    a.rattle(.025)
    model.compute(a)

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    with monkeypatch.context() as m:
        m.setattr(type(model), "_compute_skin_cuda", fail)
        _compare(model, a)
    assert model._auto_nl is None
    model.compute(a)
    _compare(model, a)
    assert model._auto_nl is not None


@pytest.mark.parametrize("stress", [False, True])
def test_fresh_small_integer_images(model, monkeypatch, stress):
    from turbomace import _auto_skin

    a = _atoms(2)
    a.cell[1, 0] += .57
    a.positions[::4] += a.cell[1]
    a.pbc[2] = False
    results = []
    original = _auto_skin._fresh_small

    def observe(*args):
        ret = original(*args)
        results.append(ret is not None)
        return ret

    monkeypatch.setattr(_auto_skin, "_fresh_small", observe)
    monkeypatch.delenv("TM_CG_LEAN", raising=False)
    first = _compare(model, a, stress=stress)
    old = first["forces"].copy()
    _compare(model, a[::-1], stress=stress)
    np.testing.assert_array_equal(first["forces"], old)
    monkeypatch.setenv("TM_CG_LEAN", "0")
    _compare(model, a, stress=stress)
    assert results == [True, True, False]


def test_fresh_small_oom(model, monkeypatch):
    import torch
    from turbomace import _auto_skin

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(_auto_skin, "_fresh_small", fail)
    _compare(model, _atoms(2))
    assert model._auto_probe is None and model._auto_nl is None


@pytest.mark.parametrize("n", [4097, 8192, 32768])
def test_sm100_stable_bins(monkeypatch, n):
    """The native bin order, shifts and error flags match the full torch search."""
    import torch

    from turbomace import _core
    from turbomace.neighbors import batched_neighbor_list

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 neighbour dispatch")
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 16
    a = a[:n]
    a.rattle(.03, seed=1)
    a.positions[3] += a.cell[0]
    pos = torch.as_tensor(a.positions, device="cuda")
    system = torch.zeros(n, dtype=torch.int64, device="cuda")
    cell = a.cell.array[None]
    orig = _core._nl_radix
    calls = []

    def track(*args):
        calls.append(args[0])
        return orig(*args)

    monkeypatch.setattr(_core, "_nl_radix", track)

    def search():
        return batched_neighbor_list(pos, cell, a.pbc[None], 6., system, 1, compact=True, trusted_system=True)

    monkeypatch.setenv("TM_NL_FUSE_SMALL", "0")
    s0, r0, _, h0 = search()
    assert not calls
    monkeypatch.setenv("TM_NL_FUSE_SMALL", "1")
    s1, r1, _, h1 = search()
    assert calls
    for x, y in ((s0, s1), (r0, r1), (h0, h1)):
        assert torch.equal(x, y)
    pos[-1] = pos[-2]
    with pytest.raises(RuntimeError, match="coincident"):
        search()
    pos[-1, 0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite"):
        search()


@pytest.mark.parametrize("repeat", [2, 4])
def test_prepared_hit_rechecks_slots(model, monkeypatch, repeat):
    import torch
    from turbomace import _auto_skin

    monkeypatch.delenv("TM_CG_LEAN", raising=False)
    monkeypatch.setenv("TM_STATIC_IO", "1")
    a = _atoms(repeat)
    model.compute(a)
    model.compute(a)  # topology and pinned slots
    calls = []
    original = _auto_skin._prepared

    def trace(*args):
        ret = original(*args)
        calls.append(ret is not None)
        return ret

    monkeypatch.setattr(_auto_skin, "_prepared", trace)
    a.positions[-1, 1] += .001
    saved = model.compute(a)
    expect = {k: np.array(v, copy=True) for k, v in saved.items()}
    assert calls == [True]
    with torch.cuda.stream(torch.cuda.Stream()):
        a.positions[0, 0] -= .001
        model.compute(a)
    assert calls[-1]
    # A new output layout cannot use the old slots, even for the same graph.
    model.compute(a, stress=False)
    assert not calls[-1]
    model.compute(a, stress=False)
    assert calls[-1]
    model._io()._grow_in(model._io()._in_dev.numel() + 1)
    model.compute(a, stress=False)
    assert not calls[-1]
    _compare(model, a, stress=False)
    assert calls[-1]
    model.compute(a)
    assert not calls[-1]  # explicit zero replaced the engine graph
    monkeypatch.setenv("TM_CG_LEAN", "0")
    _compare(model, a)
    assert not calls[-1]
    for k, v in saved.items():
        np.testing.assert_array_equal(v, expect[k])


def test_automatic_width_responds_to_short_lived_lists(model):
    a = _atoms(4)
    x = a.positions.copy()
    widths = set()
    # A common translation preserves every pair. Move two sublattices
    # in opposite directions so that the skin really is exhausted.
    for i in range(48):
        a.positions[::2, 0] = x[::2, 0] + .03 * i
        a.positions[1::2, 0] = x[1::2, 0] - .03 * i
        model.compute(a)
        if model._auto_nl is not None:
            widths.add(model._auto_nl.skin)
    assert widths == {.16, .32, .64, 1.}
    # A jump on a site outside the sample must invalidate even a widened list.
    wide = model._auto_nl
    a.positions[-1, 1] += .65
    _compare(model, a)
    assert model._auto_nl is not wide
    # A genuinely unrelated geometry should still revert to the tight path.
    a.positions[::2, 0] += 2.
    _compare(model, a)
    assert model._auto_nl is None


def test_fixed_cell_rebuild_keeps_only_invariant_inputs(model, monkeypatch):
    import torch

    from turbomace import _auto_skin

    # Hold the skin constant so every deliberate jump expires this list.
    monkeypatch.setattr(_auto_skin, "_build_width", lambda *args: .12)
    monkeypatch.delenv("TM_CG_LEAN", raising=False)
    monkeypatch.delenv("TM_ASE_DEVICE_LIST", raising=False)
    a = _atoms()
    a.cell[1, 0] = 1.25
    model.compute(a)
    old = model._auto_nl._ref
    species = model._topo_dev[1]
    a.positions[-1] += a.cell[1]
    model.compute(a)
    ref = model._auto_nl._ref
    assert ref["position_scale"] == np.max(np.abs(a.positions))
    assert ref["direct"] != ref["version"] != old["version"]
    assert model._topo_dev[1] is species
    assert ref["dev"][2] is not old["dev"][2]
    table = ref["search_prep"]["search"][-1]
    # A different CUDA stream may use the completed search table. Edges
    # still come from a new search, including shifts for wrapped atoms.
    with torch.cuda.stream(torch.cuda.Stream()):
        a.positions[-1, 0] -= .15
        model.compute(a)
        again = model._auto_nl._ref
        assert again["search_prep"]["search"][-1] is table
        assert again["version"] != ref["version"]
        assert again["direct"] != ref["direct"]
        a.positions[0, 0] += .001
        _compare(model, a)
    # Replacing the engine graph and changing output layout must stay safe.
    _compare(model, a)
    _compare(model, a, stress=False)
    _compare(model, a)
    monkeypatch.setattr(_auto_skin, "_build_width", lambda *args: .36)
    a.positions[-1, 0] += .14
    _compare(model, a)
    assert model._auto_nl._ref["search_prep"]["search"][-1] is not table
    for change in ("cell", "species", "flags"):
        if change == "cell":
            a.set_cell(a.cell.array * .92, scale_atoms=True)
        elif change == "species":
            a.numbers[-1] = 6
        else:
            a.pbc[2] = False
        _compare(model, a)
        assert "search_prep" not in model._auto_nl._ref


def test_fixed_cell_rebuild_invalid_geometry(model, monkeypatch):
    from turbomace import _auto_skin

    monkeypatch.setattr(_auto_skin, "_build_width", lambda *args: .12)
    a = _atoms()
    model.compute(a)
    a.positions[-1, 0] += .15
    model.compute(a)
    assert "direct" in model._auto_nl._ref
    valid = a.positions.copy()
    a.positions[-1] = a.positions[-2]
    with pytest.raises(RuntimeError, match="coincident"):
        model.compute(a)
    assert model._auto_nl is None
    a.positions[:] = valid
    _compare(model, a)
    a.positions[-1, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.compute(a)
    assert model._auto_nl is None


@pytest.mark.parametrize("dense", [False, True])
def test_portable_centre(portable_fp32, monkeypatch, dense):
    """The search centre must never replace the frame used to evaluate E/F/stress."""
    m = portable_fp32
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    m._auto_nl = m._auto_probe = None
    a = bulk("MgO", "rocksalt", a=4.21, cubic=True) * 3 if dense else _atoms(3)
    x = a.positions.copy()
    m.compute([a])
    a.positions[::2, 0] += .2
    m.compute([a])
    wide = m._auto_nl
    assert wide.skin == .8
    for i in range(32):
        a.positions[::2, 0] = x[::2, 0] + .2 * (i % 2)
        out = m.compute([a])
    tight = m._auto_nl
    if not dense:
        assert tight is wide and "bounds" not in wide._ref
        m._auto_probe = m._auto_nl = None
        return
    assert tight is not wide and tight.skin == .48
    np.testing.assert_allclose(tight._ref["pos"][::2, 0], x[::2, 0] + .1)
    assert tight._ref.n_edges() < wide._ref.n_edges()
    for move in (0., .01, .9):
        if move:
            a.positions[-1, 1] += move
            out = m.compute([a])
        assert (m._auto_nl is tight) == (move < .48)
        fresh = m.compute([a], skin=0)
        for key, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(out[key], fresh[key], atol=tol, rtol=0)
    m._auto_probe = m._auto_nl = None


def test_portable_prune(portable_fp32):
    m = portable_fp32
    m._auto_nl = m._auto_probe = None
    a = bulk("MgO", "rocksalt", a=4.21, cubic=True) * 5
    pos = a.positions.copy()
    m.compute([a])
    a.positions[::2, 0] += .2
    m.compute([a])
    for i in range(32):
        a.positions[::2, 0] = pos[::2, 0] + .2 * (i % 2)
        y = m.compute([a])
    tight = m._auto_nl
    assert "radii2" in tight._ref and tight._ref.n_edges() < 122000
    for step in (0., .015):
        if step:
            a.positions[-1, 0] += step
            y = m.compute([a])
            assert m._auto_nl is not tight
        fresh = m.compute([a], skin=0.)
        for k, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(y[k], fresh[k], atol=tol, rtol=0)


def test_portable_prune_images():
    from turbomace import _core

    x = np.array([[0., 0., 0.], [9., 0., 0.]])
    lengths = np.eye(3) * 10
    radii = np.full(2, .12)
    snd = np.array([0, 1, 0], dtype=np.int32)
    rcv = 1 - snd
    images = np.zeros((3, 3), dtype=np.int32)
    images[1:, 0] = [1, -1]
    assert _core._skin_compact(x, lengths, radii, 6., snd, rcv, images) == 2
    np.testing.assert_array_equal(snd[:2], [1, 0])
    np.testing.assert_array_equal(rcv[:2], [0, 1])
    np.testing.assert_array_equal(images[:2, 0], [1, -1])
    assert _core._skin_radii_motion(x, x + .05, radii**2)
    assert not _core._skin_radii_motion(x, x + .1, radii**2)


def test_portable_submit(portable_fp32, monkeypatch):
    """Keep the current stream and independent outputs across repeated calls."""
    import torch

    m = portable_fp32
    m._auto_nl = m._auto_probe = None
    a = _atoms(3)
    for _ in range(4):
        previous = m.compute([a])
    saved = {k: v.copy() for k, v in previous.items()}
    plan = m._skin_rec["auto"]
    bound = m._skin_rec["fixed"]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        monkeypatch.setenv("TM_STATIC_IO", "0")
        a.positions[0, 1] += .003
        # A fixed hit checks displacement in the native submission itself.
        from turbomace import _core
        with monkeypatch.context() as ctx:
            ctx.setattr(_core, "_skin_fixed_motion", lambda *_: pytest.fail("missed native hit"))
            got = m.compute([a])
        assert m._skin_rec["auto"] is plan
        assert m._skin_rec["fixed"] is bound
        assert not np.array_equal(got["forces"], previous["forces"])
        m.compute([a], stress=False)
        m.compute([a])
        assert m._skin_rec.get("auto") is not plan
    tight = m.compute([a], skin=0.)
    for k in saved:
        np.testing.assert_array_equal(previous[k], saved[k])
        tol = {"energy": len(a) * 1e-6, "forces": 1e-5, "stress": 1e-7}[k]
        np.testing.assert_allclose(got[k], tight[k], atol=tol, rtol=0)


@pytest.mark.parametrize("reason", ["label", "cell", "move", "wrap"])
def test_portable_pruned_expiry(portable_fp32, reason):
    m = portable_fp32
    m._auto_nl = m._auto_probe = None
    a = bulk("MgO", "rocksalt", a=4.21, cubic=True) * 4
    pos = a.positions.copy()
    m.compute([a])
    a.positions[::2, 0] += .2
    m.compute([a])
    for i in range(32):
        a.positions[::2, 0] = pos[::2, 0] + .2 * (i % 2)
        m.compute([a])
    tight = m._auto_nl
    assert "radii2" in tight._ref
    if reason == "label":
        j = np.flatnonzero(a.numbers != a.numbers[1])[-1]
        a.numbers[[1, j]] = a.numbers[[j, 1]]
    elif reason == "cell":
        a.cell[0, 1] += .001
    elif reason == "wrap":
        a.positions[-1] += a.cell[0]
    else:
        a.positions[-1, 0] += .015
    out = m.compute([a])
    assert m._auto_nl is not tight
    fresh = m.compute([a], skin=0.)
    for k, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
        np.testing.assert_allclose(out[k], fresh[k], atol=tol, rtol=0)


@pytest.mark.parametrize("change", ["buffer", "staged", "label", "motion"])
def test_portable_fixed_invalidation(portable_fp32, monkeypatch, change):
    m = portable_fp32
    monkeypatch.delenv("TM_CG_LEAN", raising=False)
    m._auto_nl = m._auto_probe = None
    a = _atoms(3)
    for _ in range(4):
        m.compute([a])
    rec = m._skin_rec
    submit = rec["fixed"][-1]
    calls = []

    def checked(*args):
        # Never invoke a stale pointer, even if the guard regresses.
        assert change == "motion"
        calls.append(submit(*args))
        return calls[-1]

    monkeypatch.setitem(rec, "fixed", (*rec["fixed"][:-1], checked))
    if change == "buffer":
        m._io()._grow_in(m._io()._in_dev.numel() + 1)
    elif change == "staged":
        monkeypatch.setenv("TM_CG_LEAN", "0")
    elif change == "label":
        a.numbers[-1] = 8
    else:
        a.positions[-1, 0] += .35
    got = m.compute([a])
    assert calls == ([False] if change == "motion" else [])
    fresh = m.compute([a], skin=0.)
    for k, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
        np.testing.assert_allclose(got[k], fresh[k], atol=tol, rtol=0)


def test_lists_that_never_hit_back_off(model):
    # Independent 0.05 A jitter on 4,096 atoms: the sample admits a 0.32 A list, but some unsampled atom always
    # moves further than half of it, so each padded list misses before its first reuse.
    base = _atoms(8)
    rng = np.random.default_rng(880)
    frames = []
    for _ in range(40):
        a = base.copy()
        a.positions = base.positions + rng.normal(scale=.05 / np.sqrt(3), size=base.positions.shape)
        frames.append(a)
    builds, prev = 0, None
    for a in frames:
        model.compute(a)
        if model._auto_nl is not None and model._auto_nl is not prev:
            builds += 1
        prev = model._auto_nl
    assert builds <= 8 and model._auto_backoff >= 4
    _compare(model, frames[-1])
    # A list that is reused resets the back-off.
    model._auto_skip = 0
    a = frames[-1].copy()
    for _ in range(3):
        model.compute(a)
    nl = model._auto_nl
    assert nl is not None
    a.positions[0, 0] += 5.
    model.compute(a)
    assert model._auto_backoff == 0 and model._auto_nl is not nl


def test_mixed_strain_rollback_and_rebuild(monkeypatch):
    """The changed cell is temporary. Substitution and wrapping require fresh lists."""
    import torch

    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100 and TM_REPEATED_MPA0")
    m = load(path, device="cuda", precision="mixed", radial="spline")
    a = _atoms(3)
    m.compute(a, skin=0.)
    for key in ("TM_DETERMINISTIC", "TM_CG_LEAN", "TM_SM80_AUTO_SKIN", "TM_PACKED_IO"):
        monkeypatch.delenv(key, raising=False)
    history = []

    def record(atoms):
        history.append((atoms.copy(), m.compute(atoms, forces=True, stress=True)))

    record(a)
    record(a)
    original = m._auto_nl
    assert original is not None
    ref = original._ref
    b = a.copy()
    b.set_cell(a.cell * 1.006, scale_atoms=True)
    for frame in (b, b, b, a, b):
        record(frame)
        assert m._auto_nl is original and original._ref is ref
        np.testing.assert_array_equal(ref["cell"], a.cell.array)
        np.testing.assert_array_equal(ref["pos"], a.positions)

    b.numbers[-1] = 32
    record(b)
    assert m._auto_nl is not original
    record(b)
    replacement = m._auto_nl
    assert replacement is not None
    np.testing.assert_array_equal(replacement._ref["numbers"], b.numbers)
    b.positions[-1] += b.cell[0]
    record(b)
    assert m._auto_nl is not replacement

    for frame, result in history:
        fresh = m.compute(frame, forces=True, stress=True, skin=0.)
        for key, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(result[key], fresh[key], rtol=0., atol=tol)


@pytest.mark.parametrize("mode", ["forecast", "disabled", "synthetic_failure", "device_error"])
@pytest.mark.parametrize("precision", ["mixed", "fp32"])
@pytest.mark.parametrize("side", [7, 11, 13])
def test_motion_search_evaluates_actual_geometry(monkeypatch, mode, precision, side):
    """Motion of two unsampled atoms expires a list, then reverses past the new centre."""
    import torch
    from turbomace import neighbors

    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100 and TM_REPEATED_MPA0")
    if side == 13 and mode != "forecast":
        pytest.skip("the larger case exercises a projected list across output changes")
    if (precision == "fp32" or side > 7) and torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("FP32 or large motion-based centring requires SM100")
    m = load(path, device="cuda", precision=precision, radial="spline")
    a = bulk("Si", "diamond", a=5.43, cubic=True) * side
    width, drift = (.32, .019) if side == 7 else (.4, .023)
    a.rattle(.03, seed=0)
    base = a.positions.copy()
    m.compute(a, skin=0.)
    # Initialise native reduction settings before changing Python dispatch.
    for key in ("TM_DETERMINISTIC", "TM_CG_LEAN", "TM_SM80_AUTO_SKIN", "TM_MIXED_MD_SKIN", "TM_PACKED_IO"):
        monkeypatch.delenv(key, raising=False)
    history = []
    for step in range(17):
        d = .006 * min(step, 5) + drift * max(0, step - 5) if step < 16 else .120
        a.positions[[17, 19], 0] = base[[17, 19], 0] + [d, -d]
        if step == 15:
            previous = m._auto_nl._ref["version"]
            if mode == "disabled":
                monkeypatch.setenv("TM_MIXED_MD_SKIN", "0")
            if mode in ("synthetic_failure", "device_error"):
                search = neighbors._cuda_nl_core
                attempts = []

                def fail_projection(pos, *args, **kwargs):
                    attempts.append(pos.cpu().numpy().copy())
                    if not np.array_equal(attempts[-1], a.positions):
                        if mode == "device_error":
                            raise RuntimeError("unexpected device failure")
                        raise RuntimeError("neighbour list: coincident atoms 17 and 19")
                    return search(pos, *args, **kwargs)

                monkeypatch.setattr(neighbors, "_cuda_nl_core", fail_projection)
                if mode == "device_error":
                    with pytest.raises(RuntimeError, match="unexpected device failure"):
                        m.compute(a, stress=True)
                    assert len(attempts) == 1 and m._auto_nl is None
                    return
        result = m.compute(a, stress=True)
        history.append((a.copy(), result))
        if step == 5:
            # The first projection can happen as the skin widens.
            assert m._auto_nl.skin == width
            assert m._auto_nl._ref["pos"][17, 0] - base[17, 0] == pytest.approx(.0456)
        if step == 15:
            ref = m._auto_nl._ref
            assert ref["version"] != previous
            np.testing.assert_allclose(ref["frac"], ref["pos"] @ ref["cinv"])
            if mode == "forecast":
                assert ref["pos"][17, 0] - base[17, 0] == pytest.approx(.030 + 16 * drift)
                assert "search_prep" in ref
                if side == 13:
                    # Above the Morton ordering threshold. Promote the direct
                    # graph to an owned graph, preserving atom order.
                    assert "direct" in ref
                    for stress in (False, True):
                        again = m.compute(a, stress=stress)
                        assert m._auto_nl._ref is ref
                        assert m._prepared[0] == ref["version"]
                        np.testing.assert_allclose(again["forces"], result["forces"], rtol=0., atol=1e-5)
                        assert abs(again["energy"] - result["energy"]) <= len(a) * 1e-6
                        if stress:
                            np.testing.assert_allclose(again["stress"], result["stress"], rtol=0., atol=1e-7)
            else:
                np.testing.assert_array_equal(ref["pos"], a.positions)
                if mode == "synthetic_failure":
                    assert len(attempts) == 2
                    monkeypatch.setattr(neighbors, "_cuda_nl_core", search)
        # Reversal to .120 would pass against the previous frame but fails
        # against the projected centre. Zero hits means a tight list.
        if step == 16 and mode == "forecast":
            if side == 13:  # two intervening hits permit a new padded list
                assert m._auto_nl is None or m._auto_nl._ref is not ref
            else:
                assert m._auto_nl is None
    for frame, result in history:
        fresh = m.compute(frame, stress=True, skin=0.)
        for key, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(result[key], fresh[key], rtol=0., atol=tol)


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_sm80_mapped_output_rechecks_host_address(precision):
    """Moving pinned storage invalidates a replay even with the same device buffers."""
    import torch
    from support.process_helpers import ROOT, python_env, run_python

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and the MPA-0 export")
    env = python_env({"TM_DETERMINISTIC": "0", "TM_ASE_DEVICE_LIST": "1"},
                     remove=("TM_CG_LEAN", "TM_GRAPH", "TM_STATIC_IO", "TM_PACKED_IO", "TM_GX_DEFER",
                             "TM_SM80_AUTO_SKIN", "TM_SM80_PACKED_REPLAY", "TM_DEBUG"))
    run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_check_mapped_output'](sys.argv[2])",
               __file__, precision, cwd=ROOT, env=env)


def _check_mapped_output(precision):
    import torch

    model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=precision, radial="spline")
    a = _atoms(3)
    for _ in range(24):
        model.compute(a)
    io = model._cuda_io
    device = io._out_dev.data_ptr()
    saved = []
    slots = [io._out_host, torch.empty_like(io._out_host, pin_memory=True)]
    for iteration, active in enumerate((0, 1, 0, 1)):
        if iteration == 3:
            os.environ["TM_SM80_PACKED_REPLAY"] = "0"
        idle = slots[1 - active]
        idle.fill_(-17.)
        io._out_host = slots[active]
        io._out_np = io._out_host.numpy()
        io._fetch_n = io._fetch_slices = None
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(5):
                a.positions[0, 0] += .0001
                io._out_np.fill(np.nan)
                io._out_dev.fill_(float("nan"))
                result = model.compute(a)
                assert all(np.isfinite(v).all() for v in result.values())
                saved.append((a.copy(), result))
            assert model._skin_rec["out_host"] is io._out_host
            assert io._out_dev.data_ptr() == device
            scratch = io._out_dev.cpu().numpy()
            # Direct writes leave the device staging slots untouched.
            for offset, count, _ in io._layout.values():
                part = scratch[offset:offset + count]
                assert (np.isnan(part) if iteration < 3 else np.isfinite(part)).all()
        assert np.all(idle.numpy() == -17.)
    for atoms, result in saved:
        fresh = model.compute(atoms, skin=0.)
        for key, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(result[key], fresh[key], rtol=0, atol=tol)


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_sm80_image_stage(precision):
    """The embedding follows the current input slots even when only pinned memory moved."""
    import sys
    import torch
    from support.process_helpers import ROOT, python_env, run_python

    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv("TM_REPEATED_MPA0")):
        pytest.skip("requires a full A100 and the MPA-0 export")
    controls = ("TM_SM80_IMAGE_STAGE", "TM_SM80_PACKED_REPLAY", "TM_SM80_STATIC_PLAN", "TM_SM80_AUTO_SKIN",
                "TM_GEOM_STAGE", "TM_CONV_LOC", "TM_CONV_ORDER", "TM_FUSE", "TM_GRAPH_USER_STREAM")
    for opts in ({}, {"TM_SM80_IMAGE_STAGE": "0"}, {"TM_GEOM_STAGE": "0"}):
        # The geometry pass that leaves out skin edges (TM_SKIN_ROWS) does not stage the input in the embedding.
        env = python_env({"TM_DETERMINISTIC": "0", "TM_DEBUG": "1", "TM_PROFILE": "0", "TM_CUDA_QUINTIC": "0",
                          "TM_SKIN_ROWS": "0",
                          "TM_GRAPH": "1", "TM_CG_LEAN": "1", "TM_STATIC_IO": "1", "TM_PACKED_IO": "1",
                          "TM_GX_DEFER": "1", "TM_ASE_DEVICE_LIST": "1", **opts}, remove=controls)
        child = run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_check_image_stage'](sys.argv[2])",
                           __file__, precision, cwd=ROOT, env=env, options=("-S",) if sys.flags.no_site else ())
        for n in (191, 215, 216):
            marker = f"geom: staging image input in embedding, N={n}"
            assert (marker in child.stderr) == (not opts), child.stderr[-4000:]


def _check_image_stage(precision):
    import torch

    m = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=precision, radial="spline")
    streams = [torch.cuda.current_stream(), torch.cuda.Stream()]
    saved = []
    for n in (191, 215, 216):
        a = _atoms((2, 2, 6) if n == 191 else 3)[:n]
        for _ in range(12):
            m.compute(a)
        io = m._cuda_io
        dev = io._in_dev
        slots = [io._in_host, torch.empty_like(io._in_host, pin_memory=True)]
        # Change only the pinned address. Rebuilding the Python record here
        # could insert a staged call that masks a missing graph-key field.
        rec = m._skin_rec
        _, _, before, copies = rec["auto"]
        size = rec["in_bytes"]
        template = io._in_host[:size].clone()
        for active in (1, 0):
            slots[1 - active].fill_(255)
            slots[active][:size].copy_(template)
            with torch.cuda.stream(streams[active]):
                dev[:size].fill_(255)
                m.engine.compute_io(*before, streams[active].cuda_stream, slots[active].data_ptr(),
                                    *copies[1:], True, rec["d_cell"], True)
                np.testing.assert_array_equal(dev[:size].cpu().numpy(), template.numpy())

        for step, active in enumerate((0, 1, 0, 1)):
            os.environ["TM_STATIC_IO"] = "0" if step == 2 else "1"
            slots[1 - active].fill_(255)
            io._in_host = slots[active]
            io._in_np = io._in_host.numpy()
            io._stage_key = io._stage_views = None
            for i in range(5):
                a.positions[-1, 1] += .0001
                if step == 1 and i == 3:
                    a.set_cell(a.cell.array * 1.000001, scale_atoms=True)
                with torch.cuda.stream(streams[i % 2]):
                    # Poison the positions and the entire padded cell, including its last entry.
                    dev[:size].fill_(255)
                    saved.append((a.copy(), m.compute(a)))
                    assert m._skin_rec["in_host"] is slots[active] and io._in_dev is dev
                    current = dev[:size].cpu().numpy().view(np.float64)
                    offset = 3 * n + n % 2
                    np.testing.assert_array_equal(current[:3 * n], a.positions.ravel())
                    np.testing.assert_array_equal(current[offset:offset + 9], a.cell.array.ravel())
            assert (slots[1 - active].numpy() == 255).all()
    for atoms, result in saved:
        fresh = m.compute(atoms, skin=0.)
        for key, atol in (("energy", len(atoms) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(result[key], fresh[key], atol=atol, rtol=0.)


def _walk(atoms, steps, step):
    """``atoms`` and ``steps`` more structures. Each atom moves up to ``step`` times 1.7 A a step in its own direction."""
    out = [atoms.copy()]
    drift = step * np.cos(np.arange(3 * len(atoms)).reshape(-1, 3))
    for _ in range(steps):
        out.append(out[-1].copy())
        out[-1].positions += drift
    return out


def _wide_run(m, structures, single, tol):
    """The width of the automatic list after each call. Every result is checked against a fresh search."""
    outs, widths, lists = [], [], []
    for a in structures:
        outs.append(m.compute(a if single else [a]))
        nl = m._auto_nl
        widths.append(nl.skin if nl is not None else 0.)
        if nl is not None and all(nl is not old for old in lists):
            lists.append(nl)
    m._auto_nl = m._auto_probe = None
    for i, (a, out) in enumerate(zip(structures, outs)):
        fresh = m.compute(a if single else [a], skin=0)
        for key, atol in zip(("energy", "forces", "stress"), tol):
            if key != "energy":  # rounding follows the largest value: the drift brings some atoms close
                atol *= max(1., np.abs(fresh[key]).max() / 10)
            np.testing.assert_allclose(out[key], fresh[key], atol=atol, rtol=0, err_msg=f"{i} {key}")
    return widths, len(lists)


def _check_wide(m, monkeypatch, single, tol):
    monkeypatch.setenv("TM_SKIN_ROWS", "1")
    atoms = _atoms(3)
    # The second call sees a close structure and starts the list. The drift leaves it at least once.
    widths, lists = _wide_run(m, _walk(atoms, 28, .06), single, tol)
    assert widths == [0.] + 28 * [2.] and 2 <= lists <= 4
    # Tiny moves and a changing cell keep the narrow list until it expires.
    assert _wide_run(m, _walk(atoms, 4, .001), single, tol) == ([0.] + 4 * [.04], 1)
    cells = _walk(atoms, 8, .03)
    for i, a in enumerate(cells):
        a.set_cell(a.cell.array * (1 + 1e-4 * i), scale_atoms=True)
    widths, _ = _wide_run(m, cells, single, tol)
    assert 0 < widths[1] <= .32 and widths[-1] == 2.
    # A larger step takes the wide list at once.
    assert _wide_run(m, _walk(atoms, 3, .2), single, tol)[0] == [0.] + 3 * [2.]
    # Unrelated structures have a fresh search each. So has a call with other elements.
    far = [atoms.copy() for _ in range(3)]
    for i, a in enumerate(far):
        a.rattle(.6, seed=i)
    assert _wide_run(m, far, single, tol) == ([0.] * 3, 0)
    other = _walk(atoms, 6, .06)
    for a in other[4:]:
        a.numbers[-1] = 8
    m.compute(other[-1], skin=0)  # (preparing the tables of another element changes the last digits of the others)
    _wide_run(m, other, single, tol)
    # The switches that keep the usual widths.
    for name in ("TM_SKIN_ROWS", "TM_CONV_ATOMIC", "TM_JIT", "TM_ASE_DEVICE_LIST"):
        with monkeypatch.context() as ctx:
            ctx.setenv(name, "0")
            widths, _ = _wide_run(m, _walk(atoms, 6, .06), single, tol)
            assert 0 < max(widths) <= 1., name


def test_wide_list(model, monkeypatch):
    """Successive close structures share one 2 A list where the engine reads the edges inside the cutoff only."""
    tol = (1e-7, 1e-8, 1e-10)
    _check_wide(model, monkeypatch, True, tol)
    # The smallest cell, also with the narrow lists.
    small = _walk(_atoms(1), 12, .03)
    assert _wide_run(model, small, True, tol)[0] == [0.] + 12 * [2.]
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    assert 0 < max(_wide_run(model, small, True, tol)[0]) <= 1.


def test_wide_list_portable(portable_fp32, monkeypatch):
    _check_wide(portable_fp32, monkeypatch, False, (4e-4, 3e-5, 3e-7))
