"""Host-side CUDA ASE list transitions with a recording neighbour search."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.build import bulk

from turbomace import neighbors as nl


@pytest.fixture
def search(monkeypatch):
    calls = []

    def record(atoms, cutoff, *, positions=None):
        xyz = atoms.positions if positions is None else positions
        calls.append((cutoff, xyz.copy()))
        edge = SimpleNamespace(device=torch.device("cuda:0"), shape=(32 * len(atoms),))
        return (edge, edge, edge)

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2 << 30, 4 << 30))
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    return calls


def make_case(skin="auto"):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 6
    builder = nl.SkinGraphBuilder(6., lambda z: z, skin=skin, cuda=True, backend="cuda")
    builder.device_lists = len(a)
    return a, builder


def move(a, distance):
    a.positions[0, 0] += distance
    a.positions[-1, 0] -= distance


def test_a_wider_rule_applies_at_each_search(search):
    """``wider`` is asked when a list is built. A cell change alone keeps the list and its width."""
    a, builder = make_case()
    asked, width = [], [2.]
    builder.wider = lambda n, cell, pbc, numbers: asked.append((n, cell[0, 0], pbc.all())) or width[0]
    first = builder._ase_topology(a)[0]
    assert builder.skin == 2. and search[-1][0] == 8. and asked == [(len(a), a.cell[0, 0], True)]
    assert first["radius"] == 8. and "try_wider" not in first
    move(a, .9)
    assert builder._ase_topology(a)[0] is first  # (0.5 A would expire here)
    width[0] = 1.5
    a.set_cell(a.cell.array * 1.001, scale_atoms=True)
    assert builder._ase_topology(a)[0] is first and builder.skin == 2. and len(asked) == 1
    move(a, .2)
    assert builder._ase_topology(a)[0] is not first and builder.skin == 1.5 and search[-1][0] == 7.5
    width[0] = 0.  # none for this structure
    a.positions[0, 0] += 2.
    builder._ase_topology(a)
    assert builder.skin == .5 and search[-1][0] == 6.5 and len(asked) == len(search) == 3
    small = a[:512]
    builder._ase_topology(small)
    assert builder.skin == 1. and len(asked) == 4
    copied = copy.copy(builder)
    assert copied.wider is builder.wider
    a, fixed = make_case(.3)
    fixed.wider = builder.wider
    fixed._ase_topology(a)
    assert fixed.skin == .3 and len(asked) == 4


def test_shell_checks_both_ends_and_periodic_images():
    from turbomace import _core

    ref = np.array([[0., 0., 0.], [9.48, 0., 0.]])
    # One directed edge only. Its image is 6.52 A from the first atom.
    args = (ref, np.eye(3) * 16, 6., .5, np.array([0], np.int32), np.array([1], np.int32),
            np.array([[-1, 0, 0]], np.int32))
    check = _core._skin_shell(*args)
    assert check(ref)
    p = ref.copy()
    for first, second in ((.31, .21), (.21, .31)):
        p[:, 0] = ref[:, 0] + [first, -second]
        assert check(p)
        p[:, 0] = ref[:, 0] + [-first, second]
        assert not check(p)  # exactly the cutoff
        p[0, 0] += 5e-7
        assert not check(p)  # inside the rounding guard
        p[0, 0] += 1e-4
        assert check(p)
    p[1, 1] = np.nan
    assert not check(p)
    assert not check(p[:1])
    args[5][0] = -1
    with pytest.raises(ValueError, match="endpoint"):
        _core._skin_shell(*args)


def test_shell_local_bounds_match_direct_scan():
    """Include unwrapped images, a repeated edge, a self image and an empty row."""
    from turbomace import _core

    cell = np.diag([2., 7., 8.])
    ref = np.array([[0., 0., 0.], [.81, 0., 0.], [.02, 0., 0.], [7., 0., 0.]])
    i = np.array([0, 0, 2, 1], dtype=np.int32)
    j = np.array([1, 1, 1, 1], dtype=np.int32)
    images = np.array([[3, 0, 0], [3, 0, 0], [-4, 0, 0], [0, 1, 0]], dtype=np.int32)
    anchor = ref.copy()
    shifts = images @ cell
    check = _core._skin_shell(ref, cell, 6., .4, i, j, images)
    # The caller may recycle its scratch space after the index is built.
    ref.fill(0.)
    images.fill(0)
    cell.fill(0.)
    rng = np.random.default_rng(17)
    outcomes = set()
    for _ in range(128):
        pos = anchor + rng.uniform(-.6, .6, anchor.shape)
        d = pos[j] - pos[i] + shifts
        expected = bool((np.linalg.norm(d, axis=1) > 6.000001).all())
        assert check(pos) == expected
        outcomes.add(expected)
    assert outcomes == {True, False}


def test_shell_keeps_wide_list_if_device_cutoff_rounds_up(search, monkeypatch):
    # A pair 32.0000033 Å apart clears the host guard but can still be active
    # at the FP32 cutoff. Reject the shortcut before copying any edges.
    a, builder = make_case()
    builder.cutoff = 32.000002
    assert builder.cutoff + 1.e-6 < 32.0000033 < float(np.float32(builder.cutoff))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    monkeypatch.setenv("TM_SM80_ASE_SHELL", "1")
    narrow = builder._ase_topology(a)[0]
    narrow["dev"][0].shape = (16 * len(a),)
    move(a, -.30)
    current = builder._ase_topology(a)[0]
    assert len(search) == 2 and search[1][0] == builder.cutoff + .625
    assert current is builder._ref and current["inner"] is None and "shell" not in current


@pytest.mark.parametrize("change", ["pair", "disabled", "strain", "deterministic", "expired", "probe"])
def test_checked_shell_falls_back_once(search, monkeypatch, change):
    class Edge:
        device = torch.device("cuda:0")

        def __init__(self, data):
            self.data = torch.tensor(data, dtype=torch.int32)
            self.shape = self.data.shape

        def cpu(self):
            return self.data

    def record(atoms, cutoff, *, positions=None):
        # One ordinary pair and one extra image on the wider list.
        count = 1 if cutoff == 6.5 else 2
        return Edge([0, 0][:count]), Edge([1, len(atoms) - 1][:count]), Edge(np.zeros((count, 3)))

    monkeypatch.setenv("TM_SM80_ASE_SHELL", "1")
    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    a, builder = make_case()
    a.positions[-1] = [6.52, 0., 0.]
    original = builder._ase_topology(a)[0]
    move(a, -.30)
    short = builder._ase_topology(a)[0]
    wide = builder._ref
    assert short["version"] == original["version"] != wide["version"]
    assert short is wide["inner"] and "shell" in wide
    assert builder._ase_topology(a)[0] is short
    move(a, .30)
    assert builder.topology(a)[0] is wide  # public path never borrows the short graph
    move(a, -.30)
    if change == "pair":
        move(a, .60)
    elif change == "disabled":
        monkeypatch.setenv("TM_SM80_ASE_SHELL", "0")
    elif change == "strain":
        a.cell[1, 0] += .001
    elif change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    elif change == "expired":
        move(a, -.05)
    else:
        wide.pop("contained")
    assert builder._ase_topology(a)[0]["version"] != short["version"]
    assert "shell" not in builder._ref
    if change in ("pair", "disabled"):
        assert builder._ref is wide and builder.n_builds == 2
        assert builder._ase_topology(a)[0] is wide


@pytest.mark.parametrize("steps", [1, 16])
def test_expired_ase_lists_released_before_replacement(search, monkeypatch, steps):
    """The optional search needs the outer edges. A new outer search needs neither list."""
    import weakref

    class Edge:
        device = torch.device("cuda:0")

        def __init__(self, size):
            self.shape = (size,)

        def __len__(self):
            return self.shape[0]

    watched = []

    def record(atoms, cutoff, *, positions=None):
        if watched:
            assert all((edge() is not None) == (cutoff == 6.1) for edge in watched)
        edges = tuple(Edge((80 if cutoff == 6.5 else 60) * len(atoms)) for _ in range(3))
        watched.extend(weakref.ref(edge) for edge in edges)
        return edges

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    a, builder = make_case()
    for _ in range(steps):
        builder._ase_topology(a)
    assert len(watched) == (3 if steps == 1 else 6)
    assert all(edge() is not None for edge in watched)
    a.set_cell(a.cell * .9, scale_atoms=True)
    builder._ase_topology(a)
    assert builder.n_builds == 2 and builder._ref["try_wider"]


@pytest.mark.parametrize("distance,width", [(.3, .625), (.35, .75), (.4, 1.), (.54, 1.25)])
def test_widen_at_original_anchor(search, distance, width):
    a, builder = make_case()
    initial = a.positions.copy()
    first = builder._ase_topology(a)[0]
    version = builder.version
    first.update(i=np.zeros(1), i32=np.zeros(1))
    move(a, distance)
    wide = builder._ase_topology(a)[0]
    assert builder.version != version and first["version"] != wide["version"]
    assert "i" not in wide and "i32" not in wide
    assert search[1][0] == 6. + width
    np.testing.assert_array_equal(search[1][1], initial)
    assert not np.shares_memory(wide["pos"], a.positions)
    for delta in (distance, -distance, 0., distance):
        a.positions[:] = initial
        move(a, delta)
        assert builder._ase_topology(a)[0] is wide
    assert builder.n_builds == len(search) == 2
    assert copy.copy(builder)._ref is None
    a.positions[:] = initial
    move(a, width / 2 + .001)
    assert builder._ase_topology(a)[0] is not wide
    np.testing.assert_array_equal(search[-1][1], a.positions)


@pytest.mark.parametrize("change", ["species", "pbc", "strain", "late", "explicit", "deterministic",
                                     "memory", "translation", "unrelated", "oom"])
def test_widening_is_optional(search, change, monkeypatch):
    a, b = make_case(.5 if change == "explicit" else "auto")
    first = b._ase_topology(a)[0]
    if change == "late":
        assert b._ase_topology(a)[0] is first
    if change == "species":
        a.numbers[-1] = 8
    if change == "pbc":
        a.pbc[0] = False
    if change == "strain":
        a.cell[0, 0] *= .90
    if change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    if change == "memory":
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 4 << 30))
    if change == "oom":
        original = nl._cuda_nl_device

        def fail(atoms, cutoff, **kwargs):
            if cutoff > 6.5:
                raise torch.cuda.OutOfMemoryError
            return original(atoms, cutoff, **kwargs)

        monkeypatch.setattr(nl, "_cuda_nl_device", fail)
    if change == "translation":
        a.positions[:, 0] += .31
        assert b._ase_topology(a)[0] is first
        assert len(search) == 1
        return
    move(a, .7 if change == "unrelated" else .3)
    assert b._ase_topology(a)[0] is not first
    assert len(search) == 2 and search[-1][0] == 6.5
    np.testing.assert_array_equal(search[-1][1], a.positions)


@pytest.mark.parametrize("change", ["pbc", "species", "deterministic", "strain", "size"])
def test_wide_reference_invalidated(search, monkeypatch, change):
    a, b = make_case()
    b._ase_topology(a)
    move(a, .3)
    wide = b._ase_topology(a)[0]
    if change == "pbc":
        a.pbc[0] = False
    elif change == "species":
        a.numbers[-1] = 8
    elif change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    elif change == "strain":
        a.cell[1, 0] = .01
    else:
        del a[-1]
    assert b._ase_topology(a)[0] is not wide
    assert b.n_builds == 3


@pytest.mark.parametrize("distance,shorter", [(0.2, True), (0.3125, False), (0.4, False)])
def test_delayed_inner_trial_keeps_original_anchor(search, monkeypatch, distance, shorter):
    class Edges:
        device = torch.device("cuda:0")

        def __init__(self, count):
            self.shape = (count,)

        def __len__(self):
            return self.shape[0]

    def record(atoms, cutoff, *, positions=None):
        search.append((cutoff, (atoms.positions if positions is None else positions).copy()))
        edge = Edges((100 if cutoff == 7. else 90) * len(atoms))
        return (edge, edge, edge)

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    builder = nl.SkinGraphBuilder(6., lambda z: z, skin="auto", cuda=True, backend="cuda")
    builder.device_lists = len(a)
    origin = a.positions.copy()

    def current():
        return builder._ase_topology(a)[0]

    outer = current()
    move(a, distance)
    for _ in range(254):
        assert current() is outer
    result = current()
    if shorter:
        assert result is outer["inner"] and result["version"] != outer["version"]
        assert search[1][0] == 6.625
        np.testing.assert_array_equal(search[1][1], origin)
    else:
        assert result is outer and outer["inner"] is None
    a.positions[:] = origin
    move(a, -distance)
    assert current() is result
    a.positions[:] = origin
    # Three small components can exceed the sphere. Falling back retains
    # the original, still valid 1 Å list and ends the trial.
    a.positions[0] += .19
    a.positions[-1] -= .19
    assert current() is outer
    a.positions[:] = origin
    assert current() is outer
    assert len(search) == 1 + int(shorter) and builder.n_builds == 1
    a.positions[0, 0] += .51
    a.positions[-1, 0] -= .51
    assert current() is not outer and builder.n_builds == 2


def _restart_case(monkeypatch, n=512, cap=(10, 0), skin="auto", dense=True):
    # Keep the recording fixture and make the small graph eligible for an inner trial.
    original = nl._cuda_nl_device

    def record(atoms, cutoff, **kwargs):
        edges = original(atoms, cutoff, **kwargs)
        if dense:
            edges[0].shape = (80 * len(atoms),)
        return edges

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: cap)
    monkeypatch.delenv("TM_ASE_MIDPOINT", raising=False)
    a, builder = make_case(skin)
    a = a[:n]
    a.cell[1, 0] = .5
    a.positions[0, 0] = 40.  # the scale changes with the search centre
    return a, builder


@pytest.mark.parametrize("n,cap,age", [(64, (8, 0), 1), (1023, (10, 0), 15)])
def test_midpoint_centres_the_search_only(search, monkeypatch, n, cap, age):
    a, builder = _restart_case(monkeypatch, n, cap)
    origin = a.positions.copy()
    for _ in range(age):
        first = builder._ase_topology(a)[0]
    version = builder.version
    first.update(i=np.zeros(1), i32=np.zeros(1))
    move(a, .56)
    current = a.positions.copy()
    centre = origin + .5 * (current - origin)
    ref, cell, pbc, pos = builder._ase_topology(a)
    assert ref is builder._ref and ref["version"] != first["version"] and builder.version != version
    assert "i" not in ref and "i32" not in ref
    assert builder.skin == 1. and search[-1][0] == 7.
    np.testing.assert_array_equal(search[-1][1], centre)
    np.testing.assert_array_equal(ref["pos"], centre)
    np.testing.assert_array_equal(ref["frac"], centre @ ref["cinv"])
    assert ref["position_scale"] == np.max(np.abs(centre))
    np.testing.assert_array_equal(pos, current)
    np.testing.assert_array_equal(cell, a.cell.array)
    np.testing.assert_array_equal(pbc, a.pbc)

    # Opposite excursions are safe only about the midpoint. General callers
    # must still see a valid nominal list and the caller's actual positions.
    for distance in (-.2, .76):
        a.positions[:] = origin
        move(a, distance)
        assert builder._ase_topology(a)[0] is ref
        assert builder.reusable(a)
        active, _, _, pos = builder.topology(a)
        assert active is ref
        np.testing.assert_array_equal(pos, a.positions)
    assert builder.n_builds == len(search) == 2
    a.positions[:] = centre
    a.positions[[17, 19], 1] += [.51, -.51]
    assert builder._ase_topology(a)[0] is not ref
    assert builder.n_builds == 3


@pytest.mark.parametrize("change", ["disabled", "deterministic", "late", "explicit", "small", "unsupported",
                                     "sparse", "species", "pbc", "cell", "roundoff", "outlier", "translation"])
def test_midpoint_requires_a_bounded_early_miss(search, monkeypatch, change):
    a, builder = _restart_case(monkeypatch, n=63 if change == "small" else 512,
                               cap=(9, 0) if change == "unsupported" else (10, 0),
                               skin=1. if change == "explicit" else "auto", dense=change != "sparse")
    first = builder._ase_topology(a)[0]
    if change == "translation":
        a.positions[:, 0] += .56
        assert builder._ase_topology(a)[0] is first
        assert len(search) == 1
        return
    if change == "disabled":
        monkeypatch.setenv("TM_ASE_MIDPOINT", "0")
    elif change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    elif change == "late":
        for _ in range(15):
            assert builder._ase_topology(a)[0] is first
    elif change == "species":
        a.numbers[17] = 8
    elif change == "pbc":
        a.pbc[0] = False
    elif change == "cell":
        a.cell[1, 0] += 1.e-6
    elif change == "outlier":
        a.positions[17] += .37  # each component fits but the displacement does not
    move(a, .625 - 1.e-13 if change == "roundoff" else .56)
    fresh = builder._ase_topology(a)[0]
    assert fresh is not first and len(search) == 2
    np.testing.assert_array_equal(search[-1][1], a.positions)
    np.testing.assert_array_equal(fresh["pos"], a.positions)


def test_midpoint_tried_once_per_builder_during_drift(search, monkeypatch):
    a, builder = _restart_case(monkeypatch)
    builder._ase_topology(a)
    move(a, .72)  # an ineligible miss must leave the trial available
    builder._ase_topology(a)
    np.testing.assert_array_equal(search[-1][1], a.positions)

    def assert_midpoint(nl_builder):
        start = a.positions.copy()
        move(a, .56)
        ref = nl_builder._ase_topology(a)[0]
        np.testing.assert_array_equal(ref["pos"], start + .5 * (a.positions - start))

    assert_midpoint(builder)
    before = builder.n_builds
    for _ in range(16):
        move(a, .14)
        previous = builder._ref
        ref = builder._ase_topology(a)[0]
        if ref is not previous:
            np.testing.assert_array_equal(ref["pos"], a.positions)
    assert builder.n_builds >= before + 3
    clone = copy.copy(builder)
    clone._ase_topology(a)
    assert_midpoint(clone)
    assert clone.n_builds == 2


@pytest.mark.parametrize("failure", ["synthetic", "both", "other"])
def test_midpoint_retries_only_synthetic_coincidence(search, monkeypatch, failure):
    a, builder = _restart_case(monkeypatch)
    builder._ase_topology(a)
    move(a, .56)
    original = nl._cuda_nl_device

    def check(atoms, cutoff, *, positions=None):
        result = original(atoms, cutoff, positions=positions)
        if failure == "other":
            raise RuntimeError("device error")
        if positions is not None or failure == "both":
            raise RuntimeError("neighbour list: coincident atoms 0 and 1")
        return result

    monkeypatch.setattr(nl, "_cuda_nl_device", check)
    if failure == "synthetic":
        ref = builder._ase_topology(a)[0]
        np.testing.assert_array_equal(ref["pos"], a.positions)
        assert builder._ase_midpoint_used and builder.n_builds == 2
    else:
        with pytest.raises(RuntimeError, match="device error" if failure == "other" else "coincident atoms"):
            builder._ase_topology(a)
        assert builder._ref is None
    assert len(search) == (2 if failure == "other" else 3)


@pytest.mark.parametrize("portable", [True, False])
@pytest.mark.parametrize("change", ["none", "disabled", "fp32", "other", "long", "initial", "cell", "species",
                                     "pbc", "motion", "small", "large"])
def test_native_width_after_expiry(monkeypatch, portable, change):
    from turbomace._auto_skin import _build_width

    n = {"small": 2047, "large": 8193}.get(change, 2048)
    a = (bulk("Si", "diamond", a=5.43, cubic=True) * 11)[:n]
    model = SimpleNamespace(_auto_hits=5, _sm80_mixed_skin=portable, precision="mixed", radial="spline")
    nl = SimpleNamespace(skin=.16, _ref=dict(n=n, cell=a.cell.array.copy(), numbers=a.numbers.copy(),
                                             pos=a.positions.copy(), pbc=a.pbc.copy()))
    monkeypatch.delenv("TM_MIXED_MD_SKIN", raising=False)
    move(a, .09)
    if change == "disabled":
        monkeypatch.setenv("TM_MIXED_MD_SKIN", "0")
    elif change == "fp32":
        model.precision = "fp32"
    elif change == "other":
        model.radial = "exact"
    elif change == "long":
        model._auto_hits = 8
    elif change == "initial":
        model._auto_hits = 1
        nl.skin = .04
    elif change == "cell":
        a.cell[0, 1] += .001
    elif change == "species":
        a.numbers[-1] = 6
    elif change == "pbc":
        a.pbc[0] = False
    elif change == "motion":
        move(a, .5)
    accelerated = change in ("none", "initial") or (change == "fp32" and not portable)
    expected = None if change == "motion" else .32 if accelerated else .16
    if change == "large" and not portable:
        expected = .4
    assert _build_width(model, a, nl, portable) == expected


@pytest.mark.parametrize("n,portable,expected", [
    (2047, False, .16), (2048, False, .32), (8192, False, .32), (8193, False, .4),
    (65536, False, .4), (65537, False, .16), (8193, True, .16),
])
@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_large_motion_width_boundaries(monkeypatch, n, portable, expected, precision):
    from ase import Atoms
    from turbomace._auto_skin import _build_width

    monkeypatch.delenv("TM_MIXED_MD_SKIN", raising=False)
    a = Atoms(numbers=np.full(n, 14), cell=[50.] * 3, pbc=True)
    ref = dict(n=n, pos=a.positions.copy(), cell=a.cell.array.copy(), numbers=a.numbers.copy(), pbc=a.pbc.copy())
    model = SimpleNamespace(_auto_hits=5, _sm80_mixed_skin=portable, precision=precision, radial="spline")
    builder = SimpleNamespace(skin=.16, _ref=ref)
    a.positions[0, 0] = .09
    assert _build_width(model, a, builder, portable) == expected
    if expected == .4:
        a.numbers[-1] = 6
        assert _build_width(model, a, builder, portable) == .16
        a.numbers[-1] = 14
        builder.skin = .4
        model._auto_hits = 12
        for move, width in ((.199, .4), (.2, None)):
            a.positions[0, 0] = move
            assert _build_width(model, a, builder, portable) == width
        monkeypatch.setenv("TM_MIXED_MD_SKIN", "0")
        a.positions[0, 0] = .199
        assert _build_width(model, a, builder, portable) is None


@pytest.mark.parametrize("change", ["steady", "first", "disabled", "jump", "exact", "strain",
                                    "labels", "open", "other_layout", "strided"])
@pytest.mark.parametrize("precision,portable", [("mixed", True), ("fp32", False)])
def test_medium_width_is_a_new_search_hint(monkeypatch, change, precision, portable):
    from turbomace import _auto_skin as auto

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 7
    b = nl.SkinGraphBuilder(6., lambda z: z, skin=.32, backend="native")
    ref = b.topology(a)[0]
    model = SimpleNamespace(_auto_hits=12, _sm80_mixed_skin=portable, precision=precision, radial="spline")
    monkeypatch.delenv("TM_MIXED_MD_SKIN", raising=False)
    a.positions[0, 0] += .15
    a.positions[1, 0] -= .19  # outside the sample and beyond the two-site bound
    if change == "first":
        model._auto_hits = 0
    elif change == "disabled":
        monkeypatch.setenv("TM_MIXED_MD_SKIN", "0")
    elif change == "jump":
        a.positions[0, 0] += .02
    elif change == "exact":
        model.radial = "exact"
    elif change == "strain":
        a.cell[1, 0] += .001
    elif change == "labels":
        a.numbers[-1] = 8
    elif change == "open":
        a.pbc[0] = False
    elif change == "other_layout":
        portable = True
        model._sm80_mixed_skin = False
    elif change == "strided":
        a.arrays["positions"] = np.asfortranarray(a.positions)
    assert not b.reusable(a)
    assert auto._build_width(model, a, b, portable) == (.32 if change in ("steady", "strided") else None)
    assert b._ref is ref and b.n_builds == 1


@pytest.mark.parametrize("case", [
    "forward", "one_site", "one_hit", "too_old", "other_layout", "new_host", "other_cell", "other_skin",
    "unrelated", "outlier", "strided", "nonfinite", "ill_conditioned", "roundoff", "reversed",
])
def test_motion_centre_checks_every_site(case):
    from turbomace._auto_skin import _md_anchor

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 7
    td, host = object(), object()
    base = a.positions.copy()
    last = base.copy()
    last[[17, 19], 0] += [.152, -.152]
    pos = base.copy()
    pos[[17, 19], 0] += [.171, -.171]
    key = dict(pos=base, cell=a.cell.array.copy(), condition=1., roundoff=64 * np.finfo(float).eps)
    rec = dict(auto=(td,), in_host=host, h_pos=last, h_cell=a.cell.array.copy())
    model = SimpleNamespace(_skin_rec=rec, _auto_hits=8, _cuda_io=SimpleNamespace(_in_host=host))
    builder = SimpleNamespace(cutoff=6., skin=.32)
    if case == "one_site":
        last[17, 0] += .035
        last[19, 0] = base[19, 0]
        pos[17, 0] += .035
        pos[19, 0] = base[19, 0]
    elif case == "one_hit":
        model._auto_hits = 1
    elif case == "too_old":
        model._auto_hits = 24
    elif case == "other_layout":
        rec["auto"] = (object(),)
    elif case == "new_host":
        rec["in_host"] = object()
    elif case == "other_cell":
        rec["h_cell"][0, 0] = np.nextafter(rec["h_cell"][0, 0], np.inf)
    elif case == "other_skin":
        builder.skin = .16
    elif case == "unrelated":
        pos[-1, 0] += .17
    elif case == "outlier":
        # Correlated motion overall, but the last atom would outrun the padding.
        pos[-1, 0] += .028
        pos[100:200, 0] += .14
        last[100:200, 0] += .12
    elif case == "strided":
        pos = np.asfortranarray(pos)
    elif case == "nonfinite":
        pos[-1, 0] = np.nan
    elif case == "ill_conditioned":
        key["condition"] = 1e12
    elif case == "roundoff":
        key["roundoff"] = .02
    elif case == "reversed":
        pos = last - .1 * (pos - last)
    before = pos.copy()
    candidate = _md_anchor(model, builder, key, pos, td)
    np.testing.assert_array_equal(pos, before)
    if case in ("forward", "one_site"):
        np.testing.assert_allclose(candidate, pos + 5.85 * (pos - last), atol=1e-14, rtol=0.)
        assert not np.shares_memory(candidate, pos)
        np.testing.assert_array_equal(base, a.positions)
    else:
        assert candidate is None


@pytest.mark.parametrize("message, retry", [
    ("neighbour list: periodic wrap count exceeds int32 range", True),
    ("neighbour list: image shift exceeds int32 range", True),
    ("neighbour list: nonfinite wrapped or image position", True),
    ("neighbour list: coincident atoms 7 and 42", True),
    ("neighbour list: nonfinite position", False),
    ("CUDA out of memory", False),
])
def test_synthetic_search_retry_is_limited_to_geometry(message, retry):
    assert nl._retry_search(RuntimeError(message)) is retry


def test_fixed_expiry_is_one_sided():
    from turbomace import _core

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    b = nl.SkinGraphBuilder(6., lambda z: z, skin=.32, backend="cpu")
    ref = a.positions.copy()
    cell = a.cell.array.copy()
    b._ref = dict(n=len(a), numbers=a.numbers.copy(), pbc=a.pbc.copy(), pos=ref, cell=cell,
                  cinv=np.linalg.inv(cell), condition=1., position_scale=np.max(abs(ref)),
                  roundoff=64 * np.finfo(float).eps)
    for offset in (0., .25, -50.):
        a.positions[:] = ref + offset
        # Uniform translation leaves all pair distances unchanged.
        assert _core._skin_centred(a.positions, ref, b.skin, .31, 1e-13) >= 0
        assert b.reusable(a)
        move(a, .17)
        assert _core._skin_centred(a.positions, ref, b.skin, .31, 1e-13) < 0
        assert not b.reusable(a)
    # The uncentred bound can pass even when the centred one fails.
    a.positions[:] = ref
    a.positions[:, 2] -= .15
    a.positions[[0, -1], 2] += .30
    assert _core._skin_centred(a.positions, ref, b.skin, .31, 1e-13) >= 0
    assert b.reusable(a)
    a.positions[:] = ref
    move(a, .16)
    assert _core._skin_centred(a.positions, ref, b.skin, .31, 1e-13) >= 0
    assert not b.reusable(a)  # the original test decides the boundary


@pytest.mark.parametrize("n", [2048, 8192])
def test_fixed_expiry_agrees_with_full_search_bound(n):
    from turbomace import _core

    rng = np.random.default_rng(661)
    ref = rng.random((n, 3)) * 45.
    for scale in (.03, .08, .4):
        for _ in range(12):
            pos = ref + rng.normal(0., scale, ref.shape) + rng.normal(size=3)
            d = pos - ref
            peak = np.linalg.norm(d, axis=1).max()
            relative = np.linalg.norm(d - d.mean(axis=0), axis=1)
            bound = min(2 * peak, np.partition(relative, -2)[-2:].sum())
            assert (_core._skin_centred(pos, ref, .32, .32, 1e-13) < 0) == (bound > .32)


@pytest.mark.parametrize("n", [2048, 8192, 8193, 65536])
def test_centred_motion_defer_and_translation(n):
    from turbomace import _core

    ref = np.random.default_rng(718).random((n, 3)) * 45.
    rounding = 64 * np.finfo(float).eps
    limit = .32 - rounding * (6.64 + np.max(abs(ref)))

    def state(pos):
        return _core._skin_centred(pos, ref, .32, limit, rounding)

    for offset in (0., -50., 1.e5):
        pos = ref + offset
        pos[-1, 0] += .17
        assert state(pos) == 1  # the second residual is small
        pos[0, 0] -= .15
        assert state(pos) == 0  # leave equality and rounding to the full check
        pos[0, 0] -= .01
        assert state(pos) == -1
    assert state(ref + 1.e12) == 0
    pos = ref + .25
    pos[-1, 2] = np.nan
    assert state(pos) == 0
    # With a large common translation the displacement part of the guard
    # can exceed the room left by the reference scale alone.
    pos = ref + 1.e5
    pos[-1, 0] += .319
    assert _core._skin_centred(pos, ref, .32, .31999, 1.e-8) == 0


@pytest.mark.parametrize("case", ["hit", "expired", "boundary", "species", "pbc", "radii"])
def test_auto_centred_motion_invalidation(monkeypatch, search, case):
    from turbomace import _auto_skin as auto

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 11
    b = nl.SkinGraphBuilder(6., lambda z: z, skin=.32, cuda=True, backend="cuda")
    b.device_lists = len(a)
    ref = b.topology(a)[0]
    a.positions += [.45, -.4, .31]
    if case in ("expired", "boundary"):
        move(a, .17 if case == "expired" else .16)
    elif case == "species":
        a.numbers[-1] = 8
    elif case == "pbc":
        a.pbc[0] = False
    elif case == "radii":
        ref["radii2"] = np.full(len(a), .08**2)
    full = b.reusable
    expected = case != "radii" and full(a)
    calls = []
    monkeypatch.setattr(b, "reusable", lambda atoms: calls.append(atoms) or full(atoms))
    monkeypatch.setattr(auto, "_build_width", lambda *args: None)
    model = SimpleNamespace(_auto_nl=b, _auto_hits=0, _auto_volume=a.get_volume(),
                            _cuda_index=lambda: 0, _compute_skin_cuda=lambda *args: True)
    assert (auto._run(model, a, True, False) is True) == expected
    assert (model._auto_nl is b) == expected
    assert len(calls) == int(case in ("boundary", "species", "pbc"))


@pytest.mark.parametrize("degree", [32, 96])
def test_ase_fixed_motion_during_inner_trial(search, monkeypatch, degree):
    from turbomace import _core

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 11
    b = nl.SkinGraphBuilder(6., lambda z: z, skin="auto", cuda=True, backend="cuda")
    b.device_lists = len(a)
    # A dense list is still waiting for the shorter-list trial. A
    # sparse one already has its direct fixed-cell shortcut.
    record = nl._cuda_nl_device

    def build(*args, **kwargs):
        edges = record(*args, **kwargs)
        edges[0].shape = (degree * len(a),)
        return edges

    monkeypatch.setattr(nl, "_cuda_nl_device", build)
    ref = b._ase_topology(a)[0]
    assert b._ase_topology(a)[0] is ref
    assert ("contained" in ref) == (degree < 64)
    centred, states = _core._skin_centred, []

    def classify(*args):
        states.append(centred(*args))
        return states[-1]

    monkeypatch.setattr(_core, "_skin_centred", classify)
    move(a, .21)
    assert b._ase_topology(a)[0] is ref and not states
    a.positions[:] = ref["pos"] + [.4, 0., 0.]
    assert b._ase_topology(a)[0] is ref
    move(a, .26)
    assert b._ase_topology(a)[0] is not ref
    assert states == [1, -1] and len(search) == 2


def test_ase_centred_motion_checks_reference_scale(search):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    a.positions[1] += 10**7 * a.cell[0]
    b = nl.SkinGraphBuilder(6., lambda z: z, skin="auto", cuda=True, backend="cuda")
    b.device_lists = len(a)
    ref = b._ase_topology(a)[0]
    assert b._ase_topology(a)[0] is ref
    # A common translation forces the centred check. A displacement below
    # the nominal width is still too large for this unwrapped reference.
    a.positions[:, 0] += .5
    move(a, .25 - 1.e-7)
    assert b._ase_topology(a)[0] is not ref
    assert len(search) == 2


@pytest.mark.parametrize("offset", [0., .01])
def test_ase_dense_inner_retains_bounded_motion(search, monkeypatch, offset):
    class Edges:
        device = torch.device("cuda:0")

        def __init__(self, count):
            self.shape = (count,)

        def __len__(self):
            return self.shape[0]

    def record(atoms, cutoff, *, positions=None):
        search.append((cutoff, (atoms.positions if positions is None else positions).copy()))
        return (Edges((80 if cutoff < 6.5 else 100) * len(atoms)),) * 3

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    b = nl.SkinGraphBuilder(6., lambda z: z, skin="auto", cuda=True, backend="cuda")
    b.device_lists = len(a)
    outer = b._ase_topology(a)[0]
    for _ in range(nl.ASE_INNER_DELAY - 1):
        assert b._ase_topology(a)[0] is outer
    a.positions[0, 0] += offset
    anchor = a.positions.copy()
    inner = b._ase_topology(a)[0]
    assert inner is outer["inner"] and len(search) == 2
    assert search[-1][0] == 6.1
    np.testing.assert_array_equal(search[-1][1], anchor)
    for direction in (1., -1.):
        a.positions[0, 0] = anchor[0, 0] + direction * .045
        assert b._ase_topology(a)[0] is inner
        assert b.topology(a)[0] is outer

    # Three small components can exceed a Euclidean half-skin.
    a.positions[-1] += .03
    assert b._ase_topology(a)[0] is outer and outer["inner"] is None
    a.positions[:] = anchor
    assert b._ase_topology(a)[0] is outer
    assert len(search) == 2 and b.n_builds == 1


def test_motion_helpers_reject_invalid_arrays():
    from turbomace import _core

    ref = np.zeros((2048, 3))
    other = ref.copy()
    other[-1, :] = .4
    assert _core._skin_centred(other, ref[:-1], .32, .31, 1e-13) == 0
    assert _core._skin_centred(other, ref, np.nan, .31, 1e-13) == 0
    assert _core._skin_project(other, ref, ref, 2., np.empty_like(ref[:-1])) < 0
    misaligned = np.ndarray(ref.shape, buffer=bytearray(ref.nbytes + 1), offset=1)
    assert _core._skin_centred(other, misaligned, .32, .31, 1e-13) == 0
    assert _core._skin_project(other, ref, ref, 2., misaligned) < 0
    with pytest.raises(TypeError):
        _core._skin_project(other[:, ::-1], ref, ref, 2., np.empty_like(ref))


@pytest.mark.parametrize("bound", [False, True])
def test_unwrapped_image_expires_before_fixed_hit(monkeypatch, bound):
    from turbomace import _auto_skin as auto, _core

    # Moving each endpoint by just under half the skin can bring an
    # omitted image inside the cutoff after periodic reconstruction.
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    a.set_cell([38.01] * 3, scale_atoms=True)
    a.positions[:2] = [[1246005.7299999997, 1.964, 3.121], [6.239999999702981, 1.964, 3.121]]
    b = nl.SkinGraphBuilder(6., lambda z: z, skin=.32, backend="native")
    ref = b.topology(a)[0]
    assert not np.any((ref["i"] == 0) & (ref["j"] == 1))
    a.positions[:2, 0] = [1246005.8899999997, 6.079999999703981]
    i, j, shifts = nl._single_nl(a, 6., images=True)
    assert shifts[(i == 0) & (j == 1)].tolist() == [[32781, 0, 0]]
    assert _core._skin_fixed_motion(a.positions, ref["pos"], b.skin)
    assert not b.reusable(a)

    model = SimpleNamespace(_auto_nl=b, _auto_hits=0, _auto_volume=a.get_volume(), _cuda_index=lambda: 0)
    monkeypatch.setattr(auto, "_build_width", lambda *args: None)
    monkeypatch.setattr(auto, "_fresh_small", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    limits = []
    if bound:
        def submit(engine, pos, limit, stream, static):
            limits.append(limit)
            return _core._skin_fixed_motion(pos, ref["pos"], limit)

        monkeypatch.setenv("TM_CG_LEAN", "1")
        monkeypatch.setattr(auto, "_raw_stream", lambda *args: 0)
        model.engine = object()
        model._topo_dev = (ref["version"], object(), object())
        model._prepared = (ref["version"], len(a), ref.n_edges(), 1)
        io = model._cuda_io = SimpleNamespace(_in_host=object(), _out_host=object())
        model._skin_rec = dict(auto=(model._topo_dev, None), key=(len(a), True), index=0,
                               in_host=io._in_host, out_host=io._out_host,
                               fixed=(ref["version"], model._prepared, a.numbers.tobytes(), a.pbc.tobytes(), submit))
    assert auto._run(model, a, True, True) is None
    assert model._auto_nl is None
    assert limits == ([b._ase_limit(ref, b.skin)] if bound else [])


def test_compact_search_checks_outer_roundoff(monkeypatch):
    from turbomace import _auto_skin as auto, _core
    from ase import Atoms

    a = Atoms("Si2", cell=[5.937034531934141, 40., 40.], pbc=True,
              positions=[[9457.635755356034, 1., 1.], [9457.756263386138, 3.3014295794310375, 1.]])
    b = nl.SkinGraphBuilder(6., lambda z: z, skin=.48, backend="native")
    ref = b.topology(a)[0]
    assert not np.any((ref["i"] == 0) & (ref["j"] == 1) & (ref["S"][:, 0] == 1))
    delta = np.array([.2243534282224573, .0852381325733565, 0.])
    a.positions += [delta, -delta]
    i, j, shifts = nl._single_nl(a, 6., images=True)
    assert np.any((i == 0) & (j == 1) & (shifts[:, 0] == 1))
    ref["radii2"] = np.full(len(a), .241**2)
    assert _core._skin_radii_motion(a.positions, ref["pos"], ref["radii2"])
    assert _core._skin_fixed_motion(a.positions, ref["pos"], b.skin)
    assert not b.reusable(a)

    model = SimpleNamespace(_auto_nl=b, _auto_hits=32, r_max=6., species_of=lambda z: z)
    # The first admission at the new centre and subsequent hits must
    # both respect the outer search, even when the site radii pass.
    # Supply the device-list fields so the CPU fixture reaches the motion test.
    ref["dev"] = (ref["i"], ref["j"], ref["S"])
    ref["bounds"] = ref["pos"] - delta, ref["pos"] + delta
    monkeypatch.setattr(auto, "_rebuild", lambda *args, **kwargs: pytest.fail("unsafe centre"))
    assert auto._recentre(model, b, a, True) is None
    assert "bounds" not in ref
    monkeypatch.setattr(auto, "_build_width", lambda *args: None)
    monkeypatch.setattr(auto, "_fresh_small", lambda *args: None)
    assert auto._run(model, a, True, True) is None
    assert model._auto_nl is None


@pytest.mark.parametrize("layout", ["plain", "strided", "unaligned", "masked"])
def test_fixed_submit_rechecks_last_species(search, monkeypatch, layout):
    from turbomace import _auto_skin as auto

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 13
    b = nl.SkinGraphBuilder(6., lambda z: z, skin=.32, backend="cuda", cuda=True)
    b.device_lists = len(a)
    ref = b.topology(a)[0]
    if layout == "strided":
        a.arrays["numbers"] = np.repeat(a.numbers, 2)[::2]
    elif layout == "unaligned":
        z = np.ndarray(len(a), dtype=">i8", buffer=bytearray(8 * len(a) + 1), offset=1)
        z[:] = a.numbers
        z.flags.writeable = False
        a.arrays["numbers"] = z
        ref["numbers"] = z.copy()
    io = SimpleNamespace(_in_host=object(), _out_host=object())
    model = SimpleNamespace(_auto_nl=b, _auto_hits=0, _auto_volume=a.get_volume(), _cuda_index=lambda: 0,
                            _topo_dev=object(), _prepared=object(), engine=object(), _cuda_io=io)
    model._skin_rec = dict(auto=(model._topo_dev, None), key=(len(a), True), index=0, in_host=io._in_host,
                           out_host=io._out_host, fixed=(ref["version"], model._prepared, a.numbers.tobytes(),
                                                         a.pbc.tobytes(), lambda *args: True))
    monkeypatch.setenv("TM_CG_LEAN", "1")
    monkeypatch.setattr(auto, "_raw_stream", lambda *args: 0)
    monkeypatch.setattr(auto, "_result", lambda *args: True)
    monkeypatch.setattr(auto, "_build_width", lambda *args: None)
    assert auto._run(model, a, True, True) is True
    if layout == "masked":
        z = np.ma.array(a.numbers, mask=False, fill_value=14)
        z.data[-1] = 8
        z.mask[-1] = True
        a.arrays["numbers"] = z
    else:
        if layout == "unaligned":
            a.numbers.flags.writeable = True
        a.numbers[-1] = 8
    assert auto._run(model, a, True, True) is None
    assert model._auto_nl is None and model._auto_hits == 1
