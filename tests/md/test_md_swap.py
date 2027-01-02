"""Native swaps conserve composition and obey the canonical acceptance ratio."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from turbomace.md import SwapMonteCarlo
from turbomace.units import kB


class TwoSites:
    """Two unlike atoms on two sites. Swapping from the low state costs 0.1 eV."""

    @staticmethod
    def compute(structures, **kwargs):
        return {"energy": np.array([0.1 * at.positions[0, 0] for at in structures])}


def pair():
    return Atoms("NaCl", positions=[[0, 0, 0], [1, 0, 0]], charges=[0.9, -0.9])


def test_two_site_detailed_balance_and_zero_temperature():
    mc = SwapMonteCarlo(TwoSites(), seed=17)
    at = pair()
    hot = mc.run([at]*400, temperature=0.1/kB, structure_ids=range(400))
    # One uphill trial per independent walker, p=exp(-1).
    assert abs(sum(r.accepted for r in hot)/len(hot) - np.exp(-1)) < 0.06
    for r in hot:
        assert r.energy == pytest.approx(r.accepted * 0.1)
        np.testing.assert_array_equal(r.atoms.numbers, at.numbers)
        np.testing.assert_array_equal(r.atoms.get_initial_charges(), at.get_initial_charges())
    assert mc.run(at, temperature=0, cycles=8).accepted == 0
    at.positions[:] = at.positions[::-1].copy()
    downhill = mc.run(at, temperature=0, cycles=8)
    assert (downhill.accepted, downhill.attempts, downhill.energy) == (1, 8, 0)
    assert at.positions[0, 0] == 1


def test_hybrid_batched_and_single_walkers_agree():
    from turbomace import Electrostatics

    model = Electrostatics("dsf", cutoff=3, alpha=0.3)
    mc = SwapMonteCarlo(model, seed=7)
    at = Atoms("HHO", positions=[[0,0,0], [-0.4,0.8,0], [0.9,0.1,0]], charges=[0.04,0.04,-0.08])
    kw = dict(temperature=315, cycles=3, swaps_per_cycle=4, md_steps=3, timestep=0.2)
    r, _ = mc.run([at, at], structure_ids=[42, 11], **kw)
    solo = mc.run(at, structure_ids=[42], **kw)
    assert 0 < r.accepted <= r.attempts == 12
    assert solo.accepted == r.accepted
    np.testing.assert_allclose(solo.atoms.positions, r.atoms.positions, atol=1e-12)
    assert np.any(r.atoms.get_momenta())
    assert r.atoms.get_potential_energy() == pytest.approx(model.compute(r.atoms)["energy"], abs=1e-12)
    assert not at.has("momenta")


def test_swap_rejects_undefined_moves():
    mc = SwapMonteCarlo(TwoSites())
    with pytest.raises(ValueError, match="two elements"):
        mc.run(Atoms("H"), temperature=300)
    at = pair()
    at.set_constraint(FixAtoms([1]))
    with pytest.raises(NotImplementedError, match="unconstrained"):
        mc.run(at, temperature=300)


@pytest.mark.cuda
def test_hybrid_native_cuda_energies(variant_cases, cuda_device):
    from support.helpers import sample_structures
    from turbomace import load

    model = load(variant_cases()[0][0], device="cuda:0")
    structures = sample_structures()[:2]
    mc = SwapMonteCarlo(model, seed=3)
    results = mc.run(structures, temperature=400, cycles=2, swaps_per_cycle=3, md_steps=2, timestep=0.2)
    ref = model.compute([r.atoms for r in results], forces=False, stress=False)
    np.testing.assert_allclose([r.energy for r in results], ref["energy"], atol=1e-9, rtol=0)
    assert all(r.attempts == 6 for r in results)


class Wavy:
    """Deterministic energies that depend on which atom sits where, the same in any batch."""

    calls = 0

    def compute(self, structures, **kwargs):
        type(self).calls += 1
        return {"energy": np.array([float(np.sum(np.sin(at.numbers * 0.7 + at.positions @ [1.3, -0.4, 0.9])))
                                    for at in structures])}


def serial_reference(model, structures, ids, temps, swaps, seed):
    """The sampler's original one-proposal-per-call loop: every decision and the final streams."""
    walkers = [at.copy() for at in structures]
    groups = [[np.flatnonzero(at.numbers == z) for z in np.unique(at.numbers)] for at in walkers]
    streams = [np.random.default_rng([seed, i, 0]) for i in ids]
    energies = np.asarray(model.compute(walkers)["energy"], dtype=float)
    decisions = []
    for _ in range(swaps):
        trials = []
        for at, by_type, rng in zip(walkers, groups, streams):
            a, b = rng.choice(len(by_type), 2, replace=False)
            i, j = rng.choice(by_type[a]), rng.choice(by_type[b])
            trial = at.copy()
            trial.positions[[i, j]] = trial.positions[[j, i]]
            trials.append(trial)
        candidates = np.asarray(model.compute(trials)["energy"], dtype=float)
        row = []
        for s, (rng, trial) in enumerate(zip(streams, trials)):
            delta = candidates[s] - energies[s]
            ok = bool(delta <= 0 or (temps[s] > 0 and rng.exponential() * kB * temps[s] >= delta))
            if ok:
                walkers[s], energies[s] = trial, candidates[s]
            row.append(ok)
        decisions.append(row)
    return walkers, energies, np.array(decisions), [rng.bit_generator.state for rng in streams]


def alloy(n, seed):
    rng = np.random.default_rng(seed)
    numbers = rng.permutation([29] * (n - n // 3) + [28] * (n // 3))
    return Atoms(numbers=numbers, positions=rng.uniform(0, 4, (n, 3)))


@pytest.mark.parametrize("prefetch", [1, 2, 3, 8, 16])
def test_prefetch_replays_every_serial_decision_and_stream(prefetch, monkeypatch):
    # cold, warm, hot and zero-temperature walkers with mixed IDs; every prefix length checks every
    # decision, including short final blocks (7 is not a multiple of 2, 3, 8 or 16)
    structures = [alloy(12, 1), alloy(9, 2), alloy(16, 3), Atoms("NaCl", positions=[[0, 0, 0], [1, 0, 0]])]
    ids, temps = [42, 11, 5, 9], [0.4 / kB, 0.05 / kB, 30 / kB, 0.0]
    created = []
    real = np.random.default_rng
    monkeypatch.setattr(np.random, "default_rng", lambda *a: created.append(real(*a)) or created[-1])
    mc = SwapMonteCarlo(Wavy(), seed=19)
    _, _, decisions, _ = serial_reference(Wavy(), structures, ids, temps, 21, 19)
    assert 0 < decisions.mean() < 1 and decisions[:, 1].mean() < decisions[:, 2].mean()  # rejections and acceptances
    for swaps in range(1, 22, 4):
        ref_atoms, ref_e, ref_dec, ref_states = serial_reference(Wavy(), structures, ids, temps, swaps, 19)
        created.clear()
        out = mc.run(structures, temperature=temps, swaps_per_cycle=swaps, structure_ids=ids, prefetch=prefetch)
        assert [rng.bit_generator.state for rng in created] == ref_states
        for r, at, e, acc in zip(out, ref_atoms, ref_e, ref_dec.sum(axis=0)):
            np.testing.assert_array_equal(r.atoms.positions, at.positions)
            assert (r.energy, r.accepted, r.attempts) == (e, acc, swaps)


def test_prefetch_cuts_model_calls_when_rejections_dominate():
    structures = [alloy(12, 1), alloy(16, 3)]
    mc = SwapMonteCarlo(Wavy(), seed=4)
    counts = {}
    for k in (1, 8):
        Wavy.calls = 0
        mc.run(structures, temperature=0.02 / kB, cycles=2, swaps_per_cycle=32, prefetch=k)
        counts[k] = Wavy.calls
    assert counts[1] == 1 + 2 * 32 and counts[8] < counts[1] / 3


def test_prefetch_equal_energies_and_unused_candidates():
    class Flat:
        """Every swap costs nothing; only the first candidate of a call is finite."""

        def compute(self, structures, **kwargs):
            return {"energy": np.r_[0.0, np.full(len(structures) - 1, np.nan)]}

    at = alloy(6, 4)
    # a zero difference is accepted without a variate, so later (non-finite) candidates are never used
    r = SwapMonteCarlo(Flat(), seed=2).run(at, temperature=300, swaps_per_cycle=5, prefetch=4)
    assert (r.accepted, r.attempts) == (5, 5)

    class Rising:
        """The start costs nothing; a call's first candidate is uphill and the rest are non-finite."""

        def compute(self, structures, **kwargs):
            return {"energy": np.r_[float(len(structures) > 1), np.full(len(structures) - 1, np.nan)]}

    # a consumed non-finite energy still raises: the first candidate is rejected at zero temperature
    with pytest.raises(ValueError, match="finite potential energy"):
        SwapMonteCarlo(Rising(), seed=2).run(at, temperature=0, swaps_per_cycle=3, prefetch=3)


def test_prefetch_falls_back_when_a_large_batch_fails():
    class Small(Wavy):
        def compute(self, structures, **kwargs):
            if len(structures) > 3:
                raise MemoryError("out of memory")
            return super().compute(structures)

    structures = [alloy(12, 1), alloy(16, 3)]
    ref = SwapMonteCarlo(Wavy(), seed=6).run(structures, temperature=0.1 / kB, swaps_per_cycle=9)
    with pytest.warns(RuntimeWarning, match="prefetch=1"):
        out = SwapMonteCarlo(Small(), seed=6).run(structures, temperature=0.1 / kB, swaps_per_cycle=9, prefetch=8)
    for a, b in zip(out, ref):
        np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)
        assert a.accepted == b.accepted
    for bad in (0, True, -2):
        with pytest.raises(ValueError, match="prefetch"):
            SwapMonteCarlo(Wavy()).run(structures, temperature=300, prefetch=bad)


def test_auto_prefetch_replays_serial_and_follows_the_cost_model():
    from turbomace.md.swap import _AutoPrefetch

    structures = [alloy(12, 1), alloy(16, 3)]
    for t in (0.02 / kB, 3 / kB):
        ref = SwapMonteCarlo(Wavy(), seed=8).run(structures, temperature=t, cycles=2, swaps_per_cycle=40)
        out = SwapMonteCarlo(Wavy(), seed=8).run(structures, temperature=t, cycles=2, swaps_per_cycle=40,
                                                 prefetch="auto")
        for a, b in zip(out, ref):
            np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)
            assert (a.accepted, a.energy) == (b.accepted, b.energy)

    def chosen(p, fixed, per_candidate, walkers=1):
        auto = _AutoPrefetch()
        assert auto.choose(walkers) == 1
        auto.record(walkers, 1.0, 0, 1)  # a first round at each size is not used
        auto.record(walkers, fixed + per_candidate * walkers, 0, 1)
        assert auto.choose(walkers) == 4
        for n in (4 * walkers, 4 * walkers, 2 * walkers, 2 * walkers):
            auto.record(n, fixed + per_candidate * n, 0, 1)
        auto.accepted, auto.consumed = round(p * 1000), 1000
        return auto.choose(walkers)

    # launch-bound calls: prefetch as far as allowed when nothing is accepted, a few when most moves are
    # (a second candidate costs 0.1% and is consumed 10% of the time); costly candidates: serial
    assert chosen(0.0, 1e-3, 1e-6) == 16
    assert chosen(0.9, 1e-3, 1e-6) == 3
    assert chosen(0.9, 1e-4, 1e-3) == 1
    assert chosen(0.2, 1e-3, 2e-5) == 12
    assert chosen(0.2, 1e-3, 2e-5, walkers=8) == 6  # the same time per candidate fills up with walkers
    with pytest.raises(ValueError, match="auto"):
        SwapMonteCarlo(Wavy()).run(structures, temperature=300, prefetch="fast")


def test_prefetch_with_a_real_model_split_by_max_atoms():
    """A real (synthetic MACE) model whose prefetched batches are split by ``max_atoms`` into several engine calls
    makes the decisions of serial sampling, with the same final structures, counts and energies in fp64."""
    from support.helpers import sample_structures
    from support.model_cases import variant_export
    from turbomace import load

    model = load(variant_export("residual"))
    at = sample_structures()[0]  # 16 atoms of H, C and O
    kw = dict(temperature=3000, swaps_per_cycle=24, structure_ids=[3, 8])
    ref = SwapMonteCarlo(model, seed=5).run([at, at], **kw)
    out = SwapMonteCarlo(model, seed=5, max_atoms=3 * len(at)).run([at, at], prefetch=8, **kw)  # 16 per call, split
    assert 0 < sum(r.accepted for r in ref) < 48
    for a, b in zip(out, ref):
        np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)
        assert a.accepted == b.accepted
        assert a.energy == pytest.approx(b.energy, abs=1e-10)


def chain(cells=16, seed=1):
    """A diamond column of mixed H, C and O, narrower than the synthetic cutoff (4.5 A) across and 3.57 A per cell
    long, so a patch has periodic self-images and (from 16 cells) is a strict part of the cell."""
    from ase.build import bulk

    at = bulk("C", "diamond", a=3.57, cubic=True) * (1, 1, cells)
    at.numbers = np.random.default_rng(seed).choice([1, 6, 8], len(at))
    at.rattle(0.05, seed=seed)
    return at


def unlike_pairs(at, count, seed):
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < count:
        i, j = map(int, rng.choice(len(at), 2, replace=False))
        if at.numbers[i] != at.numbers[j]:
            pairs.append((i, j))
    return pairs


@pytest.mark.parametrize("variant,layers", [("residual", 2), ("density", 2), ("agnesi_zbl", 2), ("one_layer", 1),
                                            ("three_layers", 3)])
def test_local_changes_equal_full_evaluations_through_accepted_swaps(variant, layers):
    """Each patch's energy change equals the difference of two full evaluations, for close, distant and image pairs,
    while every swap is accepted so the cached species, site energies and atom-to-site map are reused (#774)."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md.swap import _local_layers, _Sites

    model = load(variant_export(variant))
    assert _local_layers(model) == layers
    at = chain()
    sites = [_Sites(model, at, layers, largest=1.0)]
    mc = SwapMonteCarlo(model)
    energy = mc._energies([at])
    smallest = len(at)
    for i, j in unlike_pairs(at, 10, 3) + [(0, 1), (0, len(at) - 1)]:
        trial = SwapMonteCarlo._swapped(at, i, j)
        changes, updates = mc._changes([at], energy, sites, [(0, i, j)])
        new = mc._energies([trial])
        assert changes[0] == pytest.approx(new[0] - energy[0], abs=1e-9)
        smallest = min(smallest, len(updates[0][0]))
        at.positions[[i, j]] = at.positions[[j, i]]
        sites[0].accept(i, j, *updates[0])
        energy = new
    assert smallest < len(at) // 2  # the targets were a strict part of the cell


@pytest.mark.parametrize("variant,layers", [("residual", 2), ("density", 2), ("agnesi_zbl", 2), ("one_layer", 1),
                                            ("three_layers", 3)])
def test_stored_sums_equal_full_evaluations_through_accepted_swaps(variant, layers):
    """Energy changes from stored message sums equal the differences of full evaluations for close, distant and image
    pairs. Rejected changes leave no trace, and after the accepted ones the stored values are those of a fresh
    evaluation (#1059)."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md._swap_sums import Stages, StoredSums

    model = load(variant_export(variant), spline_tol=1e-10)  # the sums have radial tables of their own
    at = chain()
    stages = Stages(model)
    assert len(stages.layers) == layers
    sites = StoredSums(stages, at)
    energy = SwapMonteCarlo(model)._energies
    current = energy([at])[0]
    assert sites.site_energy.sum() == pytest.approx(current, rel=1e-12, abs=1e-9)
    pairs = unlike_pairs(at, 10, 3) + [(0, 1), (0, len(at) - 1)]
    for k, (i, j) in enumerate(pairs):
        rejected = unlike_pairs(at, 1, 50 + k)[0]
        for a, b in (rejected, (i, j)):
            trial = energy([SwapMonteCarlo._swapped(at, a, b)])[0]
            assert sites.change(a, b) == pytest.approx(trial - current, abs=1e-9)
        sites.accept(i, j)
        at.positions[[i, j]] = at.positions[[j, i]]
        current = trial
    with pytest.raises(RuntimeError, match="do not hold the change"):  # it was committed
        sites.accept(i, j)
    fresh = StoredSums(stages, SwapMonteCarlo._swapped(at, 0, 0))
    order = fresh.site_of[np.argsort(sites.site_of)]  # the fresh sites are in atom order
    assert set(fresh.values) == set(sites.values)
    for name, values in fresh.values.items():
        np.testing.assert_allclose(sites.values[name][:len(at)], values[order], rtol=0, atol=1e-11, err_msg=name)
    np.testing.assert_allclose(sites.site_energy, fresh.site_energy[order], rtol=0, atol=1e-10)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_stored_sums_use_the_model_projection(precision, monkeypatch):
    """The last angular paths vanish on the model. The walker's sums should shrink too, even on a later load."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace._zero_projection import prune_zero_projection
    from turbomace.md._swap_sums import Stages, StoredSums

    program = variant_export("residual")
    msg = next(op for op in program.ops if op.output == "msg1")
    for j, (_, out) in enumerate(msg.attrs["paths"]):
        if out:
            key = msg.params[f"w{j}"]
            program.tensors[key] = program.tensors[key].astype(np.float64) * 1e-97
    monkeypatch.setenv("TM_ZERO_PROJECTION", "0")
    full = load(program, precision=precision)
    energy = SwapMonteCarlo(load(program, precision="fp64"))._energies
    # Lower the narrow program explicitly with automatic pruning off. This is the bitwise reference.
    narrow = load(prune_zero_projection(program, double=precision == "fp64"), precision=precision)
    monkeypatch.setenv("TM_ZERO_PROJECTION", "1")
    compact = load(program, precision=precision)
    at = chain(8)
    wide = StoredSums(Stages(full), at)
    ref = StoredSums(Stages(narrow), at)
    monkeypatch.setenv("TM_ZERO_PROJECTION", "0")
    sites = StoredSums(Stages(compact), at)
    assert sites.values["msg1"].shape == (len(at), 16)
    assert wide.values["msg1"].shape == (len(at), 256)
    assert len(msg.attrs["irreps_out"]) == 4 and compact.program is full.program is program
    # On macOS the 256- and 16-column stages can round differently. Also check each proposal
    # against two fresh, unpruned fp64 evaluations using the swap limits below.
    tol = 2e-5 if precision == "fp32" else 1e-9
    current = energy([at])[0]
    for k, (i, j) in enumerate(unlike_pairs(at, 8, 41)):
        trial = energy([SwapMonteCarlo._swapped(at, i, j)])[0]
        change = sites.change(i, j)
        assert change == ref.change(i, j)
        assert change == pytest.approx(wide.change(i, j), abs=tol, rel=0)
        assert change == pytest.approx(trial - current, abs=tol, rel=0)
        if k % 3:
            sites.accept(i, j)
            ref.accept(i, j)
            wide.accept(i, j)
            at.positions[[i, j]] = at.positions[[j, i]]
            current = trial
        np.testing.assert_array_equal(sites.site_energy, ref.site_energy)
        np.testing.assert_allclose(sites.site_energy, wide.site_energy, atol=tol, rtol=0)
    assert sites.values.keys() == ref.values.keys()
    for key in sites.values:
        np.testing.assert_array_equal(sites.values[key][:len(at)], ref.values[key][:len(at)], err_msg=key)


@pytest.mark.parametrize("flush", ["0", "1"])
def test_stored_sums_follow_the_model_flush_setting(flush, monkeypatch):
    """The element table also uses the model's choice when no convolution is pruned."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md._swap_sums import Stages

    program = variant_export("residual")
    up = next(op for op in program.ops if op.output == "up0")
    key = up.params["w0"]
    program.tensors[key] = program.tensors[key].astype(np.float64) * 1e-97
    monkeypatch.setenv("TM_ZERO_PROJECTION", "1")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", flush)
    model = load(program, precision="fp64")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "0" if flush == "1" else "1")
    assert np.any(Stages(model).table["up0"]) == (flush == "0")
    assert np.any(program.tensors[key])


@pytest.mark.parametrize("source", ["activations", "contraction"])
def test_stored_sums_keep_rescaled_weights(monkeypatch, source):
    """Successive activations or repeated inputs undo tiny weights. Preserve them in every swap layer."""
    from support.model_cases import rescaled_contraction_export, rescaled_radial_export, variant_export
    from turbomace import load
    from turbomace.md._swap_sums import Stages, StoredSums

    monkeypatch.setenv("TM_ZERO_PROJECTION", "1")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "1")
    program = (rescaled_radial_export(split=True) if source == "activations"
               else rescaled_contraction_export("residual", 55))
    model = load(program, precision="fp64")
    at = chain(6)
    sites = StoredSums(Stages(model), at)
    assert sites.values["msg1"].shape == (len(at), 256)
    i, j = unlike_pairs(at, 1, 21)[0]
    if source == "contraction":
        # Compare with the unscaled program in case both the full model
        # and its separately lowered stages made the same wrong decision.
        original = StoredSums(Stages(load(variant_export("residual"), precision="fp64")), at)
        np.testing.assert_array_equal(sites.site_energy, original.site_energy)
        assert sites.change(i, j) == original.change(i, j)
    before, after = SwapMonteCarlo(model)._energies([at, SwapMonteCarlo._swapped(at, i, j)])
    assert sites.change(i, j) == pytest.approx(after - before, abs=1e-9, rel=0)


def test_stored_sums_in_fp32_stay_near_the_model_and_start_again(monkeypatch):
    """After long fp32 chains the energy changes are as close to the fp64 model as those of full fp32 evaluations, and
    the sums are evaluated again after the set number of updates per site."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md import _swap_sums
    from turbomace.md._swap_sums import Stages, StoredSums

    program = variant_export("residual")
    single, double = load(program, precision="fp32"), load(program, precision="fp64")
    at = chain(8)
    rebuilds = []
    rebuild = StoredSums.rebuild
    monkeypatch.setattr(StoredSums, "rebuild",
                        lambda self: rebuilds.append(getattr(self, "updated", 0) / self.n) or rebuild(self))
    monkeypatch.setattr(_swap_sums, "REBUILD", 30)
    sites = StoredSums(Stages(single), at)
    assert all(v.dtype == np.float32 for v in sites.values.values())
    for i, j in unlike_pairs(at, 150, 9):
        sites.change(i, j)
        sites.accept(i, j)
        at.positions[[i, j]] = at.positions[[j, i]]
    assert len(rebuilds) > 2 and rebuilds[0] == 0 and all(30 <= updates < 31 for updates in rebuilds[1:])
    pairs = unlike_pairs(at, 8, 10)
    stack = [at] + [SwapMonteCarlo._swapped(at, i, j) for i, j in pairs]
    full = SwapMonteCarlo(double)._energies(stack)
    np.testing.assert_allclose([sites.change(i, j) for i, j in pairs], full[1:] - full[0], rtol=0, atol=2e-5)


@pytest.mark.parametrize("local", ["patch", "sums"])
def test_local_runs_make_the_full_decisions(local, monkeypatch):
    """Local energy changes with prefetch, several walkers, a zero-temperature walker, max_atoms batches and MD blocks
    make the decisions of the full path; the returned energies are full evaluations."""
    from support.model_cases import variant_export
    from turbomace import load

    from turbomace.md import swap

    model = load(variant_export("residual"))
    # patches on the first or stored sums on the first two, the full path on the others
    structures = [chain(48, 1), chain(12, 2), chain(4, 3)]
    kw = dict(temperature=[3000, 600, 0], swaps_per_cycle=12, cycles=2, md_steps=2, structure_ids=[4, 1, 7])
    sizes, moves = [], []
    patch, change = swap._Sites.patch, swap.StoredSums.change
    monkeypatch.setattr(swap._Sites, "patch", lambda self, i, j: sizes.append(len(patch(self, i, j)[0]) / self.n)
                        or patch(self, i, j))
    monkeypatch.setattr(swap.StoredSums, "change", lambda self, i, j: moves.append((i, j)) or change(self, i, j))
    for prefetch, max_atoms in ((1, None), (4, 200)):
        ref = SwapMonteCarlo(model, seed=2, max_atoms=max_atoms).run(structures, prefetch=prefetch, **kw)
        out = SwapMonteCarlo(model, seed=2, max_atoms=max_atoms).run(structures, prefetch=prefetch, local=local, **kw)
        assert 0 < sum(r.accepted for r in ref) < 72
        for a, b in zip(out, ref):
            assert a.accepted == b.accepted
            np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(a.atoms.numbers, b.atoms.numbers)
            assert a.energy == pytest.approx(b.energy, abs=1e-9)
            assert a.atoms.get_potential_energy() == a.energy
    if local == "patch":
        assert min(sizes) < 0.5 < max(sizes) and not moves
    else:
        assert not sizes and len(moves) == 2 * 48  # each attempt of the first two once, whatever the prefetch


def test_local_rechecks_near_threshold_and_falls_back(monkeypatch):
    """A decision within recheck of its threshold is made from full evaluations; a model without local site energies
    warns and keeps the full path."""
    from support.model_cases import variant_export
    from turbomace import load

    model = load(variant_export("residual"))
    calls = []
    original = SwapMonteCarlo._recheck
    monkeypatch.setattr(SwapMonteCarlo, "_recheck",
                        lambda self, at, move: calls.append(move) or original(self, at, move))
    kw = dict(temperature=900, swaps_per_cycle=10, structure_ids=[3])
    ref = SwapMonteCarlo(model, seed=1).run([chain(48)], **kw)
    for local in ("patch", True):  # True: stored sums on the CPU
        calls.clear()
        out = SwapMonteCarlo(model, seed=1).run([chain(48)], local=local, recheck=np.inf, **kw)
        assert len(calls) == 10 and out[0].accepted == ref[0].accepted
        np.testing.assert_allclose(out[0].atoms.positions, ref[0].atoms.positions, atol=1e-9)
    with pytest.raises(ValueError, match="local must be"):
        SwapMonteCarlo(model).run([chain()], temperature=300, local="sites")
    monkeypatch.setattr(model, "is_cuda", True)
    with pytest.raises(ValueError, match="needs a CPU model"):
        SwapMonteCarlo(model).run([chain()], temperature=300, local="sums")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="recheck"):
        SwapMonteCarlo(model).run([chain()], temperature=300, local=True, recheck=-1.0)
    with pytest.warns(RuntimeWarning, match="local=True needs"):
        res = SwapMonteCarlo(Wavy(), seed=4).run(alloy(12, 1), temperature=300, swaps_per_cycle=5, local=True)
    assert res.attempts == 5


@pytest.mark.cuda
def test_local_cuda_makes_the_full_decisions(cuda_device, monkeypatch):
    """On CUDA a column long enough for patches (a third of the cell at most) and one that keeps the full path, with
    prefetch and MD blocks: the decisions of the full path, and patch changes equal to full evaluations."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md import swap

    model = load(variant_export("residual"), device="cuda:0")
    structures = [chain(64, 1), chain(40, 2)]
    sizes = []
    patch = swap._Sites.patch
    monkeypatch.setattr(swap._Sites, "patch", lambda self, i, j: sizes.append(len(patch(self, i, j)[0]) / self.n)
                        or patch(self, i, j))
    kw = dict(temperature=[3000, 600], swaps_per_cycle=16, cycles=2, md_steps=2, structure_ids=[2, 5], prefetch=4)
    ref = SwapMonteCarlo(model, seed=6).run(structures, **kw)
    out = SwapMonteCarlo(model, seed=6).run(structures, local=True, **kw)
    assert 0 < sum(r.accepted for r in ref) < 64 and min(sizes) < 0.35 < max(sizes)
    for a, b in zip(out, ref):
        assert a.accepted == b.accepted
        np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, rtol=0, atol=1e-9)
        assert a.energy == pytest.approx(b.energy, abs=1e-9)
    at = structures[0]
    mc = SwapMonteCarlo(model)
    sites = [swap._Sites(model, at, 2)]
    pairs = unlike_pairs(at, 8, 5)
    changes, _ = mc._changes([at], mc._energies([at]), sites, [(0, i, j) for i, j in pairs])
    full = mc._energies([at] + [SwapMonteCarlo._swapped(at, i, j) for i, j in pairs])
    np.testing.assert_allclose(changes, full[1:] - full[0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("variant", ["one_layer", "density", "agnesi_zbl", "three_layers"])
def test_stored_sums_commit_independent_sets_of_sites(variant):
    """Compare a single pass over three separated changes with serial decisions and fresh sums."""
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md._swap_sums import Stages, StoredSums

    model = load(variant_export(variant), spline_tol=1e-10)  # the sums have radial tables of their own
    at = chain(32)
    stages = Stages(model)
    sites = StoredSums(stages, at)
    # The first change straddles the periodic boundary. Every region can change
    # several mutually interacting sites, but its affected energies are disjoint.
    groups = [np.array([len(at)-1, 0, 1, 2, 3, 4]), np.arange(80, 87), np.arange(160, 169)]
    regions = [(sites.hops(g, stages.depth) >= 0) for g in groups]
    assert np.max(np.sum(regions, axis=0)) == 1
    for keep in ([False]*3, [True, False, True], [False, True, False], [True]*3):
        trial = at.copy()
        for g in groups:
            trial.numbers[g] = np.roll(at.numbers[g], 1)
        changed = np.flatnonzero(at.numbers != trial.numbers)
        targets, new = sites.propose_sites(changed, model.species_of(trial.numbers[changed]))
        current = float(model.compute(at, forces=False, stress=False)["energy"])
        mask = np.zeros(len(at), dtype=bool)
        for g, region, accepted in zip(groups, regions, keep):
            select = region[targets]
            delta = (new[select] - sites.site_energy[targets[select]]).sum()
            single = at.copy()
            single.numbers[g] = trial.numbers[g]
            energy = float(model.compute(single, forces=False, stress=False)["energy"])
            assert delta == pytest.approx(energy - current, abs=1.e-9)
            if accepted:
                at, current = single, energy
                mask |= region
        sites.accept_sites(mask)
        assert sites.site_energy.sum() == pytest.approx(current, rel=1e-12, abs=1.e-9)
        with pytest.raises(RuntimeError, match="do not hold"):
            sites.accept_sites(mask)
    fresh = StoredSums(stages, at)
    np.testing.assert_array_equal(sites.species, fresh.species)
    for name, values in fresh.values.items():
        np.testing.assert_allclose(sites.values[name][:len(at)], values, rtol=0, atol=2.e-11, err_msg=name)
