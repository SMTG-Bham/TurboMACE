"""Continuation through equilibration, Metropolis rejections and interrupted trace writes."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.constraints import FixAtoms
from support.pimd_helpers import HarmonicTrap
from turbomace.pimd import pimd_splitting


def _case(projected):
    options = dict(beads=4, temperature=300., points=3, replicas=2, seed=25, timestep=.5, discard=3.,
                   skin=.1, project_rotation=projected)
    if projected:
        return molecule("NH3"), dict(options, rotation=-np.eye(3))
    atoms = Atoms("HO", positions=[[-.3, 0., 0.], [0., 0., 2.]])
    atoms.set_constraint(FixAtoms(indices=[1]))
    return atoms, dict(options, rotation=np.diag([-1., 1., 1.]))


def _equal(a, b):
    for name, value in vars(a).items():
        np.testing.assert_equal(value, getattr(b, name), err_msg=name)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("scheme", ["cayley", "exact"])
def test_extend_and_reopen(tmp_path, projected, scheme):
    atoms, opts = _case(projected)
    opts.update(free_ring=scheme, max_atoms=16)
    if projected:
        opts.update(timestep=1., discard=6.)
    model = HarmonicTrap(2.)
    complete = pimd_splitting(atoms, model, steps=23, **opts)
    if projected:
        assert complete.acceptance.min() < 1  # rejected proposals contribute the old derivative
    part = pimd_splitting(atoms, model, steps=12, run_dir=tmp_path, checkpoint_interval=4, **opts)
    calls = model.calls
    _equal(part, pimd_splitting(atoms, model, steps=12, run_dir=tmp_path, **opts))
    assert model.calls == calls
    with (tmp_path / "integrand.bin").open("ab") as out:
        out.write(b"uncommitted")
    resumed = pimd_splitting(atoms, model, steps=23, run_dir=tmp_path, checkpoint_interval=5, **opts)
    _equal(complete, resumed)
    _equal(complete, pimd_splitting(atoms, model, steps=23, run_dir=tmp_path, **opts))
    assert (tmp_path / "integrand.bin").stat().st_size == 18 * 3 * 2 * 8


@pytest.mark.parametrize("projected", [False, True])
def test_resume_before_first_sample(tmp_path, projected, monkeypatch):
    atoms, opts = _case(projected)
    model = HarmonicTrap(1.)
    expected = pimd_splitting(atoms, model, steps=12, **opts)
    compute = model.compute_torch

    def interrupt(*args, **kwargs):
        if model.calls == 18:
            raise RuntimeError("interrupted")
        return compute(*args, **kwargs)

    with monkeypatch.context() as p:
        p.setattr(model, "compute_torch", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            pimd_splitting(atoms, model, steps=12, run_dir=tmp_path, checkpoint_interval=4, **opts)
    assert not (tmp_path / "integrand.bin").exists()
    _equal(expected, pimd_splitting(atoms, model, steps=12, run_dir=tmp_path, **opts))


def test_retry_partition_survives_restart(tmp_path):
    from support.pimd_helpers import CudaLikeOOM

    atoms, opts = _case(False)
    opts.update(skin=5.)
    expected = pimd_splitting(atoms, HarmonicTrap(1.), steps=16, **opts)

    class SplitLater(CudaLikeOOM):
        def compute_torch(self, *args, **kwargs):
            if self.inner.calls == 2:
                self.oom_above = 12
            return super().compute_torch(*args, **kwargs)

    model = SplitLater(HarmonicTrap(1.), oom_above=100)
    pimd_splitting(atoms, model, steps=9, run_dir=tmp_path, **opts)
    assert max(model.batch_atoms) == 48 and model.batch_atoms[-1] <= 12
    model.batch_atoms.clear()
    resumed = pimd_splitting(atoms, model, steps=16, run_dir=tmp_path, **opts)
    assert max(model.batch_atoms) <= 12
    _equal(expected, resumed)


def test_resume_rejects_changed_inputs(tmp_path):
    atoms, opts = _case(False)
    model = HarmonicTrap(1.)
    opts.update(run_dir=tmp_path, steps=12)
    pimd_splitting(atoms, model, **opts)
    calls = model.calls
    for name, value in [("beads", 6), ("steps", 9), ("seed", 99), ("discard", 1.), ("temperature", 295.),
                        ("points", 2), ("replicas", 1), ("skin", 0.), ("max_atoms", 10), ("free_ring", "exact")]:
        with pytest.raises(ValueError, match=name):
            pimd_splitting(atoms, model, **{**opts, name: value})
    atoms.set_constraint()
    with pytest.raises(ValueError, match="mobile"):
        pimd_splitting(atoms, model, **opts)
    assert model.calls == calls


@pytest.mark.parametrize("damage", ["short", "changed", "missing-state", "wrong-step", "wrong-driver"])
def test_refuse_incomplete_history_or_state(tmp_path, damage):
    import json

    from turbomace.pimd import checkpoint

    atoms, opts = _case(False)
    model = HarmonicTrap(1.)
    opts.update(steps=10, run_dir=tmp_path)
    pimd_splitting(atoms, model, **opts)
    samples = tmp_path / "integrand.bin"
    saved = checkpoint.latest(tmp_path / "checkpoints")
    if damage == "short":
        samples.write_bytes(samples.read_bytes()[:-8])
    elif damage == "changed":
        samples.write_bytes(b"\xff" * samples.stat().st_size)
    elif damage == "missing-state":
        (saved / "half.npy").unlink()
    else:
        meta = json.loads((saved / "meta.json").read_text())
        if damage == "wrong-step":
            meta["step"] -= 1
        else:
            meta["driver"]["args"]["seed"] = 13
        (saved / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="checkpoint|integrand"):
        pimd_splitting(atoms, model, **opts)


def test_checkpoint_inputs(tmp_path):
    atoms, opts = _case(False)
    model = HarmonicTrap(1.)
    for interval in (-1, True, .5, 2):
        with pytest.raises(ValueError, match="checkpoint_interval"):
            pimd_splitting(atoms, model, steps=10, checkpoint_interval=interval, **opts)
    path = tmp_path / "integrand.bin"
    path.write_bytes(b"other data")
    with pytest.raises(ValueError, match="without a pimd_splitting driver"):
        pimd_splitting(atoms, model, steps=10, run_dir=tmp_path, **opts)
    assert path.read_bytes() == b"other data"
    assert model.calls == 0


@pytest.mark.parametrize("centroid", [False, True])
def test_periodic_lists_and_images(tmp_path, monkeypatch, centroid):
    import torch

    from support.relax_helpers import LJModel

    # This pair potential uses autograd to supply forces to a no-grad sampler.
    monkeypatch.setattr(LJModel, "compute_torch", torch.enable_grad()(LJModel.compute_torch))
    monkeypatch.setenv("TM_PIMD_CENTROID", str(int(centroid)))
    atoms = Atoms("Ar2", positions=[[.0001, 1., 1.], [0., 4.7, 1.]], pbc=True, cell=[8., 9., 10.])
    atoms.set_constraint(FixAtoms(indices=[1]))
    opts = dict(temperature=300., beads=3, points=3, replicas=2, seed=27, timestep=2., skin=.08,
                rotation=np.diag([-1., 1., 1.]), max_atoms=10)
    complete = pimd_splitting(atoms, LJModel(), steps=19, **opts)
    pimd_splitting(atoms, LJModel(), steps=9, run_dir=tmp_path, **opts)
    _equal(complete, pimd_splitting(atoms, LJModel(), steps=19, run_dir=tmp_path, **opts))
    monkeypatch.setenv("TM_PIMD_CENTROID", str(int(not centroid)))
    with pytest.raises(ValueError, match="centroid_lists"):
        pimd_splitting(atoms, LJModel(), steps=19, run_dir=tmp_path, **opts)


def test_trace_truncated_during_run(tmp_path, monkeypatch):
    from turbomace.pimd import checkpoint

    atoms, opts = _case(False)
    original = checkpoint.save

    def truncate(*args, **kwargs):
        path = original(*args, **kwargs)
        history = tmp_path / "integrand.bin"
        if history.exists():
            history.write_bytes(b"")
        return path

    monkeypatch.setattr(checkpoint, "save", truncate)
    with pytest.raises(ValueError, match="incomplete.*integrand"):
        pimd_splitting(atoms, HarmonicTrap(1.), steps=14, run_dir=tmp_path, checkpoint_interval=7, **opts)


def test_refuse_inconsistent_saved_shape(tmp_path):
    from turbomace.pimd import checkpoint
    from turbomace.pimd.config import array_digest

    atoms, opts = _case(False)
    opts.update(steps=10, run_dir=tmp_path)
    model = HarmonicTrap(1.)
    pimd_splitting(atoms, model, **opts)
    directory = tmp_path / "checkpoints"
    arrays, meta = checkpoint.load(checkpoint.latest(directory))
    arrays["q"] = arrays["q"].reshape(-1)
    meta["state_digest"] = array_digest(*(arrays[k] for k in sorted(arrays)))
    checkpoint.save(directory, 10, arrays, meta)
    with pytest.raises(ValueError, match="invalid q"):
        pimd_splitting(atoms, model, **opts)


def test_ammonia_resume_only_runs_rings(tmp_path, monkeypatch, capsys):
    from examples.pimd import ammonia_inversion as example

    argv = ["--model", "test.tmace", "--rings-only", "--run-dir", str(tmp_path),
            "--beads", "3", "--points", "2", "--replicas", "2", "--discard", "1", "--checkpoint-interval", "4"]
    with pytest.raises(SystemExit, match="2"):
        example.main(argv + ["--save-path", "unused.npy"])
    with pytest.raises(SystemExit, match="2"):
        example.main(["--model", "test.tmace", "--checkpoint-interval", "3"])
    model = HarmonicTrap(.5)
    monkeypatch.setattr(example.turbomace, "load", lambda *a, **k: model)
    monkeypatch.setattr(example, "wells", lambda m: (molecule("NH3"), None))
    monkeypatch.setattr(example, "instanton_splitting", lambda *a, **k: pytest.fail("unexpected instanton"))
    example.main(argv + ["--steps", "8"])
    assert model.calls == 9
    example.main(argv + ["--steps", "15"])
    assert model.calls == 16
    assert capsys.readouterr().out.count("minimum acceptance") == 2
