"""Exercise the fitted-rank sweep without downloading the trained checkpoints."""

import numpy as np

from bench import committee_trained_mean as study
from support.helpers import make_model
from turbomace import Committee, load
from turbomace.export.mace_export import export_model


def test_fitted_readout_sweep(tmp_path):
    base, teacher = [export_model(make_model(zs=(14, 29), seed=i)) for i in (791, 792)]
    path = str(tmp_path / "base.tmace")
    base.save(path)
    np.savez(tmp_path / "fits.npz", **study.fit(base, teacher))
    for width in range(1, 5):
        programs = study.inputs(tmp_path, path, width)
        models = [load(p, radial="exact") for p in programs]
        candidate = Committee(models, affine=True)
        if width == 4:
            assert candidate._basis is None
        elif width == 1:
            assert len(candidate._basis[0]) == 2
        frames = study.structures(791)
        ref = Committee(models).compute(frames, node_energy=True)
        actual = candidate.compute(frames, node_energy=True)
        assert actual.keys() == ref.keys()
        study.compare(ref, actual, ref)
