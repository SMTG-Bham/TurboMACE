"""PIMD logs already contain bath heat. A ring's Hamiltonian is sampled at P kT."""

import numpy as np
import pytest

from turbomace import units
from turbomace.pimd import LOG_DTYPE, timestep_error


def test_ring_work_scale_and_short_last_interval():
    log = np.zeros(200, dtype=LOG_DTYPE)
    log["step"] = 5 * np.arange(len(log))
    log["step"][-1] -= 3
    log["time"] = 0.2 * log["step"]
    log["conserved"] = np.random.default_rng(1).standard_normal(len(log))
    log["potential"] = np.sin(log["time"])
    log["potential"][-1] = 1e6
    x = log["potential"][4:-1]
    w = (log["conserved"][4:-1] - log["conserved"][:-5]) / (4 * units.kB * 250.)
    kwargs = dict(temperature=250., window=3.5, blocks=5)
    out = timestep_error(log, beads=4, **kwargs)["potential"]
    assert out.window == pytest.approx(4.)
    assert out.mean == pytest.approx(x.mean())
    assert out.shift == pytest.approx(np.cov(x, w, ddof=0)[0, 1])
    assert out.error == pytest.approx(np.std(x.reshape(5, -1).mean(1), ddof=1) / np.sqrt(5))
    products = (x - x.mean()) * (w - w.mean())
    assert out.shift_error == pytest.approx(np.std(products.reshape(5, -1).mean(1), ddof=1) / np.sqrt(5))
    observable = np.stack([log["potential"], -log["potential"]], axis=1)
    vector = timestep_error(log, beads=4, observables={"distances": observable}, **kwargs)["distances"]
    np.testing.assert_allclose(vector.shift, [out.shift, -out.shift])
    with pytest.raises(ValueError, match="beads"):
        timestep_error(log, **kwargs)
    with pytest.raises(ValueError, match="temperature"):
        timestep_error(log, beads=4, window=3.)
    with pytest.raises(ValueError, match="times"):
        timestep_error(log, timestep=1., beads=4, **kwargs)
