"""Collectives for the CPU Fukui update in a domain decomposition."""
import numpy as np
import pytest

from support.synthetic_polar import make_synthetic_polar_program, synthetic_polar_structures
from turbomace import load


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_fukui_totals_share_one_collective_per_direction(precision):
    """A rank owning the whole cell needs no data from its peers. Record the sizes of its reductions.

    The synthetic crystal has hundreds of reciprocal components. Only the three charge updates have
    reductions this small. Each sums two quantities for each spin channel in the forward and reverse
    passes. Packing the columns must leave the bits of every output unchanged.
    """
    program = make_synthetic_polar_program(steps=2)
    plain = load(program, device="cpu", radial="exact", precision=precision)
    domain = load(program, device="cpu", radial="exact", precision=precision)
    crystal = synthetic_polar_structures()[-1]
    crystal.info["external_field"] = [0., 0., 0.]
    other = crystal.copy()
    other.rattle(0.02, seed=5)
    other.info.update(total_charge=-1., total_spin=2.)
    rows = np.empty(0, dtype=np.int32)
    sizes = []
    domain.engine.set_halo([0, 0], rows, [0, 0], rows, 0, lambda *args: None)
    domain.engine.set_halo_allreduce(lambda ptr, n: sizes.append(n), True)
    try:
        for batch in ([crystal], [crystal, other]):
            sizes.clear()
            result = domain.compute(batch)
            reference = plain.compute(batch)
            assert result.keys() == reference.keys()
            for name in result:
                assert result[name].tobytes() == reference[name].tobytes(), name
            width = 4 * len(batch)
            assert [n for n in sizes if n <= width] == [width] * 6
    finally:
        domain.engine.clear_halo()


def test_zero_fukui_sum_in_one_spin_channel():
    """One channel uses the unit denominator fallback while the other still normalizes."""
    from turbomace.reference.executor import compute_atoms

    program = make_synthetic_polar_program(steps=1)
    source = next(op for op in program.ops if op.output == "fukui_src")
    # Zero the weights and bias of just the first output of the initial Fukui map.
    for key in source.params.values():
        program.tensors[key][..., 0] = 0.
    crystal = synthetic_polar_structures()[-1][:8]
    crystal.info.clear()
    expected = compute_atoms(program, [crystal])
    actual = load(program, device="cpu", radial="exact", precision="fp64").compute([crystal])
    for name in ("energy", "forces", "stress"):
        assert np.isfinite(actual[name]).all()
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-9, atol=1e-10, err_msg=name)
