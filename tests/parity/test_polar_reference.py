"""The fp64 reference must not borrow the caller's default precision for exported coefficients."""

import numpy as np

from support.synthetic_polar import make_synthetic_polar_program, synthetic_polar_structures


def test_polar_reference_default_dtype():
    import torch
    from turbomace.reference.executor import compute_atoms

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        program = make_synthetic_polar_program(steps=1)
        assert torch.get_default_dtype() == torch.float32
        # Open, slab and fully periodic branches. Use the same applied field twice.
        atoms = synthetic_polar_structures()
        atoms[0].set_cell(np.eye(3) * 10.0)  # finite strain normalization even without PBC
        atoms[-1] = atoms[-1][:4]
        fields = [at.info["external_field"] for at in atoms]
        torch.set_default_dtype(torch.float64)
        ref = compute_atoms(program, atoms, external_field=fields)
        torch.set_default_dtype(torch.float32)
        actual = compute_atoms(program, atoms, external_field=fields)
        assert torch.get_default_dtype() == torch.float32
        for key in ("energy", "forces", "stress"):
            assert actual[key].dtype == np.float64
            assert np.isfinite(actual[key]).all()
            # Autograd may sum contributions in a different order between calls.
            np.testing.assert_allclose(actual[key], ref[key], atol=1e-13, rtol=1e-13, err_msg=key)
    finally:
        torch.set_default_dtype(previous)
