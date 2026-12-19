# Native sampling

Pass `bias=Metadynamics(Distance(0, 1), sigma=0.2, height=0.01, temperature=300,
biasfactor=5, pace=100, hills="HILLS", colvar="COLVAR")` to MD.run. Import
the bias from turbomace.md. Use eV, Å, fs and kelvin. For multiple dimensions
pass lists of CVs and widths. The [grid](hill-grid.md) and direct sum use stretched Gaussians truncated at half the squared
standardised distance of 6.25. HILLS contains free energy scaled heights.
Supply equally weighted quadrature points with grid to compute c(t) and rbias.
This quadrature costs points times capacity per step. Omit it for direct dynamics.

Set capacity to at least floor(final_step / pace). Reuse the bias or transfer
its state_dict with load_state_dict when continuing with first_step and the
same structure order. History files are rewritten in full at completion.
COLVAR contains the current run segment. Exchange and MC moves are unsupported.

For bitwise continuation with Langevin dynamics use `noise="hash"` and
`skin=0.0` throughout the run. Set `TM_DETERMINISTIC=1` before starting
CUDA runs. Rebuilding a cached neighbour list at a restart can change
floating-point summation order. Keep the returned ASE momenta unchanged
to reuse the exact endpoint velocities saved with the bias.
