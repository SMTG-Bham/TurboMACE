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

## OPES

Use `OPES(Distance(0,1), sigma=0.2, temperature=300, biasfactor=10, barrier=0.5,
pace=100, kernels="KERNELS")`. Set explore=True for Explore, compression to a
positive scaled distance for recursive moment merging, adaptive to a positive
observation stride for online bandwidths, and minimum to the width floor.
Use fixed=True to disable sample-size shrinking. The implementation retains
retired versions for rollback, so capacity counts deposits before compression.
Normalisation adds pairs incrementally without compression and uses a full pair sum after compression. Start with a small capacity for short runs.

On NVIDIA Ampere or newer with Triton installed, compressed OPES uses
device-side recursive merging and a parallel pair sum for up to four
CVs and 16,384 records. Other configurations use the PyTorch implementation.
Larger capacities reserve more storage and increase per-step work. See
the [A100 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/native-sampling.md) for
timings and replay conditions.

## Reproducible restarts

For bitwise continuation with Langevin dynamics use `noise="hash"` and
`skin=0.0` throughout the run. Set `TM_DETERMINISTIC=1` before starting
CUDA runs. Rebuilding a cached neighbour list at a restart can change
floating-point summation order. Keep the returned ASE momenta unchanged
to reuse the exact endpoint velocities saved with the bias.

Continue with the same timestep. At a run boundary, the driver checks deposition
times, allowing one simultaneous contribution per walker in a shared history.
New state dictionaries store a second energy evaluated **after** the last
deposition. On continuation the driver checks this energy at the supplied
positions, while retaining the kick from before deposition for grid and OPES
biases. Expanded ensembles check the updated ladder at the saved thermodynamic
inputs because a barostat may have moved the cell since the last force call.
Older state dictionaries still load without the new energy check.

## Sharing a bias

Set `walkers=["a","b","a"]` to share deposits between structures 0 and 2.
Supply one COLVAR path per structure and one HILLS or KERNELS path per group
in first occurrence order. Reserve capacity for all walkers' deposits.
Each group runs in one batch on one device, even above max_systems. Each
member stores a copy, so losing a walker preserves prior deposits. A rejected
step rolls back the group's counters before the survivors repeat it.
The MD driver rejects runs requiring multiple element partitions.
