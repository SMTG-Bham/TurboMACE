# Changelog

Finished work, newest first. Open work is in `TODO.md`; design notes are in `CLAUDE.md`.
Dates are 2026. Measurements quoted here are from the issue's own runs; the detailed
notes up to early November are in `archive/PERF_NOTES-2026-10.md`.

## Unreleased

### Path-integral MD: Cayley-modified free ring-polymer step (#139, part)

- **`pimd(free_ring="cayley")`** (also through `rpmd`, `rpmd_rate`, `isotope_free_energy` and `umbrella`) replaces
  the exact rotation of each internal mode by its Cayley transform (Korol, Bou-Rabee and Miller 2019). For a
  harmonic mode that is the exact rotation of the same oscillator by `2 atan(omega_k dt/2)` instead of
  `omega_k dt`, so each mode keeps its energy, the conserved quantity is unchanged and the PILE O step needs no
  change. The configuration records the step, and a restart refuses the other one. The default stays `"exact"`.
- **Measured on water** (MACE-OFF23 small, P = 32, 300 K, A100; `docs/accuracy.md`): with PILE the exact step
  diverges at 1.25 fs and at constant `H_P` at 1.0 fs, while the Cayley step stays stable. Its `K_cv` bias is
  smaller at every timestep (at 1.0 fs, +8.5% against the exact step's +12.3%, relative to 0.25 fs).
- **Left (#139):** at those timesteps the remaining bias comes from the physical O-H stretch, so the issue's
  "static averages match small-timestep runs" is not met. Also left: the BCOCB ordering and RPMD correlation
  functions for water with the Cayley step.

### Path-integral MD: restartable stage 4 drivers (#144)

- **`isotope_free_energy`, `rpmd` and `rpmd_rate` take `run_dir`:** every stage checkpoints in its own
  subdirectory (`sampling`; `equilibration`, `dynamics`; `profile`, `surface`, `shooting`). Called again, a driver
  restores finished stages and resumes the unfinished one. `run_dir/driver.json` refuses other arguments, except
  the analysis-only `discard`, `max_lag` and `select`. Tests crash each driver in every stage (a model that raises
  after N force calls) and get the uninterrupted result bit for bit.
- **`pimd(freeze_centroid=..., checkpoint_dir=...)`** is allowed. The configuration records digests of the masks
  and of `initial_beads`, so a restart refuses other ones.
- **Fix:** a run that died before its first checkpoint left `log.csv` rows (and, since #102, frames) that the
  fresh restart appended to. A fresh start in a checkpoint directory now clears them.

### Path-integral MD: frames on disk across restarts, a callback, replica averages (#102)

- **Frames on disk:** with `checkpoint_dir` and `trajectory_interval`, every walker's frames go to raw files under
  `walker_<id>/trajectory/` (positions, `rgyr`, `kinetic_cv_atoms`, `centroid_momenta`, `centroid_forces`,
  steps) instead of host memory. The checkpoint records their sizes, and a restart cuts them back, as for
  `log.csv`. `PIMDResult`'s per-frame arrays then cover the whole run across restarts (they held only the last
  call's frames), read from disk at the end. `read_trajectory(checkpoint_dir, structure_id)` reads them, and with
  `mmap=True` maps them without loading.
  `beads_in_trajectory` is now a field a restart must keep.
- **`pimd(callback=)`** is called with a `PIMDFrame` (step, input indices, structure ids, log rows, centroids) at
  every log step, as `md`'s callback. It adds no host sync; on CUDA a speculative chunk's frames arrive when it is
  verified.
- **`replica_mean(results, field, discard)`** combines a log field over replica walkers, adding their
  correlation-aware errors in quadrature. The examples use it.
- **Guide:** the options table lists `beads_in_trajectory`, `callback` and `return_stats`.
- **Tested:** a checkpointed run interrupted at step 25 returns the uninterrupted run's frames bit for bit, the
  callback cadence and rows match the log, and on an A100 the chunked CUDA path gives the same callback steps and
  on-disk frames.

### Path-integral MD: umbrella runs resume and analyse from the run directory (#99)

- **`windows.json` stores the template**, so `UmbrellaWindows.load(run_dir)` returns windows that `umbrella` can
  resume. Before, `write()` failed on the missing template. The example resumes this way.
- **The run is recorded:** the first `umbrella` call writes the temperature, beads, timestep and checkpoint
  directory into `windows.json`, and a later call with other values raises. `umbrella_pmf(windows,
  temperature=None)` uses the recorded temperature and refuses a different one, which used to rescale the
  profile silently.
- **`umbrella_pmf(..., decorrelate=)`** is passed to `free_energy_profile`.

### Path-integral MD: restarts after a failed walker (#96)

- **Per-walker biases after a failure:** a restart told the bias only the surviving walkers, so per-walker data
  were matched by position. A `DistanceRestraint` with one `at` per walker raised `ValueError`, and `PlumedBias`
  raised `IndexError`. Biases now get an `alive` mask over the call's walkers on `setup` and `restore`, so every
  survivor keeps its own value or input.
- **Reusable `PlumedBias`:** `drop` changed the caller's `inputs` and `logs`, so a `PlumedBias` could not drive
  another call after a walker failed. It now keeps per-run copies.
- **Failed walkers across restarts:** the checkpoint stores a failed walker's last bead positions and momenta. After
  a restart its `beads` and `bead_momenta` are the failure state, not the input positions and zeros. Its `atoms`
  carry the masses used, with or without a restart.

### Path-integral MD: argument checks (#98)

- **`masses`:** one array is accepted for a single `ase.Atoms`. A wrong number of arrays raises a `ValueError`
  naming the expected count (it was an `IndexError`, or extra entries were ignored). An unknown dict key raises a
  `ValueError` naming the valid keys (it was a `KeyError` for `"D"`). An element that no structure contains raises
  too, since a typo would silently keep the light isotope. `isotope_free_energy` checks its dicts the same way.
- **`pimd`:** `temperature` must be one value or one per structure, as in `md`. `max_atoms` must be a positive
  integer or `None` (the md/relax contract). `checkpoint_interval` and `keep` need `checkpoint_dir`. A checkpoint
  beyond `steps` raises, instead of returning more steps than asked. `beads_in_trajectory` and `return_stats` must
  be booleans. The docstring has a Raises section, like `md`'s.
- **`DistanceRestraint`** takes integer atom indices only (`1.5` was truncated), and positive, finite `at`.
- **`UmbrellaWindows`** needs a positive integer `stride` and finite centres. `write()` checks that `cv` is one of
  the `ARG` of the template's `PRINT` to `{DIR}/COLVAR`, instead of failing in `umbrella_pmf` after the run.

### Path-integral MD: ASE constraints and input momenta (#97)

- **Constraints:** `pimd` raises `NotImplementedError` for a structure with ASE constraints, naming the structure
  and the constraint classes and pointing to `atoms.set_constraint()`. It used to ignore them, so a `FixAtoms`
  atom moved.
- **Momenta:** input momenta are still ignored, because classical momenta do not determine the internal modes.
  `pimd` now says so with one `TurboMACEWarning` when any structure carries non-zero momenta. The docstring and the
  guide state the behaviour.

### Path-integral MD: the top-level namespace is the user API (#101)

- **`turbomace.pimd.__all__`** keeps 24 names: the drivers (`pimd`, `umbrella`, `isotope_free_energy`, `rpmd`,
  `rpmd_rate`), their results, `PILE`, the biases, `UmbrellaWindows`, the PMF and log readers, and the statistics
  helpers. `subsample` joins its siblings `mean_and_error` and `statistical_inefficiency`.
- **Building blocks** stay importable from their submodules only: `state` (`RingPolymerState`, `resolve_masses`),
  `forces`, `normal_modes`, `thermostats` (`thermostat_from_dict`), `config` (`PIMDConfig`), `checkpoint`
  (`latest`, which was also exported as `latest_checkpoint`), `analysis` (`mbar`, `wham`, `overlap_matrix`,
  `harmonic_bias`), `umbrella` (`PROTON_TRANSFER_TEMPLATE`), `estimators` (`FIELDS`, the same as
  `LOG_DTYPE.names[2:]`), `isotopes` (`mass_path`) and `rpmd` (`autocorrelation`). The reference page lists them
  in a separate "Building blocks" section. No shims, since `pimd` is unmerged.

### Path-integral MD: distinct default PLUMED logs (#100)

- **`PlumedBias` default logs:** each input's log is its own path with the suffix `.log` (`w0.dat` gives `w0.log`;
  an input ending in `.log` gets `.log` appended). Inputs in one directory no longer collide on `plumed.log`, which
  `pimd` refused. `plumed.dat` still gives `plumed.log`, so umbrella windows keep their file names.

### Path-integral MD: conventions aligned with `turbomace.md` (#95)

The `pimd` branch is not merged, so these renames have no deprecation shims. The guide's new "Conventions"
section records the decisions.

- **Ids:** `pimd(walker_ids=)` is now `structure_ids=`, as in `md` and `MultiGPU.md`. The configuration record's
  `walker_ids` is `structure_ids`, and `read_log(checkpoint_dir, structure_id)` follows.
- **Method selection:** `pimd` keeps `thermostat=PILE(...)|None`, and `rpmd` keeps `method="rpmd"|"trpmd"`. PILE
  acts on normal modes, so it does not join `md`'s component registry. The unused `PIMDConfig.method` field is
  removed.
- **Results:** `PIMDResult.energy` holds the final potential estimator (eV, NaN if failed), like `MDResult.energy`.
  `trajectory`, `trajectory_steps` and the per-frame arrays are `None` without frames, not empty arrays. A failed
  walker's `atoms` is its input geometry, while `beads` keeps the failure positions. `atoms.calc` stays `None`,
  because the model is never evaluated at the centroid.
- **`discard` is a time in fs everywhere:** `PIMDResult.mean(name, discard)` (it was log rows),
  `isotope_free_energy` (default 1000 fs, was 2000 steps) and `rpmd_rate` (default 250 fs, was 1000 steps), as
  `umbrella_pmf` already was. `mean_and_error(x, skip)` counts samples under its own name.
- **`analysis.wham(x_k, bias, temperature, bins)`** takes a temperature in K, as `free_energy_profile` does (it took
  `kT` in eV).
- **`log_interval` must be at least 1**, as in `md` (0 meant "never log"). `rpmd` and `rpmd_rate` log only the
  first and last steps of their stages.
- **Seeds:** the later stages of `rpmd` and `rpmd_rate` take seeds hashed from `seed` (`noise.stage_seed`), not
  `seed + 1` and `seed + 2`, so calls with neighbouring seeds share no noise.

### Path-integral MD: RPMD rates for bound reactants (#66, part)

- **`rpmd_rate(..., reactant="bound")`:** the constrained runs cover a uniform grid from inside the reactant's wall
  to the dividing surface. The centroid free-energy profile is their cumulative trapezoid integral (`RPMDRate.profile`),
  and `k_QTST = (2 pi beta m)^(-1/2) / int exp(-beta (F - F_b)) dx` (1/fs), with errors propagated through the
  integral.
- **Tested** on a double well `V0 ((x/b)^2 - 1)^2`:
  - One bead reproduces the classical profile and TST rate (to the grid's trapezoid error).
  - With P = 32 at 300 K the centroid barrier drops from 0.25 to 0.17 eV and the rate rises about 15-fold (slow test).

### Path-integral MD: RPMD rate constants (#66, part)

- **`turbomace.pimd.rpmd_rate`:** Bennett-Chandler RPMD rates along one Cartesian component of one atom's centroid.
  - `k_QTST` comes from the centroid free-energy profile, integrating the mean centroid force with the coordinate
    frozen over Gauss-Legendre nodes. It assumes a reactant unbound along the coordinate.
  - The transmission coefficient comes from RPMD shooting trajectories released from the constrained dividing
    surface.
  - Returns `RPMDRate`.
- **`pimd(..., freeze_centroid=...)`:** keeps selected centroid coordinates fixed by removing their centroid
  momentum after every kick and thermostat step, so the internal modes and the other coordinates sample the
  constrained ensemble. Not combined with checkpoints yet.
- **`PIMDResult.centroid_forces`:** bead-averaged potential forces at the trajectory frames.
- **Tested on the symmetric Eckart barrier** (H, V0 = 0.425 eV, a = 0.388 A, crossover 283 K), against the exact
  quantum rate from the analytic transmission probability:
  - One bead reproduces classical TST.
  - RPMD/exact is 0.97 at 600 K (P = 16) and 0.77 at 200 K (P = 48), where the exact rate is 113 times the
    classical one.
  - In a harmonic trap, frozen coordinates stay fixed to 1e-12 with the exact mean force.
- **Docs:** restores the guide's "Checkpoints and restarts" heading, which the RPMD section had replaced.
- **Left (#66):** bound reactants (the reactant partition function from the profile over the well), general
  collective-variable dividing surfaces, and ring-polymer instantons.

### Path-integral MD: RPMD and TRPMD (#63)

- **`turbomace.pimd.rpmd`:** Kubo-transformed centroid position and velocity autocorrelations from RPMD (constant
  `H_P`) or TRPMD (`PILE(tau=None, pile_lambda=0.5)`). Two batched `pimd` calls: thermostatted equilibration of
  every trajectory's walker from free ring-polymer paths, then the dynamics from those paths with momenta drawn
  fresh at `P T` with the physical masses. Each trajectory averages over its time origins; the errors are standard
  errors over trajectories. Returns `RPMDCorrelation`.
- **`pimd(..., initial_beads=...)`:** start every walker from given bead paths with fresh momenta.
- **`PIMDResult.centroid_momenta`:** centroid momenta `(frames, N, 3)` at the trajectory frames.
- **`autocorrelation`:** the time-origin averaged autocorrelation (FFT).
- **Tested:**
  - In a harmonic trap, RPMD follows the exact `cos(omega t)` correlations within four standard errors at every
    lag, and TRPMD gives the same centroid trajectories.
  - For the quartic oscillator of Craig and Manolopoulos (2004) at `beta = 1` and 8, against an exact DVR Kubo
    correlation: exact at `t = 0`, within 5% of `C(0)` up to `t = 1.5`, and damped at long times at `beta = 1`.
- **Docs:** the FAQ now points to `rpmd` for quantum dynamics.

### Path-integral MD: isotope free energies by mass thermodynamic integration (#64)

- **`turbomace.pimd.isotope_free_energy`:** integrates `dF/dm_i = -<K_i>/m_i` (Ceriotti and Markland 2013) from the
  initial to the target masses with Gauss-Legendre quadrature. The path is linear in `m^(-1/2)`, which makes the
  integrand `2 <K_i> sqrt(m_i) (m1_i^(-1/2) - m0_i^(-1/2))` nearly constant. Every (point, replica) is a walker of
  one batched `pimd` call.
- **`IsotopeTI`:** `delta_f` and its standard error, the exact classical term `delta_f_classical`,
  `quantum_excess`, and the integrand per node with errors. The target is the substitution free energy of one system;
  exchange and fractionation are differences of two substitutions (documented in the guide).
- **`mass_path`:** the masses along the path.
- **Tested against the exact harmonic result:**
  - The finite-P formula is classical at P = 1, converges to the quantum limit and has the derivative `-<K>/m`.
  - The quadrature errors are 6e-5 with 2 points and 5e-7 with 3.
  - Sampled H -> D at P = 8 and 16 matches within 4 standard errors (about 0.1% here); P = 1 is exactly classical.
- **Rejected:** a bias and a checkpoint directory.

### Path-integral MD: per-atom centroid-virial kinetic energy (#64)

- **`PIMDResult.kinetic_cv_atoms`:** the centroid-virial kinetic energy of every atom `(frames, N)` (eV) at the
  trajectory frames, from the potential's own forces. Each frame's atoms sum to the log's `kinetic_cv` at that step
  (`kinetic_cv` is now computed as that sum). It is the integrand of isotope free energies by mass thermodynamic
  integration, `dF/dm_i = -<K_i>/m_i`, and tells isotopes in one walker apart.
- **`turbomace.pimd.estimators.kinetic_cv_atoms`:** the per-atom estimator on the device.
- **Tested:** H and D alternating in the same walkers of a harmonic trap (P = 8) each match the exact finite-P kinetic
  energy of their mass within 2.5%.

### Path-integral MD: umbrella analysis no longer fails on a singular matrix (#61)

- **The bug:** `mbar` solved its Newton step with a plain linear solve, so `umbrella_pmf` and
  `free_energy_profile` stopped with numpy's `LinAlgError: Singular matrix` when the windows' samples left the
  Hessian singular. Short runs did this (`examples/pimd/umbrella_restart.py --synthetic --steps 40`).
- **The fix:** the step now falls back to least squares.
- **New errors:** `free_energy_profile` raises `ValueError` naming the windows when they fall into groups with no
  overlap, whose relative free energies are then undetermined, or when a window has no samples left after the
  equilibration is discarded. Tested with two groups of windows far apart and with an empty window.

### Path-integral MD: untested paths, memory report, docs (#58, #59, #60, #61, #67)

- **Run configuration:** it records PLUMED's Python binding version beside the kernel version
  (`PlumedBias.describe()`), as the plan asks.
- **Newly tested paths:**
  - Dispersion-corrected models (D3, and D4 with a charged walker): batched beads match each bead evaluated alone,
    so every bead system gets its walker's cell, periodicity and total charge.
  - `DistanceRestraint(pbc=True)` in a triclinic cell, against a search over neighbouring images, with
    finite-difference forces and strain derivative.
  - `PILE(tau=None)`: centroid momenta stay put to 1e-11, and internal modes reach `3 P kB T/2` per atom.
  - A CUDA out-of-memory error in the middle of a PLUMED-biased run is retried before PLUMED sees the step: one
    update per step, and the trajectory and COLVAR of a run without the error.
- **`bench/pimd.py` memory:** it reports the CUDA engine's buffers (`engine_device_bytes`, from `memory_report()`)
  and the device-wide change since before the model was loaded, besides torch's allocator peak, which misses the
  engine. MACE-OFF23 small fp32, 64 waters x 32 beads: engine 264 MiB, torch 61 MiB, device 664 MiB.
- **Docs:** the guide says Metal is not supported and dispersion-corrected models are. The examples README links
  the guide with a Markdown link instead of a Sphinx role, which GitHub does not render.

### Path-integral MD: CUDA-graph half steps, speculative chunks, one PLUMED transfer per step (#67)

MACE-OFF23 small fp32 water on an RTX 4080 SUPER, best of three 200-step runs. Before: the previous commit with a
0.5 A skin; after: these changes with the new 1.0 A default. ms per step:

| Case | Before | After | Host syncs per step |
| --- | --- | --- | --- |
| 32 molecules x 8 beads | 2.19 | 1.52 (1.44x) | 2 -> 0.56 |
| 32 x 32 | 5.48 | 4.19 (1.31x) | 2 -> 0.76 |
| 64 x 8 | 2.83 | 1.97 (1.44x) | 2 -> 0.50 |
| 64 x 32 | 7.67 | 5.66 (1.35x; classical MD on the same atoms 6.41) | 2 -> 0.72 |
| 32 x 8, PLUMED restraint | 2.90 | 1.52 (1.91x) | 3 -> 1.17 |
| 32 x 32, PLUMED restraint | 6.10 | 3.98 (1.53x) | 3 -> 1.25 |

- **CUDA graphs.** The half steps before and after the force call (O B A, then B O; about 200 kernel launches per
  step) are captured once as two CUDA graphs and replayed (`_StepGraphs`; `TM_PIMD_GRAPH=0` for A/B).
  - The graphs work in place on the run's persistent tensors, including the force adapter's output buffers, which
    every call now writes into.
  - The thermostat's noise tag is computed on the device from a step counter (`noise.counter_tag`), with the same
    bits as the host computation.
- **Speculative chunks** (`TM_PIMD_SYNC`, default 16 on CUDA, 1 on the CPU) for runs without a host-side bias.
  - Each step's skin bound and a non-finite probe stay on the device and are read once per chunk. Logs and frames
    are kept as device tensors until then.
  - A chunk keeps one copy of its starting state instead of copies per step. If step j needed a rebuild or met a
    non-finite value, the run goes back to the start, retakes steps 1..j-1 (the same numbers: counter-based
    noise, the same list, a deterministic engine) and runs step j with its checks.
  - Chunks end on checkpoint steps, and their length is planned from the skin margin and the bound's growth.
  - `DistanceRestraint` runs inside chunks (`CentroidBias.on_device`).
- **PLUMED, one transfer per step.** The centroids, the non-finite probe and (when the bound's growth predicts no
  rebuild) the skin bound reach the host in a single copy. A list found stale re-evaluates the model at the same
  positions before PLUMED runs. Biases take `evaluate(..., centroids=)` for the host copy.
- **No per-step snapshots.** A walker that fails now keeps the positions at which the model returned the
  non-finite value, instead of a copy of the state before the step.
- **Default skin 1.0 A** (was 0.5). Bead momenta have variance `m P kB T`, so beads move about `sqrt(P)` times
  faster than atoms. A 0.5 A skin rebuilt the list every 4-6 steps; 1.0 A rebuilds every 10-15. It was 3-14% faster
  in every case measured, and equal at 128 molecules x 32 beads.
- **`PIMDStats`:** new `host_syncs`, `chunks`, `replays` and `replayed_steps` fields.
- **`bench/pimd.py`:** it times the best of `--repeat` runs without `return_stats`. Before, its wall time included
  the per-stage syncs of `return_stats`. Its stage-time run now passes the bias, and it takes `--skin`.
- **Tests:** chunked and single-step runs agree bit for bit on the CPU (LJ crystal with many rebuilds and
  replays, device restraint, a walker failing mid-chunk at a geometry, chunked checkpoint restart), and on CUDA
  with graphs and chunks against neither. A CUDA PLUMED run follows the device restraint through rebuilds, using
  about one transfer per step at a 1.0 A skin.

### Path-integral MD: one force call per step by default, faster noise, CUDA tests (#59, part of #67)

- **One force call by default.** `pimd` and `BeadForces` now evaluate every bead of every walker in a single
  engine call unless `max_atoms` is given. The engine owns its graph and tiles large calls itself, and a CUDA
  out-of-memory error still halves the microbatch. Before, the conservative device budget of `turbomace.md`
  split 6144 bead atoms into three microbatches with explicit edges.
- **Faster noise:** the counter-based draws hash the keys once per run and compute the six uniforms of a key as
  one tensor. A draw is about 20 kernels instead of about 110, 0.11 ms instead of 0.51 ms on the RTX 4080 SUPER,
  and gives the same numbers.
- **Thermostat heat** is accumulated per atom and reduced per walker only when logged, with both parts
  checkpointed, so restarts stay bit for bit.
- **Speed:** MACE-OFF23 small fp32 water, RTX 4080 SUPER, ms per step before -> after:

  | Case | Before | After |
  | --- | --- | --- |
  | 64 molecules x 32 beads | 12.02 | 6.59 (equal to classical MD of 32 replicas, 6.57) |
  | 32 x 32 | 8.13 | 4.99 |
  | 32 x 8 | 3.20 | 2.27 |

  The fixed ring-polymer cost per step fell from 1.58 to 0.55 ms. `bench/pimd.py` times it.
- **Fixes:** isolated walkers with a zero ASE cell no longer fail when the model inputs are wrapped (cell
  inversion is skipped for them). A restart with `DistanceRestraint` now sets the restraint up again.
- **CUDA tests:** CPU and fp64 CUDA runs agree step by step (crystal and molecule, P = 4, with a restraint), a
  CUDA restart continues the run, and fp32 stays within 1e-4 A of fp64.

### Path-integral MD: restricted well-tempered metadynamics with coordinated restart (#62, part of #47)

- **METAD subset:** `PlumedBias` accepts `METAD` with a fixed `SIGMA`, `HEIGHT`, `PACE` and `BIASFACTOR` (> 1),
  an absolute per-walker `FILE`, and `TEMP` only if it equals the physical temperature.
  - Rejected: `ADAPTIVE`, grids, multiple or shared walkers, `ACCELERATION`, `CALC_WORK`, `CALC_RCT`, `INTERVAL`,
    `TAU` and any other keyword.
  - The run configuration records whether a METAD history is present.
- **Coordinated checkpoints:** every checkpoint stores a snapshot of each HILLS file (flushed by `doCheckPoint`)
  beside the atomic state. A restart replaces the live HILLS with it, so newer live history is never combined
  with an older checkpoint. A non-propagating bootstrap update at the checkpoint step must not change the
  HILLS file, which PLUMED 2.10.2's first-update rule guarantees; otherwise the run raises.
- **Validation:**
  - A fresh run deposits at steps `PACE, 2 PACE, ...` (none at step 0), with first height
    `HEIGHT gamma/(gamma - 1)`.
  - Checkpoints just before, on and after a deposition step (PACE = 3), and at PACE = 1, restart to the
    uninterrupted run's hill times and counts exactly. Centres, heights, biases and trajectories agree to 1e-12,
    because PLUMED re-reads the hills from text.
  - Resuming an older checkpoint after the run went on deposits the same hills as the uninterrupted run.
  - Well-tempered metadynamics widens the sampled centroid distance in a trap.

### Path-integral MD: batched umbrella windows and the centroid PMF (#61, part of #47)

- **`UmbrellaWindows`:** writes one PLUMED input per window from a template (`{AT}`, `{KAPPA}`, `{DIR}`,
  `{STRIDE}`), with absolute per-window paths. It refuses to overwrite other windows in the same `run_dir`.
  `UmbrellaWindows.proton_transfer` builds the `d(D-H) - d(A-H)` coordinate.
- **`umbrella`:** runs every window as a walker of one batched `pimd` call, with checkpoints; calling it again
  resumes.
- **`umbrella_pmf` and `free_energy_profile`:**
  - methods: MBAR (Shirts and Chodera 2008; Newton's method on the convex objective, equal to pymbar 4.0.3 to
    1e-6) or histogram WHAM (Kumar et al. 1992);
  - each window's series is thinned by its statistical inefficiency, and errors are a bootstrap over the thinned
    samples;
  - the MBAR overlap matrix is returned;
  - the result is labelled a centroid PMF.
- **Validation:** an analytic double well (17 windows) is recovered to 0.01 eV with covering errors. A toy
  donor-H-acceptor run with PLUMED, interrupted and resumed, gives the expected harmonic profile.
- **Examples** (`examples/pimd/`):
  - `classical_vs_pimd.py`: water with MACE-OFF23 small, P = 32. K_cv is 0.350 eV against the classical 0.116, and
    the H radius of gyration is 0.17 A.
  - `isotope_substitution.py`: D2O gives K_cv 0.280 eV.
  - `umbrella_restart.py`: malonaldehyde proton transfer, 13 windows x 16 beads on one RTX 4080 SUPER, 3000 steps
    in 39 s including the restart. The centroid barrier is 0.12 +- 0.01 eV.

### Path-integral MD: PLUMED and other biases on the centroid (#60, part of #47)

- **`pimd(..., bias=...)`:** the bias enters as `H_P + P B(centroid)`. The full centroid force goes to every bead
  (not divided by P). The physical `B` and `P B` are logged separately, and the configuration records the bias.
  `DistanceRestraint` is a device-side harmonic restraint on one centroid distance, with one centre per walker
  for umbrella windows.
- **`PlumedBias`:** one PLUMED context per walker, with persistent float64 host buffers. Units go through
  `setMD*Units` (Å, eV, fs, amu), using PLUMED's own eV (96.48530749925792 kJ/mol) so that eV in an input is eV
  here. PLUMED gets the physical `kB T`.
- **Input subset:** a whitelist parser (comments, `...` blocks, labels, `ENDPLUMED`) accepts `UNITS`, `DISTANCE`,
  `COMBINE`, `RESTRAINT` and `PRINT`. Every other action or keyword raises, every `FILE` must be absolute, and no
  file may be shared between walkers. `isEnergyNeeded` is checked.
- **Lifecycle:** `performCalcNoUpdate` once per step after the model's forces; one `update` after the step is
  complete; `doCheckPoint` on checkpoint steps.
- **Restart:** PLUMED's outputs are truncated to their checkpoint sizes, then a non-propagating bootstrap
  evaluate/update runs at the checkpoint step. Its forces are discarded and its record is listed in
  `<file>.continuation.json`, which `read_colvar` skips.
- **Versions:** the kernel version is read from PLUMED's log; a kernel other than 2.10.2 warns.
- **Build:** `build_tools/install_plumed.sh` builds PLUMED 2.10.2 from the release tarball (SHA-256 checked) with
  the system compiler. conda-forge's package would switch `.conda/dev` to LLVM's OpenMP.
- **Validation:**
  - Finite-difference centroid forces.
  - Harmonic centroid restraint on two free particles: the centroid-distance mean and variance are those of
    `r^2 exp(-beta B)` at P = 1, 4, 8 (device restraint) and at P = 1, 4 (PLUMED).
  - PLUMED and the device restraint give the same trajectory to 1e-12.
  - PLUMED's virial is `+dB/dstrain` (strain finite differences, periodic minimum image).
  - Shared files are refused.
  - An interrupted and restarted run follows the uninterrupted one bit for bit, and its COLVAR is identical once
    the bootstrap record is dropped.

### Path-integral MD: PILE-L sampling, estimators, isotopes and checkpoints (#59, part of #47)

`turbomace.pimd.pimd(structures, model, beads, ...)` runs batched path-integral MD on the model's device
(`docs/guide/pimd.md`).

- **Integrator:** PILE-L (Ceriotti et al. 2010) as O(dt/2) B(dt/2) A(dt) B(dt/2) O(dt/2): the exact free
  ring-polymer flow, kicks by the physical force only, and an exact Ornstein-Uhlenbeck step per normal mode
  (`gamma_k = 2 lambda omega_k`, centroid `1/tau`; `PILE(tau=None)` for an unthermostatted centroid,
  `thermostat=None` for constant `H_P`). P = 1 is classical dynamics.
- **Estimators per walker:** potential, centroid-virial and primitive kinetic energies, total energy, spring and
  fictitious kinetic energies, physical-scale temperature, the conserved `H_P + heat`, and the radius of gyration
  (per atom in the trajectory frames). `PIMDResult.mean` gives correlation-aware errors
  (`turbomace.pimd.statistics`).
- **Isotopes:** `masses={"H": 2.014}` (or per-atom arrays) change the springs, propagation, momenta and noise,
  but not the potential.
- **Checkpoints** (`checkpoint_dir`): versioned, atomic (complete step directory before `latest`), with the cached
  forces, image counters, thermostat heat and the run's versioned `PIMDConfig` (model SHA-256, beads,
  temperatures, timestep, masses, thermostat, seed, walkers). A restart refuses changes to any of these, cuts
  per-walker logs back to the checkpoint, and continues bit for bit (no neighbour list) or to rounding (LJ crystal
  with rebuilds).
- **Failures:** a non-finite walker stops alone at its last finite state.
- **Validation:**
  - The harmonic trap matches the exact finite-P values within the 2-4% test tolerances: bead variance,
    potential, both kinetic estimators, energy, centroid variance and radius of gyration at P = 1, 4, 16, and
    deuterium.
  - P = 1 without a thermostat equals ASE's VelocityVerlet to 1e-10. The `H_P` fluctuation scales with `dt^2`.
  - Noise and trajectories do not depend on microbatching (bit for bit) or on the other walkers (rounding).
  - i-PI 3.3.1 (black box, ASE socket client), hydrogens in a trap at P = 8: K_cv 0.22572 +- 0.00024 eV
    (exact 0.22575) against i-PI's 0.22430 +- 0.00069; potential 0.2240 +- 0.0016 against 0.2246 +- 0.0065.
  - i-PI, water with MACE-OFF23 small at P = 16 and 300 K: K_cv 0.3288 +- 0.0008 eV against 0.3281 +- 0.0022
    (classically 0.116); potential -2080.8612 +- 0.0012 against -2080.8608 +- 0.0028 eV.

### Path-integral MD: units, ring-polymer state and bead force adapter (#58, part of #47)

- **`turbomace.units`:** one units module in ASE's convention (Angstrom, eV, amu, ASE time; CODATA 2014), with
  `hbar` in eV x internal time and `eV_to_kJmol` for PLUMED. It equals `ase.units` (bit for bit except `ps`, 1e-16).
  `turbomace.md` keeps importing `ase.units`, so its golden trajectories cannot change.
- **`turbomace.pimd` contracts:** ring polymers of `P` beads stored as `q, p [P, A, 3]` (bead-major, the atoms of all
  walkers concatenated, so walkers may differ in size); `q.view(P * A, 3)` is already in (bead, walker, atom) order,
  so each (bead, walker) pair is one engine system and no edge joins beads or walkers. Real orthonormal normal modes
  (`Q_0 = sqrt(P) centroid`, `omega_k = 2 omega_P sin(pi k/P)`) and the exact free ring-polymer step (checked
  against the matrix exponential of the flow). Counter-based noise keyed by (walker id, mode, atom, step), so it does
  not depend on packing and its state is the step counter.
- **`BeadForces`:** energies `[P, W]`, forces `[P, A, 3]` and optional `dE_dstrain [P, W, 3, 3]` in request order;
  microbatches of whole bead systems under the atom budget, one skin list each, the engine-owned graph when one
  microbatch holds everything (`_driver_graph.graph_inputs(..., own=False)` passes edges explicitly otherwise).
  Model inputs are wrapped per ring polymer (one lattice translation per atom, chosen at rebuilds), so bead paths stay
  continuous. A CUDA out-of-memory error halves the microbatch and evaluates the same coordinates again. Batched,
  microbatched and independent per-bead evaluation agree to 1e-10 across rebuilds, re-wrapping and reordered walkers
  (synthetic MACE model, CPU); CUDA untiled and with 32-row receiver tiles agree with the CPU engine.

### Per-step overhead of batched MD and relaxation (W4)

Measured on an A100-80 (MACE-OMAT-0 medium; MD: NVT Langevin, 1 fs, skin 0.5 A, log every 10 steps; relaxation:
256 mixed 2-40-atom structures, ExpCell, fmax 0.05, refill auto). MD before -> after on the same node in one job
(61199857), ms per MD step (ns/day at 1 fs or atom-steps/s):

| case | fp32 | fp64 |
| --- | --- | --- |
| 64 atoms (Si) | 1.297 -> 1.030 (66.6 -> 83.9 ns/day, 1.26x) | 1.374 -> 1.152 (62.9 -> 75.0, 1.19x) |
| 135 atoms (SrTiO3) | 1.996 -> 1.720 (43.3 -> 50.2 ns/day, 1.16x) | 2.247 -> 2.058 (38.4 -> 42.0, 1.09x) |
| 8 x 60 atoms | 2.784 -> 2.649 (1.72e5 -> 1.81e5 atom-steps/s, 1.05x) | 4.185 -> 4.055 (1.03x) |
| 64 x 60 atoms | 11.30 -> 11.17 (3.40e5 -> 3.44e5, 1.01x) | 21.69 -> 21.51 (1.01x) |

Relaxation with L-BFGS (structure steps per second, before job 61199857, after job 61200431): ExpCell fp32 1649 -> 1897
(1.15x), fp64 1521 -> 1699 (1.12x), NoCell fp32 2303 -> 2569 (1.12x); FIRE 1.00-1.01x (sync-bound, see TODO).

- **MD steps run ahead of the host** (`TM_MD_SYNC`, default 16 on CUDA, 1 on the CPU). The skin-rule rebuild check
  and the non-finite check stay on the GPU for up to k steps (the bound of each step, `energy.sum() +
  forces.sum()` of each evaluation, and a device copy of the state before each step) and are read back once; if
  step j failed, the state before step j comes back and step j runs as a single synced step. Trajectories, logs,
  trajectories frames and callbacks are those of a sync after every step bit for bit (the golden trajectories
  pass with chunks forced on the CPU; CUDA fp32/fp64 checked against `TM_MD_SYNC=1`). k is planned from the skin
  margin and the bound's growth. `MDStats.replays` counts the undone chunks.
- **One captured graph per MD batch:** on CUDA the driver asks for the virial of periodic systems on every step;
  switching it on at log steps changed the engine's graph key and re-captured the graph twice per log interval
  (+0.09 ms per step at 64 atoms). Forces and energies are bit-identical with and without the virial.
- **Cheaper skin check at a fixed cell:** `skin_bound(..., fixed_cell=True)` keeps the affine reference positions and
  the strain term (the same values) instead of recomputing them every step (MD at fixed cell, relaxation with
  `NoCell`).
- **The L-BFGS step replays as a CUDA graph** (`turbomace._graphed.graphed`, a small helper for pure tensor
  functions; `TM_PY_GRAPH=0` for A/B): with 20 stored pairs the step was about 400 tiny kernel launches, 5.1 ms of host
  time per relaxation step at ~2000 atoms. L-BFGS now keeps its history newest first instead of a rotating head (the
  same arithmetic), so its step is the same computation every time. Same kernels, same bits (CPU golden relaxations
  unchanged; CUDA op-by-op vs replay checked bit for bit). Each new batch shape (every refill) pays one capture.

### Speed of tiled runs (W2, #34)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; `compute()` with jittered
positions and a new neighbour list every call; switches A/B in the same job).

- **The engine's workspace survives neighbour-list rebuilds when the list fits beside it.** From 2^20 atoms
  `compute()` and the MD/relax rebuilds released the workspace before every GPU neighbour list, so every call
  allocated the node arena again (1.2 s at 12M atoms). Now they release it only when the list (64 bytes per edge,
  estimated from the last graph; the search peaks at 25) would not fit (`model._release_for_list`,
  `TM_NL_RELEASE=1` for the old rule): 2.0M atoms 6.88 -> 5.40 s per call (2.95e5 -> 3.75e5 atom-steps/s),
  4.0M atoms with 8k-row tiles 13.39 -> 12.32 s; from about 10M atoms the list does not fit and nothing changes.
- **Larger tiles when the margin alone held them small** (`TM_TILE_GROW=0` for A/B). The tile chooser grows tiles
  that its 15% margin held under 32k rows within half the headroom above 2 GiB, and once more from the free memory
  measured after the first call, as it already did near the capacity limit: 12.0M atoms 4k -> 32k rows, 45.5 s
  (later calls 48.3 s) -> 43.5 s per call. 10.0M atoms already ran 32k rows (36.4 s, 2.75e5 atom-steps/s; the
  3.5e5 target is not reached: the replayed conv forward is about a fifth of a call there).
- Capacity unchanged: 25.0M atoms run with the automatic plan (host offload, lazy lists, 8k-row tiles regrown to
  16k), 118 s for the first call and 95 s for later ones.
- `TM_PROFILE` prints a `cuda host:` line splitting the host time before the forward pass (graph, choosers,
  tiles and sender lists, plan with the arena allocation).
- Tried and not kept (TODO.md): keeping the conv chain's output of as many leading tiles as memory allows
  (partial keep, 0.4% at 4.0M atoms; bit-identical but little memory is left over).

### Split conv kernels for fp64 backward passes (W3)

- **The NVRTC conv receiver and sender passes can run as one kernel per group of paths** (`TM_CONV_SPLIT`,
  `cuda_conv.cu`: `path_groups`, `gen_*` with a path subset). Each kernel then holds only its paths' dE/dout,
  weights and accumulators; the per-edge spline location, harmonics and the receiver's reduction are repeated
  per group. Paths are grouped by output l (receiver, forward) or by input block (sender), balanced by CG
  entries, two groups by default (`TM_CONV_SPLIT_K`). The forward pass, and the sender pass of a layer with
  several input blocks, stay bit-identical (each
  output component keeps one writer and its summation order); the receiver pass adds each group's dE/dY and
  dE/dr in turn (fp64 forces within 3e-15 eV/A of the one-kernel path, energies identical).
- **Default (auto): fp64 only**, the receiver and sender passes of layers whose one-kernel version needs 160 or
  more registers (`TM_CONV_SPLIT_REGS`), from 4096 receiver rows per call or tile (`TM_CONV_SPLIT_MIN`).
  MACE-OMAT-0 medium fp64 on SrTiO3 (A100-80, energy + forces + stress, steady-state `compute()`): layer 2's
  receiver uses 255 registers with spills and its sender 174 (128 and 66 split); 102k atoms 536.8 -> 518.8 ms
  (-3.3 to -3.6%, three runs), 1.01M atoms 5402 -> 5244 ms (-2.4 to -3.1%), 1080 atoms unchanged (not split).
  fp32 builds no split kernels: split, every pass was slower (102k atoms 265.6 -> 297.4 ms with all passes,
  three groups 321.9 ms), as was the fp64 forward pass (80.4 -> 94.8 ms for layer 2), although registers fell
  (fp32 layer-2 receiver 168 -> 127/130).
- `TM_CONV_SPLIT=0` restores the one-kernel passes, `1` splits the passes in `TM_CONV_SPLIT_PASSES` (default
  `frs`) in both precisions (A/B). `TM_DEBUG=1` prints each conv kernel's registers and local memory.

### Speed near the tiled capacity limit (host offload follow-up)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; calls with jittered
positions, as `bench.plan.capacity` probes; before/after on the same node type).

- **The host offload's row fetch overlaps the previous tile** (prefetch; `TM_H_PREFETCH=0` restores the serial
  fetch for A/B). Before tile t computes, tile t+1's sender lists and regenerated edges are built into a second set
  of tile buffers (about 32 bytes per tile edge), its missing rows get cache slots that tile t does not read, and
  their copy from pinned host memory runs on the offload stream (highest priority) beside tile t; the compute
  stream waits for it only before tile t+2's assignment and tile t+1's compute. Same host syncs per tile; the
  first tile's copy is not overlapped. The copy kernel now runs one warp per miss over a fixed grid of 16 blocks
  (`TM_H_COPY_BLOCKS`): with a block or two on every SM the copy overlapped but slowed the kernels sharing those
  SMs by about as much as it took (1M atoms, torch.profiler: 3.90 s per call either way), with 8-16 blocks the
  call took 3.63-3.64 s. Bit-identical outputs at a fixed tile size (fp32 and fp64; kept lists with CUDA graph
  replay, lazy lists with regenerated edges).
- Cost of the offload forced at a fixed tile size: 12.0M atoms, 8192-row tiles, 45.6 s without it, 49.2 -> 46.0 s
  with it (+7.9% -> +0.9%); 4.0M atoms device time +6.6% -> +1.1% (TM_PROFILE).
- **Larger tiles near the limit.** The tiled-plan estimate no longer counts the per-atom force and virial buffers
  a fully tiled plan does not allocate (forces go into the caller's array; per-system virial sums when the tile
  lists will be lazy and there are at most 64 systems): 96 B/atom, 2.2 GiB at 24M atoms. When a tile size fits
  the margin only with the automatic offload, the tiles grow by the same rule as when nothing fits (half of what
  is left above a 2 GiB reserve). Near the limit a choice now stands while Ne stays within 0.1% of the Ne it was
  made for, so jittered calls and MD steps reach `regrow_tiles` (before, each call had a new Ne and re-chose from
  the estimate). Arenas from 1 GiB are placed by the best of four first-fit orders: 3.07 -> 3.01 KB/atom at the
  limit, the peak of live buffers.
- Speed per call (calls after the first; tile rows): 22.05M atoms 88.0 s (32k) -> 82.7 s (32k); 24.1M 146.5 s
  (1k) -> 90.3 s (32k, 267k atoms/s); 25.0M 151.8 s (1k) -> 95.2 s (16k, 263k atoms/s). First calls: 22.05M
  107.6 -> 102.0 s; 24.1M 167.3 -> 112.8 s (16k rows); 25.0M 173.4 -> 120.7 s (8k rows). 24.1M with 32k rows
  forced on the old build ran with 1.5 GB free; 25.0M with 16k rows forced ran out of memory there.
- Capacity: 25.0M atoms still run (83.8 of 85.1 GB in use with 16k-row tiles); 25.59M atoms now run too (1k-row
  tiles, 153.7 s per call; not probed further).
- The CUDA benchmark matrix (17 cases) is within -1.1% to +1.3% of the h-offload build (medians compared by hand;
  `compare` calls the reports incomparable over provenance). A first version placed every arena by the four orders
  and made `cuda-e2e-64` 10% slower (small graphs re-plan every call); hence the 1 GiB threshold.
- New test `test_host_offload_prefetch_is_bit_identical` (fp32 and fp64: serial fetch, prefetch and no offload give
  the same bits with kept lists and graph replay, and with lazy lists, regenerated edges, per-tile geometry and
  per-system virials).


### Host offload of tiled layers' inputs (W1 follow-up)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; three calls with jittered
positions, as `bench.plan.capacity` probes).

- **Tiled layers' conv inputs wait in pinned host memory during their backward pass** (`engine.host_offload`,
  default `-1`: only when no tile size fits under the tile chooser's estimate and margin and host memory has
  room, so nothing changes below that; `0` never, `1` always; `TM_H_OFFLOAD=0/1` sets the initial mode;
  `engine.host_offload_active` says what the last call did). A tiled layer's input is copied to host memory after
  its last forward reader, beside the rest of the forward pass on a second stream, and its device buffer ends
  there; each tile of the layer's backward fetches its senders' rows into a device cache whose slots persist from
  tile to tile, so each row crosses PCIe about once per species block of tiles (3.0 rows per atom, about 24 GB/s),
  and the conv reads them through remapped senders. Layer 1's input (the embedding projection) is offloaded
  instead of recomputed. Bit-identical outputs at a fixed tile size, fp32 and fp64. If host memory is short or
  the pinned allocation fails, the call plans without it (out of memory as before). Not used with a domain halo.
- Node arena at the limit 4.57 -> 3.07 KB/atom (peak device memory 3.36 KB/atom at 25.0M atoms, everything
  included), for 2.5 KB/atom of pinned host memory (64 GB at 25.0M atoms). Tiled capacity 17.10M -> 25.0M atoms
  (25.0M ran with 83.9 of 85.1 GB in use; larger sizes not probed).
  22.05M atoms take 88 s per call with 32k-row tiles (the old limit, 17.1M atoms, took 97 s with 1k-row tiles);
  24.1M atoms 147 s and 25.0M atoms 152 s with 1k-row tiles. fp64: 12.0M atoms in 95 s (8192-row tiles, 6.6 KB/atom
  device peak, 5 KB/atom host).
- Cost where it is forced at a fixed tile size: 12.0M atoms with 8192-row tiles 45.7 -> 49.3 s per call
  (+7.7%), 4.0M atoms +6.7% of device time (the row fetch, not overlapped with compute). The CUDA benchmark matrix
  is within 1.2% of the unchanged build (no case uses the offload).
- The device graph build peaks at 16 instead of 32 bytes per edge (the edge sort in CUB's double-buffer mode,
  its inputs freed before the senders are allocated; the same stable sort). With the caller's neighbour list
  (20 bytes per edge) it had limited the graphs `prepare_graph` could build to about 19M atoms of SrTiO3.
- With the offload, the tile chooser counts the graph arrays a fully tiled plan frees before it allocates
  (receivers, sender transpose, and the senders and image shifts when they are regenerated): 32k-row instead of
  1k-row tiles at 18-22M atoms.
- New tests `test_host_offload_is_bit_identical` (three variants, fp32 and fp64, replaying and keeping layers,
  graph replay) and `test_host_offload_capacity_configuration` (with lazy tile lists and regenerated edges).

### CUDA memory per atom (W1 capacity)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; slope of the peak device
memory between two sizes).

- **Untiled calls checkpoint when they do not fit** (`engine.auto_checkpoint`, default `-1`; `0` never, `1`
  always; `TM_AUTO_CKPT=0/1` sets the initial mode; `engine.checkpoint_active` says what the last call did). A
  call that runs untiled (for example with `auto_tile = False`) and whose plan does not fit under the same
  estimate and margin the tile chooser uses replays layer 1's internals before its backward (#24) instead of
  holding them: node arena 49.0 -> 33.0 KB/atom, 70.4 -> 54.0 KB/atom in total (200k-400k atoms), below
  Symmetrix-XL's published 62 KB/atom. Untiled capacity (`bench.plan.capacity --package tm`) 1.23M -> 1.62M atoms. Results are those of `checkpointing` (bit-identical outputs at 400k
  atoms); the call is about 8% slower, but only calls that would otherwise not fit take this path.
- **Smaller fixed buffers of tiled runs:** the neighbour search's cell list (kept for edge regeneration) keeps
  its int64 atom, system, bin and bin-start indices as int32 and no longer copies the unwrapped positions
  (never read), 105 -> 68 B/atom; tiled forces go straight into the caller's array at the user-order rows
  instead of an internal-order buffer and a scatter (same additions in the same order), 31 -> 0.6 B/atom.
  Tiled capacity-limit plan 4.93 -> 4.88 KB/atom, outputs bit-identical at 2M and 4M atoms. Tiled
  capacity 16.99M -> 17.10M atoms (17.33M runs out of memory). The CUDA benchmark matrix is within 3% of the
  unchanged build.
- New regression test `test_capacity_limit_configuration` (tiled, the switches chosen at the capacity limit)
  and automatic checkpointing in `test_planned_buffers_are_bit_identical`.

### On-disk cache of the NVRTC kernels

- CUDA: the model-specialised kernels compiled with NVRTC (conv receiver/forward/sender, symmetric
  contraction parts) are cached on disk as cubins (`cpp/src/cuda/cuda_kernel_cache.hpp`, in front of
  `compile_nvrtc`). `TM_KERNEL_CACHE=dir` sets the directory (default `$XDG_CACHE_HOME/turbomace/kernels`,
  else `~/.cache/turbomace/kernels`, created 0700), `TM_KERNEL_CACHE=0` disables it. Entries are named by the
  SHA-256 of the source, header, every NVRTC option (including the architecture), the NVRTC version and a
  cache-format version, carry a checksum of the cubin, and are written to a unique temporary file and renamed,
  so concurrent processes, MPI ranks and the parallel symcon compiles are safe. A short, corrupt or unreadable
  entry is a miss; a cached cubin that the driver rejects is recompiled and overwritten; the cache never fails
  the engine. Results are bit-identical with and without it.
- MACE-OMAT-0 medium, fp32, SrTiO3, A100, fresh processes: the first call drops from 9.8 s to 7.2 s at 40
  atoms and from 12.4 s to 9.6 s at 975,560 atoms once the cache is warm (NVRTC was 2.6 s of wall time;
  6 programs, 4.0 s of compile time, the symcon parts in parallel). The rest of the first call is the spline
  table build (7.0 s), which ran on one thread because BlueBEAR jobs start with `OMP_NUM_THREADS=1`. With
  `OMP_NUM_THREADS=16` the tables take 0.6 s and the first call is 3.4 s cold / 0.7 s warm at 40 atoms and
  6.0 s cold / 3.4 s warm at 975,560 atoms (2.6 s of which is the steady-state call itself).
- `TM_PROFILE=1` prints one `nvrtc` line per program (cache hit or compiled, milliseconds).
- Tests: `tests/backends/cuda/test_cuda_kernel_cache.py`.

### Polar models: atomic charges and dipoles

Polar models return mace-torch's `charges`, the atomic dipoles of its `density_coefficients` and its `dipole`
(`docs/guide/polar.md`, "Outputs").

- Engines: `add_output(value)` makes the lifetime planner keep a node value's data to the end of the call (CPU
  `Engine::plan`, CUDA `CudaEngineImpl::plan`, where such a value is never tile-local), and `node_output` copies
  it out as float64 rows in user atom order, all columns or a list of them in any order (`node_columns`; CUDA:
  one launch into a device array on the caller's stream). Reading after `release_workspace` or a graph-only call
  raises. CUDA `system_sums`: per-system sums of a user-order device array,
  one block per system and column (fixed order, unlike `index_add_`). Programs without outputs plan exactly as
  before: the 24 variants (CPU and CUDA, fp64 and fp32, spline and exact) and the polar energies, forces and
  virials are bit-identical to the previous build.
- Python: polar models keep `meta["polar"]["rho"]` (`[q, p_y, p_z, p_x]` per atom); `compute`, `compute_graph`
  and `compute_torch` return `charges` `(N,)`, Cartesian `dipoles` `(N, 3)` and `dipole` `(S, 3)` =
  `sum_i (q_i r_i + p_i)` with the positions as given; the ASE calculator stores `charges` and `dipole` (listed in
  its `implemented_properties` for polar models only); `MultiGPU.compute` scatters the per-atom ones back.
- Tests: `tests/parity/test_polar.py::test_charges_and_dipoles_against_mace` (every configuration and structure,
  CPU and CUDA, fp64 and fp32, energy-only and with gradients, batch against single, `compute_torch` run to run),
  the large CUDA batch, `compute` and the ASE calculator, and MACE-POLAR-1-S against mace-torch's calculator.
  Agreement with mace-torch: about 1e-13 of the magnitudes in fp64, 1.2e-5 in fp32.
- Cost: the charges and dipoles are written straight into their arrays (columns `[0]` and `[3, 1, 2]`), so the
  outputs add about 14 us of host time and four small kernels per CUDA call, plus about 21 us of copies when
  `compute`/`compute_graph` return NumPy (about 1% of a 64-atom MACE-POLAR-1-S call, 2.8 ms on the RTX 4080
  SUPER); nothing measurable on the CPU. Measured piece by piece: the GPU was shared during this work, so an
  end-to-end A/B on an idle machine is still to do.

### Polar models (MACE-POLAR)

mace-torch's `PolarMACE` (MACE-POLAR-1) is exported and evaluated natively on the CPU (fp64, fp32) and CUDA
(fp64, fp32), forward and backward, with energies, forces, stress and per-atom energies
(`docs/guide/polar.md`).

- Exporter (`turbomace/export/polar.py`): the per-layer multipole sources, the layer mixer, the Fukui source
  readout, the field-update blocks (potential embedding, the two sparse `uvu` tensor products, the
  LayerNorm MLP, the gated readout) and the post-field readout become ordinary linear/act/gate ops plus six new
  ones: `fukui` (charge and spin equilibration), `dot_uvu`, `scale_uvu`, `node_mlp`, `lr_feat` (GTO potential
  features: k-space, or graph_longrange's displaced point charges for open systems; slab dipole correction,
  external field, normalisation) and `lr_energy` (per-atom Coulomb energy plus the field times the dipole).
  GTO constants, self-interaction integrals and the field matrix are read from graph_longrange's buffers.
  `PolarMACE` evaluates its edge harmonics on `(y, z, x)`: the program says so (`meta["sh_frame"] = "yzx"`)
  and every engine does the same. `emit_gate` handles a gate with nothing gated (an activation).
- Engines: per-system inputs (`set_system_inputs`: cells, pbc, total charge, spin multiplicity, external
  field), atom positions in internal order for the long-range ops, which add dE/dpos and their whole strain
  derivative (k-space: `-sum_k k (x) dE/dk` at fixed phases plus the volume term) to the forces and the
  symmetrised virial. The electrostatics are float64 in both precisions; all sums are fixed-order. CPU: phase
  tables kept per call up to `TM_LR_MB`. CUDA: k-space sums one block per k-vector and, per atom, threads over
  atoms and chunks of the k-vectors; real-space pair sums one block per atom; per-system inputs uploaded only
  when they change; polar programs run untiled, without checkpointing or graph replay. Shared GTO and
  real-space maths in `cpp/src/polar_common.hpp`.
- k-space phases from power tables: every k-vector is `n1 b1 + n2 b2 + n3 b3`, so `exp(i k.r)` is a product
  of powers of `exp(i b_a.r)`. `polar::kvectors` also returns the integer triplets and the per-axis extents
  (`KCell`); each call tabulates `(cos, sin)(m b_a.r)` per atom (CUDA `k_pow_tab`, CPU `phase_row`), and a
  phase costs at most two complex products instead of a float64 sine and cosine (one while `n1, n2` repeat).
  CUDA also reorganises the k-space sums. The per-atom sums used one thread per atom (27 blocks for 1728
  atoms); they now run over atoms x chunks of k-vectors, with lanes over atoms so coefficients are broadcast
  and table reads coalesced, and the chunks are added in order. Charges and feature gradients are converted
  once into float64 columns instead of once per (k-vector, atom) pair (the gradient path divided by the
  norms for every pair). MACE-POLAR-1-S on the RTX 4080 SUPER, energy, forces and stress, medians of six
  alternated runs: NaCl 1728 fp32 42 -> 16 ms per step (2.6x; polar kernels 32 -> about 5 ms of GPU time), NaCl
  512 fp32 2.4x, NaCl 1728 fp64 198 -> 160 ms; small and real-space cases unchanged within noise. Memory: +19 MiB
  at 1728 atoms (the power tables and one partial-sum buffer shared by the ops, at most 2^17 x values x 8 bytes
  whatever the atom count). Results stay deterministic; fp64 forces differ from the sincos kernels by at most
  8e-14 eV/Å on NaCl 1728, and energies are identical.
- Python: `turbomace.polar` reads `total_charge`/`charge`, `total_spin`/`spin` and `external_field` from
  `atoms.info` (mace-torch's keys and defaults); `compute`, the ASE calculator (which recomputes when they
  change), `compute_graph`/`compute_torch`/`torch_op.energy` (`total_charges`, `total_spins`,
  `external_fields`, required `cells` and `pbc`), `relax`, `md`, `search`, `MultiGPU` and the torch-sim model
  pass them. Each structure gets the periodic handling it has alone in mace-torch (`auto`); mace-torch decides
  per batch. The reference executor implements every new op.
- Rejected with an error: Metal, `pair_style turbomace`, domain halos, CUDA tiling and checkpointing,
  molecule-in-box corrections, multipoles above l = 1.
- Tests: `tests/parity/test_polar.py` (synthetic models in five configurations on a crystal, a molecule, a
  slab, a larger crystal and a cell without k-vectors, each with its own charge, spin and field; reference
  executor, CPU and CUDA against mace-torch, finite differences, batch invariance, the ASE calculator,
  contracts; MACE-POLAR-1-S, slow). fp64 agreement with mace-torch: about 1e-12 eV/atom, 2e-10 eV/Å, 3e-12
  eV/Å³ (exact radial MLP). The oracle needs graph_longrange and mace-torch >= 0.3.17.

### Repository layout

Old experiment output and reports moved to a new, frozen `archive/` (see
`archive/README.md`). Every move is a `git mv`, so `git log --follow` keeps the history.

| From | To |
|---|---|
| `build/{corr,dens,emb,nl,review}/` (tracked A/B drivers and logs) | `archive/ab-experiments/` |
| `logs/`, `log.lammps` | `archive/logs/` |
| `bench/plan/` one-off drivers, summarisers, duplicate env scripts and `ref/*.npz` (122 files) | `archive/bench-plan-2026-11/` |
| `bench/plan/envs/{cueq,sx,tm}.sh` | `scripts/cluster/envs/` |
| `bench/cpu_vs_sx/`, `CPU-SPEEDUP.md` | `archive/cpu-vs-sx/` |
| `REPORT-B.md` | `bench/baselines/plan-2026-11/REPORT-B.md` |
| `PERF_NOTES.md` | `archive/PERF_NOTES-2026-10.md` |
| `bench/baselines/consolidation-2026-11/history/` (incl. `first-pass/`) | `archive/consolidation-2026-11-history/` |

- `bench/plan/` keeps only the maintained harness: `common.py`, `drv.py`, `kernels.py`,
  `records.py` (imported by the tests); it now runs the environment scripts from
  `scripts/cluster/envs/`.
- The 13 MB Symmetrix model cache (`bench/plan/sxcache/`) is no longer tracked; it is
  regenerable and ignored.
- `.gitignore`: duplicate line removed; `log.lammps`, `*.out`, `*.stats`, `slurm-*` added;
  `archive/` is exempt from the ignore patterns.
- C++ sources: `engine.cpp`, `engine_f32.cpp`, `neighbors.cpp` and `tmace_reader.cpp` moved to
  `cpp/src/common/`. `cuda_engine.cu` (7700 lines) is split by stage into `cuda_engine.cu`,
  `cuda_plan.cu`, `cuda_graph.cu`, `cuda_node_ops.cu`, `cuda_radial.cu`, `cuda_conv.cu` and
  `cuda_symcon.cu` (each with an `_f32` twin) over the private header `cuda_engine_impl.cuh`;
  the generated kernels are unchanged (identical SASS). `metal_engine.mm` is split into
  `metal_engine.mm`, `metal_pipelines.mm`, `metal_encode.mm` and `metal_device.mm` over
  `metal_engine_impl.h`.
- Finished items moved from `TODO.md` to this file; the backlog sections of `CLAUDE.md`
  ("Qualification backlog", "Research experiments", "STILL NEEDS WRITING") moved to `TODO.md`.

### Python package layout (breaking)

| Old | New |
|---|---|
| `turbomace.dd` (3-D domain decomposition) | `turbomace.domain_decomposition` |
| `turbomace.dd.md` (MD on a caller-built `DomainSystem`) | `turbomace.domain_decomposition.run_md` |
| `turbomace.md.domains`, `turbomace.relax.domains` | `turbomace.domain_decomposition.md`, `.relax` |
| `turbomace.domain.init_from_slurm` | `turbomace.domain_decomposition.init_from_slurm` |
| `turbomace.domain.DomainDecomposition` (slab decomposition, #38) | removed: use `md(domains=)` / `relax(domains=)` or `DomainSystem` |
| `turbomace.multi` | `turbomace.multi_gpu` (`MultiGPU` is still exported from `turbomace`) |
| `turbomace.model.lower`, `fuse_nl_gate`, `ACT_CODES`, `RESERVED` | `turbomace.lowering` |
| `turbomace/constraints.py` | the package `turbomace.constraints` (`base`, `atoms`, `bonds`, `internals`, `symmetry`, `ase`, `batch`); every public name still imports from `turbomace.constraints` |

- `md(domains=)` and `run_md` share one refresh step (skin rule, migration, rebuild, rebalance).
  `run_md` now uses the strain-aware skin rule (`2u >= skin`) and migrates per-atom component
  state.
- Shared helpers: argument checks in `turbomace._validation` (`finite`, `positive`, `number`,
  `optional`, `count`, `plain`, `as_float`); batch admission, atom budget, out-of-memory
  back-off and element groups in `turbomace._batching`, used by the md, relax and search
  drivers.
- `turbomace.export` and `turbomace.reference` export their entry points (`export_model`,
  `Exporter`, `UnsupportedModelError`; `ReferenceExecutor`, `compute`), imported lazily.

## November

### Batched MD and relaxation (#41, #43, #44)
- NpT MD (#41): isotropic and anisotropic (full-cell) stochastic cell rescaling in
  `turbomace.md`, on one GPU and with `domains` (cell, grid and domains follow). Average
  pressure, volume fluctuations and the E20 pressure across rebuilds checked
  (`docs/workflow/md.md`).
- `turbomace.dd` load balancing by work (#43): cut planes per axis weighted by edges or
  measured time (`DomainSystem.rebalance`, `imbalance`, `md(balance=)`).
- Multi-GPU through `turbomace.md` / `turbomace.relax` (#44): `domains=` runs one structure
  over a `torch.distributed` job with `turbomace.dd` (NVE, Langevin, Bussi; FIRE, FIRE 2.0,
  ABC-FIRE, L-BFGS at fixed cell), with counter-based noise (`noise="hash"`) so runs agree
  with one GPU to rounding. Follow-ups: NpT, variable-cell relax, BFGS (gathered, within the
  dense budget), checkpoints with automatic resume, per-rank trajectories and load balancing
  through `md(...)`.

### LAMMPS (#40)
- `pair_style turbomace` as a LAMMPS plugin (`lammps/`): CUDA engine, per-layer ghost
  exchange (images on the GPU, other ranks by MPI), native `.tmace` reader in
  `libturbomace_lammps.so` (no Python), KOKKOS device-resident `turbomace/kk`
  (`docs/workflow/lammps.md`).
- CPU engines (`device cpu`, CPU engine halo) and GPU-aware MPI exchange (`gpu_aware`,
  `turbomace/kk` with `gpu/aware on`; OpenMPI needs `pml ucx`).

### Kernel optimisation (#23)
- Corr: depth-first union-walk symmetric contraction on CUDA (4.5x faster for correlation 4,
  neutral for correlation 3) and CPU (channel chunks, 5-13% faster); NVRTC fallback for large
  monomial sets tested. Slower and reverted: `TM_SYMCON_NB`, `TM_SYMCON_NODES=2`.
- Residual: CPU conv sender pass fused into the receiver pass through reverse edges
  (`TM_CONV_FUSE`, 3-4% faster complete call); CUDA variant opt-in only (`TM_CONV_FUSE=1`,
  not faster on any model). CPU conv node-loop chunk 16 -> 4 (`TM_CONV_CHUNK`, 5-7%).
  Together OMAT-0 1080 atoms CPU fp32 80.0 -> 72.1 ms, fp64 130.2 -> 115.4 ms. Tried and
  reverted: CPU software prefetch (`TM_CONV_PF`), edge-blocked conv forward (`TM_FWD_EB`),
  CUDA grouped small-GEMM kernel (`TM_GLINEAR`).
- CPU parity with CUDA: engine-owned graph (`prepare_graph`, int32 image shifts with cells)
  used by md/relax on CPU, `release_workspace`/`memory_report`, lifetime-planned value arena
  (3x less value memory), first-writer gradient overwrite (~1%), CPU fp32 against mace-torch
  on all 24 variants (spline and exact). Tried and not kept: non-leaf-only and node-blocked
  symcon.
- Readout: fused CUDA readout kernel tried and reverted (readouts < 2% of the CUDA call);
  CUDA graph replay above 256 atoms gives nothing (limit kept); `cudaGraphExecUpdate` kept on
  neighbour-list rebuilds under graph replay (`TM_GRAPH_UPDATE`, 0.13-0.19 ms per rebuild).
- NonLinear block: `nl_gate` fuses node_div -> add -> gate and narrows `linear_res` to the
  blocks it writes (CPU and CUDA, `TM_NL_FUSE=0` A/B; CUDA 5-8%, CPU 2-7% faster).
- Exact radial mode on CUDA: `radial="exact"` and the over-budget fallback with a notice,
  fp64 and fp32; NVRTC conv kernels for materialised weights (Att block and exact radial,
  1.2-1.7x); chunked forward scratch, per-edge weights in the tile planner and an up-front
  out-of-memory error when they cannot fit.
- Attention: AttResidual block benchmarked; lean edge MLP and the first block as an
  element-pair spline.
- D3(BJ)/D4 dispersion with ATM and EEQ on CPU models: host OpenMP float64 contexts in every
  CPU ISA module, checked against the pinned simple-dftd3/dftd4 fixtures and the CUDA
  contexts.

## October

### Many structures and batched drivers
- `TurboMACE.compute` for many structures on CUDA: GPU neighbour list from 128 atoms per
  call, chunks under the automatic atom budget with out-of-memory back-off, any iterable of
  `ase.Atoms`.
- Batched relaxation (`turbomace.relax`): FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, BFGS; fixed and
  variable cell; in-flight refill with a cost model (`refill="auto"` within 1.1% of the best
  fixed policy); batching never slower than serial (A100 and CPU), so `serial_atoms` is
  opt-in; element groups when spline tables exceed the budget; A100 benchmarks against
  torch-sim, mace-torch and ASE.
- Batched MD (`turbomace.md`): A100 benchmark against torch-sim and ASE (jobs 59752850,
  59798317): 2-10x faster than torch-sim with the same engine, about 30x faster than
  torch-sim with mace-torch. Bussi's 318.6 K over the second 0.5 ps of the strained-set
  benchmark is cells still releasing energy (`bench/diagnose_md_thermostat.py`); after 4 ps,
  or with `tau` 20 fs, it is 300-301 K.

### Audits and qualification (27-30 October)
- 30 October audit: atomic numbers and element preselection validated; program weights kept
  when adding tensors; invalid MD/relax batch controls rejected; exact CUDA allocations
  guarded against byte-count overflow. CPU fp32 benchmarks and CPU ISA/arena-setting
  provenance covered by regressions.
- E16 for FP64 CPU/CUDA: double spline coefficients retained and sampled error measured after
  storage.
- E17: undefined geometry rejected on every entry point (CPU engines, Metal host and
  zero-copy). On CUDA `compute_graph` checks automatically; `compute_torch` stays
  asynchronous by default, with `check_geometry=True` or an explicit engine check for
  recoverable errors.
- CUDA runtime failures invalidate the engine and require reload (out of memory resets it
  and leaves it usable); capture and resource cleanup are exception-safe and
  allocation-failure injection is tested.
- fp32 total energies with large atomic offsets: CPU/CUDA and Metal host outputs preserve
  double offsets.
- Scale test above 10k atoms on CPU and Metal (27k atoms in `tests/test_scale.py`, 64k
  checked by hand).

### Documentation
- Metal and the comparison benchmarks documented in `README.md`, `docs/` and
  `bench/README.md`.
