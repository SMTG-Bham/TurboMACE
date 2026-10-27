**TurboMACE literature follow-up and additional experiments**

Implementation follow-up: the findings below describe the original audited revision. E15's feature validation and ASE cache defects, E27's atomic-energy output contract, the earlier cell/PBC cache defects, and explicit rejection of unsupported higher derivatives have since been addressed. See the [fix and validation record](/home/louie/skunkworks/TurboMACE/docs/audits/fixes-2026-10-27.md). Saved probe outputs are historical evidence from before those fixes; some probes intentionally pass formerly accepted invalid inputs and now raise errors.

Audit date: 27 October 2026. Code revision: 4529cc4dde285a700f0bc78e56edc468af19ea1c. This adds E15–E29 to the [first audit](/home/louie/.codex/visualizations/2026/10/27/01a17f46-853d-7d63-9cbf-d067224f21f1/turbomace-audit.md). The immediate priorities are feature-state correctness, spline continuity, explicit geometry failures and checkpoint-specific smoothness qualification. The strongest next algebraic prototype is a full-order edge-aligned SO(2) convolution; more ambitious recoupling and grid methods need eligibility studies first.

The attached SymmStream plan is a design reference. This follow-up audits TurboMACE and proposes experiments; it does not execute that document's implementation instructions. Repository source was unchanged at the time of these probes. Numerical observations below come from deterministic synthetic CPU fixtures, with original MACE used only through its public oracle API. They establish counterexamples and diagnostics, not error magnitudes for trained checkpoints. That environment used PyTorch 2.8.0+cpu; GPU performance proposals remained unmeasured. Competitor implementation source was not inspected.

Subsequent adapter fixes and the generic CUDA convolution race fix, including host-GPU test and sanitizer results, are recorded in [the implementation and validation follow-up](fixes-2026-10-27.md). Findings below preserve the pre-fix evidence; consult that record for current completion status.

A [second implementation follow-up](additional-fixes-2026-10-27.md) adds tensor and native buffer contracts, graph-index validation, native-neighbor geometry checks (part of E17), recoverable device-buffer invariants after failed allocation, and spline-option validation/repreparation. E16's stored-spline continuity and achieved-error concerns remain open. Direct externally supplied geometry and whole-engine allocation recovery also remain open; the new guards do not qualify those paths.

**A correction to the earlier literature interpretation.** The first audit grouped SO(2) replacements with changes that require a new model. That was too broad. Passaro and Zitnick establish an algebraically equivalent edge-aligned formulation of the convolution. Retaining all required angular components, paths and learned weights can preserve an existing operator. Truncating orders or adopting a different radial network/nonlinearity changes the model. E23 separates these cases. [Passaro and Zitnick, ICML 2023](https://proceedings.mlr.press/v202/passaro23a.html).

**Additional work, ordered by priority.** P0 denotes a correctness or scientific qualification prerequisite; P1 denotes a practical performance experiment; P2 denotes exploratory work or a capability needed by a particular application. Effort is relative: small is a local contract or harness change, medium crosses several operators/interfaces, and large needs new mathematics or a substantial execution path.

| ID | Priority | Item | Evidence or prerequisite | Effort |
|---|---|---|---|---|
| E15 | P0 | Charge/spin state, category validation and defaults | Reproduced stale ASE result and invalid category aliases | Small–medium |
| E16 | P0 | Continuity of the stored spline representation | Reproduced energy and radial derivative jumps at default settings | Medium |
| E17 | P0 | Collision and nonfinite geometry handling | Coincident atoms can produce infinity with zero force | Small–medium |
| E18 | P0 | Checkpoint cutoff and bond-scan qualification | Some synthetic source models already have cutoff jumps | Small harness; checkpoint-dependent scope |
| E19 | P0 for phonons | Hessian and force-constant convergence | Cubic Hermite is not generally C2; force differences amplify rounding | Medium |
| E20 | P0 before NPT | Pressure errors across neighbor rebuild cycles | Literature-supported diagnostic for the earlier cache defects | Medium |
| E21 | P0 for runner changes | Ensemble distributions and effective samples per second | Mean temperature and short NVE runs are insufficient | Medium |
| E22 | P1 | Two channels per CUDA thread | Existing JIT repeats edge-uniform work across channel slabs | Small–medium |
| E23 | P1 prototype | Exact full-order SO(2) convolution | Mathematical equivalence exists; benefit at small angular order uncertain | Medium–large |
| E24 | P2 | Wigner-6j recoupling feasibility | Radial weights, neighborhoods and periodic images constrain reuse | Large |
| E25 | P2 | Parity-complete grid contractions and rank eligibility | SCALE-CG scaling assumes fixed CP rank | Large |
| E26 | P2 | Shared geometry for committees and calibrated uncertainty | Several models repeat geometry; disagreement can miss shared bias | Medium |
| E27 | P0 contract; P2 extension | Atomic energies, seeded reverse passes and heat current | ASE advertises unavailable atomic energies; heat current needs more | Small fix; large extension |
| E28 | P2 | Multiple time stepping with an exact residual split | Useful only if a cheap force has a sufficiently slow correction | Large |
| E29 | P2 | Explicit long-range model capabilities | Charge-conditioned local MACE is not an electrostatic model | Large |

**E15 — Make charge, spin and other graph features part of the calculation state.**

At fixed H2 geometry, changing total_charge from 1 to 2 in atoms.info leaves ASE's cached energy at 2.31384273111905 eV, whereas direct evaluation returns 5.025775707253864 eV: a 2.711932976134814 eV discrepancy in this fixture. The calculator reads features during evaluation but has no feature-aware cache invalidation. In a separate categorical fixture with offset 5 and eleven classes, charge −6 aliases charge +5 through negative NumPy indexing, and 1.9 truncates to 1. An absent arbitrary graph feature raises in direct evaluation but becomes zero through the ASE extractor. [Calculator](/home/louie/skunkworks/TurboMACE/python/turbomace/ase.py:20), [category indexing](/home/louie/skunkworks/TurboMACE/python/turbomace/embedding.py:45), [inconsistent default](/home/louie/skunkworks/TurboMACE/python/turbomace/embedding.py:71).

Fix experiment: snapshot and compare all model-relevant features for cache validity; validate finite values, integer categories, admissible ranges and shapes before indexing; define defaults from the supported model contract. Exercise charge/spin mutations, aliases, missing fields, per-atom features and ragged system reordering across direct, ASE and TorchSim APIs. Require cached/fresh agreement and explicit rejection of invalid categories. Charge-aware model literature makes these inputs scientifically consequential; it does not establish that TurboMACE supports those newer architectures. [MACE-POLAR-1, 2026 preprint](https://arxiv.org/abs/2602.19411).

**E16 — Preserve continuity after coefficient storage, not just before rounding.**

Independent interval coefficients are rounded to float, so adjacent polynomials no longer share exactly identical endpoint values and derivatives. At default spline_tol=1e-7, the sampled ordinary-distance segment knots give maximum radial value jump 7.57096e-8 at 1.125 Å and maximum derivative jump 1.94026e-7 at 1.265625 Å. Exact radial evaluation changes by approximately 1e-15 between the adjacent floating-point inputs. [Coefficient construction](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/radial_host.hpp:300), [float storage](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/radial_host.hpp:424), [evaluation](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/radial_host.hpp:459).

At the 1.125 Å dimer knot, the energy jump is approximately 7.10e-9 eV. Although small, it causes centered energy-derived forces to diverge from the reported force as displacement shrinks:

| Displacement, Å | Spline force discrepancy, eV/Å | Exact force discrepancy, eV/Å |
|---|---:|---:|
| 1e-4 | 3.54712e-5 | 3.46656e-8 |
| 1e-5 | 3.55104e-4 | 3.47446e-10 |
| 1e-6 | 3.55108e-3 | 8.82835e-12 |

This demonstrates a continuity defect and finite-difference amplification, not measured long-term drift. Compare shared endpoint values/derivatives evaluated in the Hermite basis, FP64 coefficients, and the current representation at matched achieved energy/force error. Check both sides of every stored knot, cutoff behavior, integrated force work versus energy changes, table bytes and complete-call time. Sample error after storage. The eSEN study motivates checking smoothness and energy conservation independently of held-out regression error; it does not predict the size of this runtime's trajectory error. [Fu et al., ICML 2025](https://proceedings.mlr.press/v267/fu25h.html).

**E17 — Reject undefined geometry and surface simulation failures.**

For coincident distinct atoms, the exact CPU path sets the unit vector to zero and skips geometric backward. The synthetic residual dimer gives E=−0.3999185214 eV and zero force, while at 1e-8 Å it gives E=−0.1157311811 eV. The ZBL variant gives infinite energy and zero force without an exception. [Geometry](/home/louie/skunkworks/TurboMACE/cpp/src/engine.cpp:173), [backward skip](/home/louie/skunkworks/TurboMACE/cpp/src/engine.cpp:251), [ZBL division](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/ops_basic.cpp:395).

Define explicit errors for co-located distinct atoms, nonfinite coordinates and invalid cells, with system/atom identity and a status usable by a runner before committing a step. Test isolated and batched failures, including periodic image collisions. Qualify small positive separations separately: the default spline accuracy region starts at 0.4 Å and knot construction clamps radii below 1e-4 Å. Do not silently regularize all short distances, since that changes the deployed potential. [Accuracy region](/home/louie/skunkworks/TurboMACE/cpp/include/turbomace/engine.hpp:97), [knot clamp](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/radial_host.hpp:304).

**E18 — Screen the source potential as well as the runtime at the cutoff.**

The public MACE oracle and TurboMACE exact mode agree to roughly 1e-13 eV on both sides of these synthetic dimers' 4.5 Å cutoff:

| Source-model variant | E(4.5−1e-6 Å), eV | E(4.5 Å), eV |
|---|---:|---:|
| residual | −0.18466217 | −0.18466217 |
| nonlinear | 31.59656115 | 26.20745303 |
| nonlinear_mixed | −1.35044175 | −3.04494916 |
| attention | 0.81506610 | 0.61886820 |

The latter jumps are inherited source-model behavior in these fixtures. They are not additional TurboMACE conversion errors and do not establish failure of trained checkpoints. The runtime removes edges at cutoff; a cutoff applied to an input does not necessarily force all later feature-dependent messages to vanish. [Neighbor admission](/home/louie/skunkworks/TurboMACE/cpp/src/neighbors.cpp:144), [nonlinear radial export](/home/louie/skunkworks/TurboMACE/python/turbomace/export/mace_export.py:447).

Run checkpoint-specific controlled bond stretches, including dimers and bonds inside crowded environments, through original MACE, CPU exact, spline and GPU modes. Track energy, force, work consistency and topology changes over equilibrium, cutoff and compressed regions. BSCT explicitly motivates this inexpensive screening for discontinuities, artificial minima and spurious forces. Adding an envelope to repair a source model belongs to a separately qualified model modification, because it changes checkpoint predictions. [Liu et al., BSCT, accepted ICML 2026](https://arxiv.org/abs/2602.04861).

**E19 — Qualify phonons and higher derivatives with displacement sweeps.**

Even ideal cubic Hermite interpolation is generally C1, not C2. Finite-difference force constants can therefore depend on the side of a knot in addition to amplifying force rounding. In the synthetic default-spline probe, one-sided radial curvature estimates differ by 0.0030692 at 2.53125 Å, versus a maximum exact-function difference of 3.2356e-5 over the same sampling offsets. At the 1.125 Å dimer knot, force-derived curvature changes from 0.2913847 to 0.2879433 eV/Å² as displacement shrinks from 1e-4 to 1e-6 Å; exact mode converges to 0.29181556. These are local diagnostics, not a phonon benchmark.

Compare exact radial evaluation, repaired C1 interpolation, C2 interpolation and GPU precision modes using displacement sizes from about 1e-2 to 1e-5 Å on representative crystals. Record Hessian asymmetry, acoustic sum-rule residuals, translational zero modes and phonon-frequency convergence before applying any symmetrization. Report unstable modes rather than projecting them away. For thermal conductivity, qualify third-order force constants separately. This turns the smoothness/property connection in eSEN into an application-specific numerical gate. Analytic higher derivatives remain unsupported by the current autograd wrapper; finite differences do not remedy that API contract. [eSEN](https://proceedings.mlr.press/v267/fu25h.html), [current wrapper](/home/louie/skunkworks/TurboMACE/python/turbomace/torch_op.py:19).

**E20 — Look for pressure bias hidden by reporting cadence.**

Kim, Fábián and Hummer demonstrate that missed interactions and pair-list update schedules can create pressure oscillations and anisotropic deformation in classical MD; sampling only at selected update phases can conceal the problem. This supplies a diagnostic for the earlier TurboMACE cache defects, not evidence that the same trajectory artifacts have already been observed here. [Neighbor List Artifacts in Molecular Dynamics Simulations, JCTC 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10720336/).

For a changing-cell trajectory, record all six independent stress components every step, rebuild events and the forced-rebuild reference. Condition errors on steps since the last rebuild; examine component means and spectra, then resample the same trace at several reporting cadences. After graph validity and stress derivatives pass, compare NPT density and cell-shape distributions with sufficient independent samples. A low average energy error is not an acceptance criterion for biased pressure. This strengthens E1/E11/E12 with a specific failure detector.

**E21 — Test the ensemble and optimize effective samples per second.**

Physical-validity tests examine kinetic-energy distributions, equipartition and probability ratios between ensembles, in addition to integrator convergence. A thermostat can hold the mean temperature near its target while other statistics remain wrong. [Merz and Shirts, PLOS ONE 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0202764).

Apply these tests when changing batching, refill or resident runners: compare kinetic-energy distributions per system and relevant subgroups; account for constraints and removed degrees of freedom; use nearby-temperature/pressure ensemble comparisons where applicable. Include timestep scaling, time reversal for reversible deterministic integrators, and scheduling changes at fixed simulation identities. Estimate autocorrelation and uncertainty with independent replicas or block analysis. Measure effective independent samples per second for the actual observable alongside atom-steps/s. This may reverse an apparent throughput win if a larger timestep or altered schedule reduces sampling quality. No new runner defect was demonstrated by this literature review.

**E22 — Promote two channels per thread into a measured JIT experiment.**

The generated forward/sender kernels assign one channel to each lane. A thread processing channels u and u+32 could reuse spline location, spherical harmonics and CG-times-harmonic terms. This idea already appears as untested work in the performance notes; it is an additional experiment in this audit, not a newly discovered repository idea. The previous unsuccessful edge-warp split tested a different mapping. [JIT mapping](/home/louie/skunkworks/TurboMACE/cpp/src/cuda/cuda_engine.cu:1763), [existing hypothesis and negative result](/home/louie/skunkworks/TurboMACE/PERF_NOTES.md:123).

Compare one, two and, only if register use permits, four channels per thread across width, degree, angular order and system size. Collect executed instructions, issue stalls, registers, spills, occupancy and L2/DRAM traffic; use unprofiled synchronized runs for final timing. The extra accumulators may eliminate reuse gains through spilling or reduced parallelism. A useful proposed screening threshold is at least 5% complete energy/force/stress improvement beyond measurement noise on a declared regime, with the same accuracy and capacity. Retain the existing path elsewhere. [NVIDIA Nsight Compute profiling guidance](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

**E23 — Prototype an exact edge-aligned SO(2) convolution.**

Rotating features into an edge-aligned frame sparsifies the angular coupling. The mathematical transformation can preserve the full convolution; paper-level asymptotic improvements do not establish a gain over TurboMACE's current low-order, channelwise specialized kernels. [Passaro and Zitnick](https://proceedings.mlr.press/v202/passaro23a.html).

Implement a one-operator reference prototype from the mathematics: rotate input irreps, apply the complete edge-frame coupling with the exported radial/path weights, rotate back. Retain every required magnetic order and parity; do not substitute an eSCN architecture. Compare outputs and vector-Jacobian products for features, radial weights and edge geometry, then full checkpoint energy/forces/stress. Include inversion, random rotations, near-axis directions and transitions in the rotation-coordinate convention. Sweep angular order, channel width and degree, accounting for rotations and their backward cost. Low-order models may lose. Start with standard radial convolution, then assess feature-dependent weights. [Current convolution specification](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/conv_host.hpp:2).

**E24 — Test the eligibility of Wigner-6j recoupling before implementing a backend.**

E2Former moves expensive angular work from edges to nodes using harmonic expansions and recoupling. Applying the idea here requires preserving per-path/channel radial weights and the receiver's actual cutoff neighborhood. Weighted neighbor aggregation still visits edges; its cost cannot simply disappear from an arbitrary MACE operator. [E2Former, revision 4](https://arxiv.org/html/2501.19216v4).

First derive one existing convolution with fixed exported weights and compare a CPU reference forward/backward. Track how normalized spherical harmonics become solid-harmonic expansions, including compensating radial powers; handle periodic image coordinates explicitly. Test numerical conditioning under translations, small radii and strain before timing. Then measure whether extra intermediate moments and weighted aggregations cost less than the removed contractions at realistic degree. Reject a rewrite that replaces a local neighbor sum with a global moment or changes radial dependence. Treat the paper's architectural speedups as motivation, not a prediction for this runtime. [Path and radial-weight structure](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/conv_host.hpp:46).

**E25 — Check tensor rank and parity before a grid contraction.**

The 2026 SCALE-CG preprint gives a contracted Clebsch–Gordan algorithm with O(L³) angular scaling at fixed canonical-polyadic rank. Its surface-curl term recovers antisymmetric channels unavailable to a plain scalar spherical-grid product. The fixed-rank condition and complete parity treatment are central to whether this can accelerate an existing exported model. [Bochkarev, Lysogorskiy and Drautz, revision 2](https://arxiv.org/html/2605.15073v2).

Begin with an offline eligibility study of actual convolution and symmetric-contraction tensors: inspect matricization ranks as lower bounds, attempt exact/tolerance-qualified factorizations, and estimate transform/intermediate memory. Proceed only if rank and angular order make the arithmetic plausible. Check all admitted parity combinations, normalization/basis conventions and operator derivatives before checkpoint timing. Truncating learned tensor rank changes the model even when equivariance survives; an approximate angular transform can also introduce equivariance error. Current small-L sparse contractions may remain cheaper. [Convolution tensors](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/conv_host.hpp:61), [symmetric contraction](/home/louie/skunkworks/TurboMACE/cpp/src/cpu/symcon_host.hpp:106).

**E26 — Amortize geometry across committees, then calibrate what disagreement means.**

Committee potentials motivate running several models on the same configuration for active learning and uncertainty estimates. The engine currently forms distances and spherical harmonics in each evaluation. Share graph topology, vectors and harmonic geometry among compatible models with matching species/order/cutoff conventions; keep learned radial functions and feature states model-specific. Compare serial, concurrently executed and shared-geometry committees of 2, 4 and 8 members, including memory and complete force cost. [Committee potentials, Schran et al. 2020](https://arxiv.org/abs/2006.01541), [geometry setup](/home/louie/skunkworks/TurboMACE/cpp/src/engine.cpp:165).

Evaluate uncertainty against held-out reference errors, including compressed structures, rare chemistry and distribution shifts; count high-error cases assigned low disagreement. Shared architectural bias can make an ensemble confidently wrong. Misspecification-aware work also demonstrates a cheaper MACE readout-corrector direction: a fixed representation with uncertainty in a linear correction. That is a different uncertainty model from independent full-network members and needs separate calibration and force-derivative cost accounting. Neither gives automatic out-of-distribution coverage. [Uncertainty quantification for misspecified MLIPs, 2025](https://www.nature.com/articles/s41524-025-01758-4).

**E27 — Repair atomic-energy reporting, then investigate heat-current derivatives.**

ASE lists energies as implemented but never populates that result: get_potential_energies raises PropertyNotImplementedError. Native CPU atomic energies are available and sum correctly in the probe; the earlier audit separately found CUDA silently omits requested node_energy. Populate supported results consistently or explicitly reject the request before advertising it. Test ordering, sum-to-total and energy scaling/offsets across interfaces. [Advertised properties](/home/louie/skunkworks/TurboMACE/python/turbomace/ase.py:13), [native atomic output](/home/louie/skunkworks/TurboMACE/cpp/src/engine.cpp:211).

For thermal transport, atomic energies alone are insufficient. Langer et al. derive heat flux for message-passing potentials whose dependencies extend beyond one local neighborhood. A possible native implementation would generalize the current all-ones energy-adjoint seed into weighted seeds and differentiate an appropriate unfolded energy moment. Derive the full periodic semi-local expression first; compare against an independent reference and finite-difference directional derivatives, then Green–Kubo convergence. Do not construct heat current from total virial alone or an arbitrary per-atom partition. [Heat flux for semi-local machine-learning potentials, PRB 2023](https://arxiv.org/abs/2303.14434), [current seed](/home/louie/skunkworks/TurboMACE/cpp/src/engine.cpp:225).

**E28 — Explore multiple time stepping only after measuring force timescales.**

The exporter already represents contributions from readouts and, when present, ZBL. Define an exact energy decomposition E_full = E_cheap + ΔE and its corresponding force decomposition. A first-layer readout plus short-range repulsion is one candidate cheap term when the checkpoint actually contains those contributions. Later layers are not automatically slower physical forces. [Exported energy terms](/home/louie/skunkworks/TurboMACE/python/turbomace/export/mace_export.py:488).

Measure residual-force spectra/autocorrelation and the independent cost of both gradients before trying rRESPA-style outer updates. Compare outer/inner step ratios 1, 2 and 4 against single-rate integration, including resonance, timestep stability, energy drift, distributions and transport observables. Count all force calls, graph checks and effective samples per second. An exact potential split does not make the discretized trajectory exact. This is an integrator research project with a potential throughput benefit, not a drop-in force-call optimization. [Tuckerman, Berne and Martyna, Reversible multiple time scale molecular dynamics, 1992](https://www.columbia.edu/cu/chemistry/groups/berne/papers/jcp_97_1990_1992.pdf).

**E29 — Distinguish charge conditioning from long-range electrostatic capability.**

A graph-level charge embedding changes local features; it does not by itself supply interactions between disconnected fragments. MACE-POLAR-1 adds explicit electrostatic induction and charge equilibration, while LES introduces learned long-range electrostatic augmentation. These are additional model families with trained parameters and derivative requirements. The current exporter's explicit class restrictions should remain until their full contracts are implemented. [MACE-POLAR-1](https://arxiv.org/abs/2602.19411), [LES augmentation](https://arxiv.org/abs/2507.14302), [export admission](/home/louie/skunkworks/TurboMACE/python/turbomace/export/mace_export.py:112).

Experiment with polar/charged fragment separation, changing total charge/spin, external-field response where supported, and periodic electrostatic conventions. Compare runtime parity to the source checkpoint separately from physical accuracy against an appropriate reference. If long-range chemistry matters, benchmark a properly trained electrostatic model as a black box before committing to exporter/backend support. Appending an arbitrary Coulomb correction to a local checkpoint can double-count learned interactions and does not preserve it.

**A useful numerical control.** Initial synthetic CPU checks gave separate/batched energy differences ≤2.22e-16 eV and force differences ≤6.66e-16 eV/Å; net force and molecular torque were near machine precision. Translating by [1,−2,3]×10⁹ Å changed exact forces by 3.1347e-8 eV/Å, versus 3.0613e-11 at a 10⁶ Å scale. This is expected conditioning from subtracting large coordinates, not evidence of broken mathematical translation invariance. For long trajectories, compare wrapped coordinates plus integer image counters with ever-growing unwrapped coordinates. Keep independent-system translation, rotation, permutation and batch-splitting tests in the qualification suite. [Coordinate subtraction](/home/louie/skunkworks/TurboMACE/cpp/src/engine.cpp:173).

**Suggested sequence.** Complete E15–E18 and the earlier neighbor/CUDA correctness work first. Run E19 for derivative-sensitive applications and E20–E21 before interpreting accelerated simulation results. In parallel, try E22 and a small E23 reference prototype. E24/E25 should begin as algebra/rank studies; E26–E29 should be selected by the intended scientific workload. Require improvements in the complete declared workload at the same numerical/scientific budget, including memory costs and repeated timing uncertainty.

**Reproducibility.** The preserved probes are [feature_contracts.py](/home/louie/skunkworks/TurboMACE/docs/audits/probes/feature_contracts.py), [spline_knots.py](/home/louie/skunkworks/TurboMACE/docs/audits/probes/spline_knots.py), [spline_curvature.py](/home/louie/skunkworks/TurboMACE/docs/audits/probes/spline_curvature.py), [cutoff_smoothness.py](/home/louie/skunkworks/TurboMACE/docs/audits/probes/cutoff_smoothness.py) and [geometry_invariants.py](/home/louie/skunkworks/TurboMACE/docs/audits/probes/geometry_invariants.py). Adjacent .txt files preserve their output. These are targeted diagnostic scripts, not added production tests. Run each from the repository root with the local environment, for example:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/turbomace-mpl .conda/dev/bin/python docs/audits/probes/spline_knots.py

At the time of these probes, the earlier full suite result was 154 passed and 36 skipped; this audit did not include fresh full-suite or GPU qualification. Subsequent implementation and validation results are linked above; the remaining performance variants require experiments and measurement.
