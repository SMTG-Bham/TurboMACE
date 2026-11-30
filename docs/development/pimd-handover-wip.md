---
orphan: true
---

# PIMD issue inventory

GitHub listed **10 open issues and 41 closed issues** on 29 November 2026: #529, #536 and #537 were closed with their water, umbrella and pimd + TI comparisons and #539 as not planned at its cost decision (on 27 November #140, #143, #524, #525, #526, #527 and #533 were closed with their qualification evidence). This inventory includes the nuclear quantum dynamics tracker, its methods in classical MD and vibrations, and the dedicated PIMD backend and benchmark issues. The statuses are those recorded on GitHub. The checks below describe the local implementation.

## Open issues

| Issue | Method | Implementation and evidence | Outstanding work or qualification |
| --- | --- | --- | --- |
| [#47](https://github.com/SMTG-Bham/TurboMACE/issues/47) | Nuclear quantum dynamics tracker | The guide covers native PIMD, PLUMED, umbrella sampling, metadynamics, rates and free energies. | Follow the method-specific qualifications below. |
| [#67](https://github.com/SMTG-Bham/TurboMACE/issues/67) | CUDA execution and multiple GPUs | MultiGPU distributes independent walkers, umbrella windows and whole exchange groups across CUDA devices. CPU-backed dispatch checks exercise walker identity, RNG, bias and restart. The single-device implementation supports CUDA graphs and speculative steps. The i-PI benchmark now reports correlation-aware kinetic-energy uncertainty and projected wall time to a target error, exercised on one RTX 4080 SUPER. | Done on two A100-PCIE-40GB (27 November): the two-device regression and restart pass, and 2–8 water walkers at 32 beads run 1.53–1.96 times as fast as on one GPU (`bench/pimd_multi_gpu.py`). Fewer host syncs (speculative chunks) and the half-step CUDA graphs are the defaults (`docs/performance.md`). Open: a whole-step graph including the force call for small systems (10 November comment) and an i-PI comparison on several GPUs. |
| [#135](https://github.com/SMTG-Bham/TurboMACE/issues/135) | PIGLET and single-bead GLE | Static PIGLET and single-bead MD GLE load fitted matrices and restore auxiliary momenta. The published six-bead fit reproduces harmonic position variance and kinetic energy to 0.27% over five frequencies. A one-bead coloured GLE reproduces the harmonic position and momentum variances from its coupled oscillator–bath covariance. A three-water CPU run exercised the fitted sampler and the 64-bead PILE reference. | Done on an A100 (27 November, `docs/guide/piglet.md`): six-bead PIGLET matches 64-bead PILE in V (−2.2 ± 1.5 meV/molecule) but is 7.7 ± 0.7 meV/molecule (2%) low in K_cv, so the water criterion is not met at P = 6; the single-bead quantum thermostat is 18% low in K. 29 November: the GLE4MD 8- and 12-bead fits give ΔK_cv −6.1 ± 0.7 and −2.0 ± 0.5 (ΔV −0.9 ± 1.5 and +5.3 ± 1.6) against 64 beads, so neither meets the criterion either; the 64-bead reference is itself ~2.3 low in K_cv (`bench/baselines/pimd-water-schemes-a100-2026-11-29/`). Open: whether PIGLET's 1-3% K_cv deficit is acceptable. |
| [#137](https://github.com/SMTG-Bham/TurboMACE/issues/137) | Ring-polymer contraction | Dispersion and polar corrections run on contracted paths. A polar finite-difference check verifies the expanded force and dipole. On three fixed 32-bead water paths, 16 D3 beads reduced the kinetic discrepancy to 0.069–0.072 meV per molecule, from 0.111–0.157 with eight. | For 32-bead water the archived D3 run found a kinetic bias of 0.246 ± 0.024 meV per molecule at four contracted beads. An A100 equilibrium comparison (eight paired 2 ps walkers, 27 November) found 16 contracted D3 beads consistent with full D3 in K_cv (+0.085 ± 0.095 meV/molecule), potential and RDFs at 1.77× the speed; four beads again resolved a K_cv increase (+0.141 ± 0.138). 29 November: 8 contracted beads give ΔK_cv +0.101 ± 0.100, ΔV +1.17 ± 2.13, no RDF bin after Bonferroni, at 3.18× (`bench/baselines/pimd-water-contraction-a100-2026-11-29/`): every setting from 4 to 16 beads shifts K_cv by about +0.1 meV/molecule (0.03%). Open: whether that shift meets the issue's criterion. |
| [#269](https://github.com/SMTG-Bham/TurboMACE/issues/269) | AMD/HIP PIMD | The HIP qualification runner builds CPU reference paths and compares reordered and microbatched bead forces, energies and derived estimators. The CPU runner reproduces the uninterrupted bead paths, momenta, kinetic energies and logs from a midpoint checkpoint bit for bit. | Run the host-batch comparison on physical AMD hardware. Resident PIMD still requires GPU neighbour lists (#253), MD support (#256), and end-to-end AMD dynamics and restart checks. |
| [#373](https://github.com/SMTG-Bham/TurboMACE/issues/373) | Economised path integrals | Eco water sweeps now separate setup and step costs and report per-observable sampling efficiency and RDF uncertainty. The runner accepts prepared periodic water and ice structures, checks two reference bead counts and resumes interrupted cases. A short trained-model run exercised the sweep. | 300 K water on an A100 (27 November): Eco at 16 beads is 4.9/5.0 meV/molecule (V/K_cv) below 64-bead Trotter, against 23.8/26.5 for Trotter, at the same cost per step; at 32 beads Eco and Trotter are within 2–5 meV. Report with memory: `bench/baselines/pimd-water-schemes-a100-2026-11-27/`. 29 November: a 128-bead reference shows 64 beads 2.26 ± 0.35 low in K_cv; against it 16 Eco beads give ΔK_cv −7.4 ± 0.3. Cutoff 3500/4000/4500 cm⁻¹ at 16 beads: ΔK_cv −6.5/−5.0/−3.2 (vs 64). 32 Eco beads pass 5 meV against 128 at 300 K (2.6) and 250 K (4.9), where 64 Trotter beads do not. Open: ice, and a reference demonstrably converged at 250 K. |
| [#528](https://github.com/SMTG-Bham/TurboMACE/issues/528) | Isotope free energies, fractionation and exchange | TD and scaled-coordinate FEP support normalized fourth-order weights and grouped-site ratios. Scaled estimates include the contracted sampling potential. Fixed-path mass weights agree with i-PI to 0.1% at a mass ratio of 1.1. The paired estimators share bead evaluations and report actual cost, uncertainty and effective sample counts. At four beads, single-H water fractionation from both estimators agreed with independent mass integration within 1.5 combined sampling errors. | Converge liquid–vapour H/D fractionation. In the short 32-bead run, pooled TD weights yielded only about six effective frames out of 108 in each phase. The tracker parked spring-only swaps after acceptance fell from 0.10 to 0.03 to zero at 8, 16 and 32 beads. |
| [#532](https://github.com/SMTG-Bham/TurboMACE/issues/532) | Adaptive quantum thermal bath | The 128-bead PILE reference matches the quantum solution of a resonant two-mode model. At one adaptive setting both mode energies agree within two standard errors. The probability of separation below 0.3 Å is 0.565 ± 0.008 versus 0.525 for the quantum reference. A finite-friction correction brings it to 0.554 ± 0.008. The guide records the 32-water overhead. | The distribution remains biased. A paired uncoupled-oscillator control shows errors in opposite directions from the harmonic bath and its response to coupling. |
| [#534](https://github.com/SMTG-Bham/TurboMACE/issues/534) | Te-PIGS centroid potentials | The exporter writes centroid force corrections for force matching. Classical dynamics with an exported and fitted harmonic correction reproduces the analytic centroid distribution. A separate low-variance estimator labels the conditional force at a specified bead. An end-to-end two-water smoke check fitted a one-epoch MACE correction, exported it and ran an NVE spectrum. | Train and validate a production correction on independent water data, compare spectra with TRPMD, and quantify transfer across state points. |
| [#535](https://github.com/SMTG-Bham/TurboMACE/issues/535) | Crystal Helmholtz and Gibbs free energies | A harmonic reference, classical anharmonic integration and mass integration form a restartable fixed-volume workflow. Isotropic pressure uses an integral over a finite grid of such volumes. Harmonic and quartic checks use independent references. A two-phase comparison normalizes each cell per molecule and checks the volume-grid limits and spacing against an analytic phase pair. | Compare benzene polymorphs with a trained model, converging volume grid, beads, quadrature and sampling. |

The instantaneous water comparisons for #524, #525, #527 and #528 use identical, noncollapsed i-PI configurations from one water molecule in a periodic cell, with oxygen either mobile or fixed. This checks instantaneous estimator formulas independently of the sampler. Separate i-PI and TurboMACE trajectories now also check the kinetic tensor of one water molecule and the energies of a constrained harmonic system. Independent periodic-water runs also check pressure at 32 beads. The short Cu/H and Eco runs check execution, constraints, restart and reporting. They do not estimate converged production observables.

Methods, units and reproducible checks are in the [PIMD guide](../guide/pimd.md), [accuracy results](../accuracy.md), [crystal free-energy guide](../guide/crystal-free-energy.md) and [vibrations guide](../guide/vibrations.md). The [HIP qualification procedure](../guide/hip-runtime-preparation.md) records the AMD prerequisites.

The initial backlog integration passed 211 CPU tests in 42.92 seconds with one compute thread. It covered the changed methods, legacy PIMD restarts, existing MD golden trajectories, local i-PI comparisons and real PLUMED exchange.

The ten-issue follow-up passed 100 integrated CPU tests, including independently sampled i-PI comparisons and the PLUMED umbrella workflow. A physical RTX 4080 SUPER passed three additional checks covering tiled bead-force parity, CPU/CUDA exchange parity, and fixed-atom window exchange across CUDA graph replay and checkpoint restart. The HTML documentation built with Sphinx warnings treated as errors. The open hardware and production comparisons are listed by issue above.

The subsequent twelve-issue follow-up passed 128 targeted CPU tests across the main regression run,
the isotope and PLUMED suite, benchmark device-selection tests, and the two independent i-PI checks for periodic-water pressure
and the harmonic Suzuki–Chin sampler. Short single-GPU runs exercised the kinetic-energy error
projection and measured the fixed-cell pressure cost on an RTX 4080 SUPER.

## Closed issues

| Issue | GitHub title |
| --- | --- |
| [#58](https://github.com/SMTG-Bham/TurboMACE/issues/58) | PIMD stage 0: units, ring-polymer state and bead force adapter |
| [#59](https://github.com/SMTG-Bham/TurboMACE/issues/59) | PIMD stage 1: normal-mode PILE-L, isotope masses, estimators and checkpoints |
| [#60](https://github.com/SMTG-Bham/TurboMACE/issues/60) | PIMD stage 2: PLUMED centroid bias adapter |
| [#61](https://github.com/SMTG-Bham/TurboMACE/issues/61) | PIMD stage 2: batched umbrella windows and WHAM/MBAR centroid PMF |
| [#62](https://github.com/SMTG-Bham/TurboMACE/issues/62) | PIMD stage 3: restricted well-tempered metadynamics with coordinated restart |
| [#63](https://github.com/SMTG-Bham/TurboMACE/issues/63) | PIMD stage 4: RPMD and TRPMD |
| [#64](https://github.com/SMTG-Bham/TurboMACE/issues/64) | PIMD stage 4: isotope free energies by mass thermodynamic integration |
| [#65](https://github.com/SMTG-Bham/TurboMACE/issues/65) | PIMD stage 4: isotropic path-integral NPT |
| [#66](https://github.com/SMTG-Bham/TurboMACE/issues/66) | PIMD stage 4: RPMD rate constants and ring-polymer instanton rates |
| [#95](https://github.com/SMTG-Bham/TurboMACE/issues/95) | PIMD: align pimd's arguments and results with turbomace.md before stage 4 |
| [#96](https://github.com/SMTG-Bham/TurboMACE/issues/96) | PIMD: restart after a failed walker breaks per-walker biases and loses the walker's state |
| [#97](https://github.com/SMTG-Bham/TurboMACE/issues/97) | PIMD: pimd silently ignores ASE constraints and input momenta |
| [#98](https://github.com/SMTG-Bham/TurboMACE/issues/98) | PIMD: argument checks for masses, temperature, max_atoms, checkpoint options, restraints and windows |
| [#99](https://github.com/SMTG-Bham/TurboMACE/issues/99) | PIMD umbrella: resume and analyse from the run directory alone |
| [#100](https://github.com/SMTG-Bham/TurboMACE/issues/100) | PIMD: PlumedBias default log files collide when inputs share a directory |
| [#101](https://github.com/SMTG-Bham/TurboMACE/issues/101) | PIMD: trim turbomace.pimd's top-level namespace to the user API |
| [#102](https://github.com/SMTG-Bham/TurboMACE/issues/102) | PIMD output: trajectories across restarts and on disk, a callback, replica averages |
| [#136](https://github.com/SMTG-Bham/TurboMACE/issues/136) | PIMD: Takahashi-Imada reweighted estimators for faster convergence in P |
| [#138](https://github.com/SMTG-Bham/TurboMACE/issues/138) | PIMD: one centroid-based neighbour list shared by all beads |
| [#139](https://github.com/SMTG-Bham/TurboMACE/issues/139) | PIMD: Cayley-modified free ring-polymer step for larger timesteps |
| [#140](https://github.com/SMTG-Bham/TurboMACE/issues/140) | PIMD: polar models (per-bead charges and dipoles) |
| [#141](https://github.com/SMTG-Bham/TurboMACE/issues/141) | PIMD: TRPMD vibrational spectra (power and infrared) |
| [#142](https://github.com/SMTG-Bham/TurboMACE/issues/142) | PIMD isotopes: free-energy perturbation estimator, TI restarts and a molecular example |
| [#143](https://github.com/SMTG-Bham/TurboMACE/issues/143) | PIMD: ring-polymer instanton rates (split from #66) |
| [#144](https://github.com/SMTG-Bham/TurboMACE/issues/144) | PIMD: checkpoints and restarts for rpmd, rpmd_rate, isotope_free_energy and freeze_centroid |
| [#145](https://github.com/SMTG-Bham/TurboMACE/issues/145) | PIMD: i-PI socket client backed by TurboMACE |
| [#146](https://github.com/SMTG-Bham/TurboMACE/issues/146) | PIMD: liquid-water qualification |
| [#147](https://github.com/SMTG-Bham/TurboMACE/issues/147) | PIMD: merge main into pimd and open the pull request |
| [#367](https://github.com/SMTG-Bham/TurboMACE/issues/367) | A100: rerun the polar and path-integral MD benchmarks and archive them |
| [#368](https://github.com/SMTG-Bham/TurboMACE/issues/368) | PIMD water: rerun the throughput and i-PI comparison and archive them |
| [#524](https://github.com/SMTG-Bham/TurboMACE/issues/524) | PIMD: centroid-virial pressure and stress estimators |
| [#525](https://github.com/SMTG-Bham/TurboMACE/issues/525) | PIMD: per-atom centroid-virial kinetic-energy tensor |
| [#526](https://github.com/SMTG-Bham/TurboMACE/issues/526) | PIMD: replica exchange (temperature ladder and umbrella windows) |
| [#527](https://github.com/SMTG-Bham/TurboMACE/issues/527) | PIMD: fixed atoms (FixAtoms) and a fixed centroid centre of mass |
| [#530](https://github.com/SMTG-Bham/TurboMACE/issues/530) | PIMD: PILE-G, global stochastic rescaling of the centroid |
| [#531](https://github.com/SMTG-Bham/TurboMACE/issues/531) | PIMD spectra: deconvolution of thermostat broadening |
| [#533](https://github.com/SMTG-Bham/TurboMACE/issues/533) | PIMD: harmonically mapped averaging estimators for crystals (energy and heat capacity) |
| [#536](https://github.com/SMTG-Bham/TurboMACE/issues/536) | PIMD: kinetic isotope effects by mass perturbation of umbrella windows (29 November: umbrella 5.48 ± 0.11 at 64 beads matches constrained 5.5 ± 0.15) |
| [#537](https://github.com/SMTG-Bham/TurboMACE/issues/537) | Vibrations: stochastic self-consistent harmonic approximation (SSCHA) (29 November: SSCHA vs pimd + TI vs exact on the quartic crystal) |
| [#529](https://github.com/SMTG-Bham/TurboMACE/issues/529) | PIMD: Suzuki-Chin fourth-order path integrals (29 November: against a 128-bead reference only Eco and Suzuki–Chin at 32 beads pass 5 meV/molecule, Eco at half the cost; Suzuki–Chin is cheapest without weights at 5-6 meV, 16 beads) |
| [#539](https://github.com/SMTG-Bham/TurboMACE/issues/539) | PIMD spectra: on-the-fly elevated-temperature centroid dynamics (not planned: stopped at its cost decision, A100 7–13× corrected MD) |
