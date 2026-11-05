# Molecular dynamics

`turbomace.md.md` runs molecular dynamics for many structures at once on the model's device: NVE, NVT with a Langevin (BAOAB or G-JF), Bussi, Andersen, Berendsen or Nose-Hoover chain thermostat, or NpT with a thermostat and stochastic cell rescaling, the Martyna-Tobias-Klein barostats, the Melchionna barostat, a Langevin piston (or, to equilibrate, the Berendsen barostat), optionally with constraints (fixed atoms, rigid bonds by RATTLE, ...). Like {doc}`relax`, it drives the engine directly, without torch-sim or ASE, and needs torch.

The dynamics is an ensemble object built from a thermostat and a barostat, each configured with its own arguments:

```python
import turbomace as tm
from turbomace.md import md, NVE, NVT, NPT, Langevin, Bussi, CRescale

model = tm.load("model.tmace", device="cuda", precision="fp32")
replicas = [atoms.copy() for _ in range(64)]                   # independent replicas of one structure
results = md(replicas, model, ensemble=NVT(Langevin(friction=0.01)), temperature=300, timestep=1.0, steps=10_000)
npt = md(replicas, model, ensemble=NPT(Bussi(tau=100), CRescale(pressure=0, compressibility=0.006, tau=500)))
for r in results:
    print(r.log["temperature"][-1], r.energy, r.atoms.get_velocities().shape)
```

Each result holds the final `ase.Atoms` with velocities and a `SinglePointCalculator` (final energy, forces and, for fully periodic structures, the potential stress), a `log` array, optional `trajectory` frames, `energy`, `failed` and `steps`. Results come back in input order; a single `ase.Atoms` (instead of a list) gives a single result. Positions are not wrapped into the cell.

## Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `ensemble` | `NVT(Langevin(friction=0.01))` | `NVE()`, `NVT(thermostat)` or `NPT(thermostat, barostat)` (see below) |
| `temperature` | `300` | Target temperature (K), one value or one per structure. It also sets the Maxwell-Boltzmann velocities of structures that carry none |
| `timestep` | `1.0` | Time step (fs) |
| `steps` | `1000` | Number of steps |
| `seed` | `0` | Seed of the initial velocities (per structure) and the thermostat noise (per batch) |
| `structure_ids` | `0 .. n-1` | Id of each structure's initial-velocity stream (`default_rng([seed, id])`); `MultiGPU.md` passes global ids so a structure gets the same velocities on any GPU |
| `fix_com` | `True` | Remove each structure's centre-of-mass momentum from the initial velocities and after every Langevin noise step, and keep it zero through Andersen collisions; the temperature then counts `3n - 3` degrees of freedom |
| `skin` | `0.5` | Verlet skin (Å) of the neighbour list |
| `max_atoms` | auto | Atom budget of a batch. On CUDA it is estimated from free device memory and halved after an out-of-memory error; on the CPU it is 4096 |
| `max_systems` | unlimited | Cap on the structures in a batch (`1` runs them one at a time) |
| `log_interval` | `10` | Log every this many steps (and the first and last step) |
| `trajectory_interval` | `0` | Keep the positions every this many steps (`0`: none) |
| `callback` | | Called with an `MDFrame` (step, structure indices, energies, temperatures, pressures of one batch) at every log step; each call costs one host synchronisation |
| `return_stats` | `False` | Also return counters: steps, atom-steps, rebuilds, host syncs, batches, wall time |
| `noise` | `"auto"` | Thermostat random numbers: `"torch"` (one generator per batch), `"hash"` (counter-based: from the seed, the atom and the step, so independent of batching and of the number of GPUs) or `"auto"` (`"torch"`, and `"hash"` with `domains`) |
| `domains` | `None` | Run one structure over many GPUs (see below): `"auto"`, `(px, py, pz)` or a `turbomace.dd.Grid` |
| `gather` | `"auto"` | With `domains`: gather the final structure and trajectory frames on every rank (`"auto"`: up to 20 million atoms) |
| `checkpoint_dir`, `checkpoint_interval` | | With `domains`: checkpoint every `checkpoint_interval` steps and at the end (one file per rank, plus `ensemble.json` with `ensemble.to_dict()` and the components' per-system state); if the directory already holds a checkpoint the run resumes from it and runs to `steps` in total, so the same call can be repeated job after job. `turbomace.md.checkpoint_ensemble(dir)` returns the saved ensemble; resuming with a different one warns |
| `trajectory_dir` | | With `domains`: write the frames to one file per rank (`turbomace.dd.traj.read_frames` gathers them) instead of gathering them |
| `balance` | | With `domains`: balance the domains by work at the start and whenever the measured imbalance passes this threshold at a rebuild (e.g. `1.1`) |
| `constraints` | `"auto"` | Constraints and restraints (see below): `"auto"` converts each structure's `atoms.constraints`, `None`/`[]` uses none, a list applies to every structure, a list of lists gives one per structure |

Units are ASE's for the structures and results (Å, eV, amu; velocities in Å per ASE time unit, as `Atoms.get_velocities`). Structures that carry momenta keep their velocities (minus the centre-of-mass motion with `fix_com`); the others get Maxwell-Boltzmann velocities at their temperature, drawn from `seed` and their index (or `structure_ids`), so they do not depend on batching.

The `log` is a structured array with the fields `step`, `energy` (potential, eV), `kinetic` (eV), `temperature` (K), `pressure` (GPa, including the kinetic term; NaN unless the structure is periodic in all three directions), `volume` (Å³, NaN unless periodic) and `conserved` (eV): the potential plus kinetic energy plus the energy of the thermostat's and barostat's extended variables (`Component.energy`). NVE, the Nose-Hoover chain and the MTK barostats with a deterministic particle chain conserve it up to the integration error, so its drift measures the time step's accuracy; for the stochastic methods, which have no extended variables, it is just `energy + kinetic`. The virial is computed only on log steps.

Batch limits (`max_atoms`, `max_systems`) must be positive integers or `None`.
`steps` and `trajectory_interval` must be nonnegative integers, and `log_interval`
must be a positive integer. Invalid values, including NaN and infinity, raise
`ValueError` before the simulation starts. The ensemble and component classes check their
own arguments when they are constructed (`ValueError` for a non-positive or non-finite time
constant, friction or compressibility, a non-finite pressure, a barostat in `NVT`, ...), and
`NPT` rejects a structure that is not periodic in all three directions. The strings of the
earlier API (`ensemble="nvt_langevin"`) raise `ValueError`; the keywords `friction`, `tau`,
`pressure`, `compressibility`, `tau_p` and `barostat` are gone (they are the classes' arguments).

## Ensembles, thermostats and barostats

| Class | Arguments (units) | Method |
| --- | --- | --- |
| `NVE()` | | velocity Verlet |
| `NVT(thermostat)` | | velocity Verlet with a thermostat |
| `NPT(thermostat, barostat)` | | velocity Verlet with a thermostat and a barostat; fully periodic structures |
| `Langevin(friction=0.01)` | friction (1/fs) | BAOAB Langevin dynamics |
| `Bussi(tau=100)` | time constant (fs) | stochastic velocity rescaling |
| `Berendsen(tau=100)` | coupling time (fs) | weak-coupling velocity scaling (not canonical: for equilibration) |
| `NoseHooverChain(tau=100, chain_length=3, n_respa=1, n_yoshida=3)` | time constant (fs); thermostats per chain; multiple-time-step cycles of the chain per half step; Suzuki-Yoshida order (1, 3, 5 or 7) | deterministic, time-reversible Nose-Hoover chains with a conserved quantity (logged as `conserved`) |
| `Andersen(collision_frequency=0.01)` | collision rate per atom (1/fs) | stochastic collisions: after each step every atom collides with probability `1 − exp(−ν Δt)` and takes a Maxwell-Boltzmann velocity |
| `CRescale(pressure=0, compressibility=0.45, tau=1000, anisotropic=False)` | pressure (GPa), the barostat's estimate of the isothermal compressibility (1/GPa; water 0.45, solids about 0.005-0.03), time constant (fs) | stochastic cell rescaling, isotropic (the cell keeps its shape) or anisotropic (all cell lengths and angles fluctuate under the hydrostatic target). Any positive compressibility samples the right ensemble; with `tau` it sets how fast the volume relaxes |
| `GJF(friction=0.01)` | friction (1/fs); `friction * timestep < 2` | Langevin dynamics with the Grønbech-Jensen-Farago integrator (BAOAB with a Padé friction factor; the particle integrator of `LangevinPiston`) |
| `Contour(ContourExploration(energy_target=None, maxstep=0.5, angle_limit=20, parallel_drift=0.1, potentiostat_step_scale=None))` | target potential energy (eV; `None`: each structure's starting energy), largest step (Å, the norm of the whole structure's displacement), angle limit (degrees), random drift fraction, potentiostat scale (`None`: `1.1 + 0.6 × parallel_drift`) | energy contour exploration (not dynamics: the atoms walk along the iso-energy surface; the counterpart of ASE's `ContourExploration`) |
| `VECLangevin(friction=0.01)` | friction (1/fs); `friction * timestep < 1` | Langevin dynamics with the second-order non-splitting scheme of Vanden-Eijnden and Ciccotti (the counterpart of ASE's `Langevin`; prefer `Langevin`) |
| `BerendsenBarostat(pressure=0, compressibility=0.45, tau=1000, mode="isotropic")` | pressure (GPa), compressibility (1/GPa), coupling time (fs), `"isotropic"`, `"orthorhombic"` or `"anisotropic"` | weak-coupling scaling of coordinates and cell towards the target pressure (not isothermal-isobaric: for equilibration) |
| `IsotropicMTK(pressure=0, tau=1000, chain_tau=None, chain_length=3, chain_steps=1)` | pressure (GPa), barostat time constant (fs; barostat mass `W = (N_f + 3) kT tau²`), time constant of the barostat's Nose-Hoover chain (fs; `None`: `tau`), thermostats in that chain, chain sub-steps per half step | Martyna-Tobias-Klein barostat, isotropic: deterministic, time-reversible, with a conserved quantity |
| `MTK(pressure=0, tau=1000, chain_tau=None, chain_length=3, chain_steps=1)` | as `IsotropicMTK`; mass `W_g = (N_f + 3) kT tau² / 3` | Martyna-Tobias-Klein barostat, fully flexible cell (symmetric cell momentum: no rotation) |
| `MaskedMTK(mask=(False, False, True), pressure=0, tau=1000, chain_tau=None, chain_length=3, chain_steps=1)` | `mask`: the cell axes (rows) whose length fluctuates; the rest as `MTK` | MTK with restricted cell degrees of freedom (slabs, interfaces); each active axis must be orthogonal to the other two cell vectors |
| `MelchionnaThermostat(tau=25)` | thermostat time τ_T (fs) | the Nosé-Hoover friction of the Melchionna equations, `dζ/dt = (T/T₀ − 1)/τ_T²`; deterministic, with a conserved quantity |
| `Melchionna(pressure=0, compressibility=0.01, tau=75, mask=None)` | pressure (GPa), the barostat's estimate of the isothermal compressibility (1/GPa, sets the barostat mass), barostat time τ_P (fs), `mask`: which strain components may change (three 0/1 values for the axes, or a symmetric 3x3 0/1 array) | Melchionna NpT: Hoover-type deterministic barostat on a triangular cell (six cell components fluctuate, the input orientation is kept) |
| `LangevinPiston(pressure=0, compressibility=0.45, tau=1000, friction=0.005, anisotropic=False)` | pressure (GPa), the barostat's estimate of the isothermal compressibility (1/GPa; sets the piston mass only), piston oscillation period (fs), piston friction (1/fs; `friction * timestep < 2`) | Langevin piston with the G-JF discretisation, on the volume (the cell keeps its shape) or on the three cell lengths (`anisotropic=True`: angles fixed, an orthorhombic cell stays orthorhombic). Pair it with `GJF` |

Every class has a `repr` that is its constructor call and round-trips through `to_dict()` and
`turbomace.md.ensemble_from_dict`. The methods are written from the papers:

- **NVE**: velocity Verlet, Swope, Andersen, Berens and Wilson, J. Chem. Phys. 76, 637 (1982). It matches ASE's `VelocityVerlet` step for step.
- **Langevin**: the BAOAB splitting of Leimkuhler and Matthews, Appl. Math. Res. Express 2013, 34 (2013), with the exact Ornstein-Uhlenbeck step `v ← c₁ v + √((1 − c₁²) kT/m) ξ`, `c₁ = exp(−γ Δt)`.
- **Bussi**: velocity Verlet followed by stochastic velocity rescaling, Bussi, Donadio and Parrinello, J. Chem. Phys. 126, 014101 (2007), eq. A7. The chi-square variate is a sum of squared normals, so it is exact for any number of degrees of freedom.
- **Berendsen**: velocity Verlet followed by the weak-coupling rescaling `λ = √(1 + (Δt/τ)(T₀/T − 1))`, Berendsen, Postma, van Gunsteren, DiNola and Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11. The temperature relaxes to `T₀` with time constant `τ`, but the kinetic-energy fluctuations are suppressed, so it does not sample the canonical ensemble.
- **Andersen**: velocity Verlet with stochastic collisions with a heat bath, Andersen, J. Chem. Phys. 72, 2384 (1980), constant-temperature method: each atom collides as a Poisson process of rate `ν`, so after each step it collides with probability `1 − exp(−ν Δt)`, independently of the other atoms, and its velocity is replaced by one drawn from the Maxwell-Boltzmann distribution at `T₀`. It samples the canonical ensemble for any `ν`; the dynamics between collisions is Newtonian, but the collisions decorrelate the velocities, so transport coefficients depend on `ν`. With `fix_com` each structure's total momentum stays zero: the colliding atoms of a structure take fresh Maxwell-Boltzmann velocities shifted by one common vector that restores their total momentum, which is the Maxwell-Boltzmann distribution conditioned on the other atoms and zero total momentum (a heat-bath update of the colliding atoms, our extension of Andersen's collision to fixed momentum). It keeps the zero-momentum canonical distribution with `3n − 3` degrees of freedom exact, where removing the centre-of-mass velocity after plain collisions would cool small systems by a relative `O(1/n)` (about 13% for 4 atoms colliding often). With `fix_com=False` the collisions are Andersen's. The collision decisions and new velocities follow `noise` (counter-based with `"hash"`, so they do not depend on batching or on the number of GPUs).

- **GJF**: the Verlet-type Langevin integrator of Grønbech-Jensen and Farago, Mol. Phys. 111, 983 (2013) (arXiv:1212.1244), eqs. 19-20: `r(n+1) = r(n) + b Δt v(n) + b Δt²/(2m) f(n) + b Δt/(2m) β(n+1)`, `v(n+1) = a v(n) + Δt/(2m) (a f(n) + f(n+1)) + (b/m) β(n+1)`, with `b = 1/(1 + γΔt/2)`, `a = (1 − γΔt/2) b` (their eqs. 16 and 21) and one Gaussian `β` of variance `2 m γ kT Δt` per degree of freedom and step. In the velocity-Verlet skeleton it acts after the first half kick (the drift velocity becomes `u = b (v + Δt f/(2m) + β/(2m))`) and after the second half kick (the velocity is corrected by `u − (v + Δt f/(2m))`, kept between the two as in-step scratch state). Its configurational sampling is exact for harmonic forces at any stable time step (their Sec. III.B); the on-site velocities are not: their kinetic temperature is `1 − (ΩΔt)²/4` of the target for a mode of frequency Ω, so at large time steps the logged `temperature` reads low and configurational measures are the ones to judge (`tests/test_md_gjf.py`: harmonic springs at ΩΔt = 1 give the exact potential energy and 0.75 of the kinetic energy; Lennard-Jones argon at 60 K keeps its configurational temperature within 3% at 5 and 20 fs). The step is algebraically BAOAB with `c₁ = a` (the Padé form) instead of `exp(−γΔt)`: `(1 + a)/2 = b` and `1 − a² = 2γΔt b²`, so the G-JF drift equals BAOAB's two half drifts around its O step and its end-of-step velocity equals BAOAB's, for the same normals. `GJF(friction=γ)` therefore samples exactly as `Langevin(friction=−ln(a)/Δt)` (with `noise="hash"` the two trajectories agree to rounding, `tests/test_md_gjf.py`), and it does not improve the configurational sampling of the existing BAOAB thermostat: on Lennard-Jones argon at 60 K both give a configurational temperature of 60.2, 59.9 and 59.7 K (±0.4-0.9 K) at 10, 30 and 40 fs, with on-site kinetic temperatures of 60.4, 58.6 and 57.3 K. `GJF` exists as the particle integrator of `LangevinPiston`, whose position update scales the whole drift of a step, which BAOAB splits around its O step.

- **VECLangevin**: the second-order (weak) Langevin integrator of Vanden-Eijnden and Ciccotti, Chem. Phys. Lett. 429, 310 (2006), which ASE's `Langevin` also is a variant of (#45, item 8). With `σ = √(2γkT/m)` and two independent normals `ξ`, `η` per degree of freedom and step: `A = Δt²/2 (f(n)/m − γ v(n)) + σ Δt^(3/2) (ξ/2 + η/(2√3))`, `x(n+1) = x(n) + Δt v(n) + A`, `v(n+1) = v(n) + Δt/2 (f(n) + f(n+1))/m − Δt γ v(n) + σ √Δt ξ − γ A`. In the velocity-Verlet skeleton it sets the drift velocity `v(n) + A/Δt` after the first half kick and adds the stored correction after the second, like `GJF` (in-step scratch state; `η` has its own counter-based stream with `noise="hash"`). `tests/test_md_vec.py` checks one step against these equations with the same normals, harmonic springs at `ΩΔt = 0.2` (potential and kinetic energy within 2% of `kT/2`), argon at 60 K, batching invariance, and ASE's `Langevin` at 0 K (deterministic, black box): the position updates differ by `(γΔt)² Δt v/8` per step, a term of third order beyond either scheme's order, so the trajectories agree to 3e-5 Å over 40 steps but not to rounding. BAOAB (`Langevin`) samples configurations better at large time steps; this scheme is for parity.

- **Contour** (`ContourExploration`): energy contour exploration with potentiostatic kinematics, Waters and Rondinelli, arXiv:2103.08054 (2021), Algorithm 1 (#45, item 8). There is no time step or temperature: each step every structure (its `3n` coordinates as one vector) moves along the iso-energy surface. With `N = F/|F|`, the tangent `T` (the previous step without its `N` component; the initial velocities on the first step) and the curvature `κ = |dN/ds|` from the change of `N` over the previous step, the step length is `s = min(√(2 − 2cos φ)/κ, maxstep)` (their eq. 6; on the first step, with no curvature yet, `maxstep/4`, our choice), of which the potentiostat takes `s_⊥ = α (U − U_target)/|F|` along the advanced normal (eq. 1) and the rest goes `√(1 − β²)` along the contour, `dr_∥ = (s_∥ − s_∥³κ²/6) T + (s_∥²κ/2) N` (eq. 3), and `β` into a random direction orthogonal to both (eq. 7). The step is applied as the MD drift, so constraints, neighbour lists, trajectories and logs work as usual; with `fix_com` the tangent and random directions carry no net translation. The logged `kinetic` and `temperature` describe the step per unit MD time and mean nothing physically; `energy` is the potential energy. Single device only (not `domains=`). Tests (`tests/test_md_contour.py`): on harmonic springs, whose contours are hyperspheres, the walk keeps the radius to 4e-5 (10°) and 3e-3 (30°) relative with steps of 0.99-1.00 of the predicted chord and travels around the sphere; on Lennard-Jones argon the potential energy stays within 5e-3 eV (32 atoms) of the start, and a new target is reached by the potentiostat; batching invariance with `noise="hash"`. ASE's documentation for its parameter names and defaults could not be read, so the defaults here follow the paper's guidance (angle limit below 30°, drift 0.1-0.2, `α = 1.1 + 0.6 β`).

- **NoseHooverChain**: Nose-Hoover chains, Martyna, Klein and Tuckerman, J. Chem. Phys. 97, 2635 (1992), as restated by Martyna, Tuckerman, Tobias and Klein, Mol. Phys. 87, 1117 (1996) (MTTK) in eqs. 1-2, and integrated with MTTK's reversible Trotter factorisation, eqs. 24-29 and 35. Every structure has its own chain of `M = chain_length` thermostats with masses `Q₁ = N_f kT τ²`, `Qⱼ = kT τ²` (`j > 1`; MTTK Sec. 2.5, with `τ = 1/ω`); the step is half a step of the chain, velocity Verlet, half a step of the chain (`PRE_STEP` and `POST_STEP`). Each chain half step is split into `n_respa` cycles and the `n_yoshida` Suzuki-Yoshida weights (MTTK eq. 29; the 7-weight set is solution A of Yoshida, Phys. Lett. A 150, 262 (1990), Table 1); a substep updates the chain momenta from the end of the chain to the first, moves the `ξⱼ`, scales the velocities by `exp(−δ p₁/Q₁)`, and updates the momenta back. The conserved quantity `H' = E + K + Σ pⱼ²/(2Qⱼ) + N_f kT ξ₁ + kT Σ_{j>1} ξⱼ` (MTTK eq. 2) is logged as `conserved`. The chain variables (`xi`, `p_xi`, one row per structure) live on the device as component state, so they follow requeued batches and are written to the `domains` checkpoints; the only reduction over atoms is the kinetic energy. `tests/test_md_nhc.py` checks the conserved quantity (bounded, error ∝ Δt²), time reversibility, batching invariance, the canonical (Gamma) kinetic-energy distribution and the kinetic-energy moments against ASE's `NoseHooverChainNVT` on Lennard-Jones argon. A temperature of 0 K is rejected (the masses would vanish). The `domains` path (the chain over eight ranks, its `conserved` log and a checkpoint resume) has a case in `tests/test_md_domains.py`, which needs two GPUs and has not yet been run.

- **Berendsen barostat** (`BerendsenBarostat`): weak coupling to a pressure bath, Berendsen et al. 1984 (above), pressure-coupling section: the pressure relaxes as `dP/dt = (P₀ − P)/τ_P`. After each velocity Verlet step (and the thermostat) the coordinates and the cell are scaled once by `μ` (velocities are not scaled, as in the paper; forces are not recomputed). With the pressure tensor `P = (2K − W)/V`: `mode="isotropic"` uses `μ = [1 − (β Δt/τ_P)(P₀ − tr P/3)]^(1/3)` and keeps the cell's shape; `mode="orthorhombic"` scales each Cartesian axis by `1 − (β Δt/(3τ_P))(P₀ − P_aa)`; `mode="anisotropic"` uses the tensor form `μ = I − (β Δt/(3τ_P))(P₀ I − P)` (P symmetrised), so all lengths and angles relax under the hydrostatic target, and the orientation is restored after each step as for `CRescale`. It drives the mean pressure to `P₀` but suppresses the volume fluctuations, so it does not sample the isothermal-isobaric ensemble: equilibrate with it and sample with `CRescale`. Keep `β |P₀ − P| Δt/τ_P` well below 1. Fully periodic structures only.
- **NpT** (`CRescale`): stochastic cell rescaling after the thermostat, isotropic: Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020), eq. 5, integrated with their Euler scheme: after each velocity Verlet step `ε = ln V` moves by `−(β_T/τ_P)(P₀ − P_int)Δt + √(2 kT β_T Δt/(V τ_P)) ξ` with `P_int = (2K − tr W)/(3V)` (W the engine's virial), positions and the cell scale by `exp(Δε/3)` and velocities by `exp(−Δε/3)`; forces are not recomputed after the volume change. The virial is computed every step. Fully periodic structures only. With `anisotropic=True` the cell matrix follows the fully anisotropic version, Del Tatto, Raiteri, Bernetti and Bussi, Appl. Sci. 12, 1139 (2022), eqs. 2.16 and 2.27-2.29: each step rescales the cell by `μ = I − (β_T/(3τ_P))[(P₀ − kT/V) I − P_int] Δt + √(2 β_T kT Δt/(3 V τ_P)) R` (P_int the pressure tensor from the kinetic tensor and the virial, R a matrix of standard normals), positions by μ and velocities by μ⁻¹. Rotations are removed by symmetrising μ (their Sec. 2.6), and the small rotation that products of symmetric steps still accumulate is undone after each step by rotating the whole system back to the input cell's orientation (polar decomposition).

- **NpT** (`LangevinPiston`): the G-JF Langevin piston of Grønbech-Jensen and Farago, J. Chem. Phys. 141, 194108 (2014) (arXiv:1408.2151). The volume is a coordinate of mass `Q` with Langevin dynamics (friction `Q γ_p`) in the effective potential `U + P V − N kT ln V` of the isothermal-isobaric configurational distribution (their eqs. 9-10), so its force is `f_V = (N kT − tr W/3)/V − P` (their eq. 11; `N` is the degrees of freedom over three): the kinetic energy of the particles is replaced by its average, so the piston does not inherit the time-step error of the discrete velocities. The volume takes their G-JF step, eqs. 13-16, and the positions their eq. 32, `r(n+1) = λ r(n) + (2λ/(1 + λ)) Δt u` with `λ = L(n+1)/L(n)` and `u` the thermostat's drift velocity; the velocities do not see the cell change (eq. 33). The mass is fixed per structure from the input volume, `Q = (τ/2π)²/(β_T V)`, so `τ` is roughly the period of small volume oscillations when `β_T` is close to the true compressibility; neither `Q` nor `γ_p` changes the sampled distribution. With `anisotropic=True` each cell length `L_μ` has its own piston, the Langevin piston on independent cell degrees of freedom of Quigley and Probert, J. Chem. Phys. 120, 11432 (2004) (arXiv:cond-mat/0403756), Sec. IV, restricted to the three lengths with the angles fixed: `f_μ = (N kT − (h W h⁻¹)_μμ − P V)/L_μ`, mass `Q_μ = (τ/2π)² V/(β_T L_μ²)`, the cell `h → diag(λ) h` and the positions `r → r h⁻¹ diag(λ) h` (rows of `h` are the cell vectors). The isotropic piston samples `V^N exp(−(U + PV)/kT) dV`, the anisotropic one `V^N exp(−(U + PV)/kT) dL_x dL_y dL_z`. The paper's scheme is `NPT(GJF(...), LangevinPiston(...))`; with another thermostat the particles drift with the velocity after the first half kick and the ensemble is right only as `Δt → 0`. The full flexible cell of Quigley and Probert (Parrinello-Rahman with the shape fluctuating) is not implemented; use `CRescale(anisotropic=True)` for it. Tests (`tests/test_md_gjf.py`): without interactions the piston samples the ideal-gas Gamma distribution, `⟨V⟩ = (N + 1) kT/P` and `var(V) = (N + 1)(kT/P)²`, at 20 and 40 fs (mean within 1%, variance within 8%; this pins the `N kT/V` term with `N = (3n − 3)/3`); on Lennard-Jones argon at 60 K and 0.2 GPa the mean volume at 5 and 20 fs agrees within 0.4% (measured 0.14%) and the mean pressure is the target within 0.02 GPa; with `anisotropic=True` the fluctuation compressibility `var(V)/(kT⟨V⟩)` agrees with `−d⟨V⟩/dP` from runs at 0.15 and 0.25 GPa within 25% (measured 0.421 against 0.426/GPa) and the cell angles stay at 90°; and the mean volume agrees with torch-sim's `npt_langevin_isotropic` (used as a black box, `b_tau=500 fs`) within 0.4% (measured 0.08%). With `anisotropic=True` the mean volume is about 0.3% above the isotropic piston's on this 32-atom cell (38.08 against 37.96 Å³ per atom), since letting the cell shape fluctuate is a different ensemble for a finite cell.

- **The existing Langevin + `CRescale` combination against these papers.** `NPT(Langevin(), CRescale())` is not a Langevin piston: the cell follows a first-order stochastic equation (Bernetti and Bussi) with no piston mass, and its internal pressure uses the instantaneous kinetic energy `2K` of the discrete velocities. Quigley and Probert 2004 keep the kinetic term in their piston force (the `X` of their Sec. III.A, MTK-style, but without the thermostat's noise), while Grønbech-Jensen and Farago 2014 (their item 4 and eq. 11) replace it by `N kT/V` because discrete velocities carry a time-step error; `LangevinPiston` follows the latter. Measured on Lennard-Jones argon (32 atoms, 60 K, 0.2 GPa, eight replicas of 24 ps, `noise="hash"`, compressibility estimate 0.3/GPa, `tau=500`; the first quarter of each run discarded), the mean volume per atom in Å³ is: `NPT(GJF(0.01), LangevinPiston(...))` 37.965 ± 0.010 at 5 fs and 37.949 ± 0.021 at 20 fs; `NPT(Langevin(0.01), CRescale(...))` 37.919 ± 0.044 and 37.934 ± 0.047; torch-sim's `npt_langevin_isotropic` (black box, `b_tau` default) 37.936 ± 0.044 and 37.939 ± 0.030. All six agree within 0.12%, so the existing combination shows no time-step bias of the mean volume up to 20 fs on this system (its BAOAB velocities after the full step are close to canonical). The fluctuation compressibilities `var(V)/(kT⟨V⟩)` of these runs are 0.41 and 0.39/GPa (Langevin piston), 0.37 and 0.33/GPa (`CRescale`) and 0.38 and 0.42/GPa (torch-sim) at 5 and 20 fs, against 0.43/GPa from the mean volumes at 0.15 and 0.25 GPa (anisotropic piston); the spread is mostly statistical (about 10% for these run lengths).

- **NpT** (`IsotropicMTK`, `MTK`, `MaskedMTK`): the Martyna-Tobias-Klein equations, Martyna, Tobias and Klein, J. Chem. Phys. 101, 4177 (1994), isotropic and fully flexible, integrated with the reversible, measure-preserving factorisation of Tuckerman, Alejandre, López-Rendón, Jochim and Martyna, J. Phys. A 39, 5629 (2006) (as restated in Shinohara 2026, eq. 69): `NHC_baro(Δt/2) NHC_part(Δt/2) L_ε2(Δt/2) L_2(Δt/2) L_ε1(Δt) L_1(Δt) L_2(Δt/2) L_ε2(Δt/2) NHC_part(Δt/2) NHC_baro(Δt/2)`. The barostat force is `G = (1 + 3/N_f) 2K − tr W − 3 V P₀` (isotropic) or `G = 2K_tensor − W + (2K/N_f − V P₀) I` (full cell, symmetrised); particles move by `ẋ = v + v_g x`, `v̇ = F/m − (v_g + tr(v_g)/N_f) v`, the cell by `ḣ = h v_g` (rows), with `v_g = p_g/W_g`. The barostat momentum carries its own Nose-Hoover chain (Martyna, Klein and Tuckerman, J. Chem. Phys. 97, 2635 (1992), integrated with the Suzuki-Yoshida scheme of Martyna, Tuckerman, Tobias and Klein, Mol. Phys. 87, 1117 (1996)); the particles take the ensemble's thermostat (a Nose-Hoover chain for a fully deterministic run; `Bussi` and `Langevin` also sample the right ensemble). On the velocity-Verlet skeleton: the chain half step, `p_g += (Δt/2) G` and the velocity friction `v ← v exp(−A Δt/2)` at `PRE_STEP`, positions and cell `x ← x exp(v_g Δt)` between the two half drifts (`MID`, so the forces are evaluated in the new cell), and the mirror image at `POST_STEP` before the thermostat (the barostat is an `inner` component). `MaskedMTK` is Shinohara, arXiv:2603.24061 (2026): `p_g = Σ_c p_c e_c e_cᵀ` over the active axes `e_c` (eq. 8), `ṗ_c = e_cᵀ(2K_tensor − W)e_c − V P₀ + 2K/N_f` (eq. 14d), the chain thermostatting `n_c` degrees of freedom (eqs. 12c, 13c); the inactive cell rows never change. The log's `conserved` column is `E + K + Σ p²/(2W) + P₀V` plus the chains' energies (Shinohara eq. 17). MTK needs a positive temperature. `tau` enters the barostat mass as in the paper and is not the period of the volume oscillation, which is about `2π τ √((N_f + 3) kT β_T / (9V))` (`β_T` the isothermal compressibility): much shorter than `τ` in a solid (about `0.2 τ` for 135-atom SrTiO3 at 300 K). Keep it above about twenty time steps; a shorter one makes the integration unstable (32 LJ argon atoms, `tau=150` fs, a 55 fs period: stable at 5 fs, the conserved quantity runs away at 10 fs).

- **Melchionna NpT** (`NPT(MelchionnaThermostat(tau), Melchionna(pressure, compressibility, tau, mask))`): Melchionna, Ciccotti and Holian, Mol. Phys. 78, 533 (1993) and Melchionna, Phys. Rev. E 61, 6165 (2000). Hoover's isothermal-isobaric equations with a cell that changes shape: MCH write `dr/dt = p/m + η(r − R₀)` (dilation about the centre of mass R₀), `dp/dt = F − (η + ζ)p`, `dh/dt = ηh`, `dζ/dt = (T/T₀ − 1)/τ_T²`, `dη/dt = V(P − P₀)/W` with P the pressure tensor `(2K − W_virial)/V`. η is kept upper triangular (row convention) in a frame fixed by the input cell (its third vector along z, the second in the yz plane, as ASE's upper-triangular boxes), so the cell does not rotate; an upper-triangular input stays exactly upper triangular, and any other input keeps its orientation. `mask` zeroes components of η (`(1, 1, 0)` keeps the z length and the xz, yz shears: slabs). The barostat mass is `W = V₀ τ_P²/β_T` (V₀ the starting volume): a small isotropic strain then oscillates with angular frequency √3/τ_P; this is ASE's `pfactor = τ_P² B` with B = 1/β_T (MCH write `W = N k T₀ τ_P²` instead). The integrator (ours) is a symmetric Trotter splitting into exactly integrated pieces: at `PRE_STEP` and `POST_STEP` the barostat and thermostat half steps (`η`, `ζ` by a quarter step, momenta scaled by `exp(−η Δt/2)` and `exp(−ζ Δt/2)`, a quarter step), and at `MID` the positions and the cell by `exp(η Δt)`. The positions are dilated about the origin (`dr/dt = p/m + ηr`, Hoover's form), which differs from the MCH flow only by a uniform translation of every atom, so forces, pressure and the conserved quantity are the same; it keeps fractional coordinates fixed under the cell change, so the strain-aware neighbour-list skin rule and the domains see no displacement from the dilation (about R₀ every atom moves by `R₀(exp(ηΔt) − 1)`, which grows with the box: 8x the rebuilds for a 32-atom cell translated by 200 Å); the virial is computed every step. It conserves `H' = E + K + P₀V + (W/2) η:η + (Q/2)ζ² + g kT₀ ∫ζ dt` (`Q = g kT₀ τ_T²`) with an error that falls as Δt² (`tests/test_md_melchionna.py`; the components' `energy(state, comp_state)` give the extra terms). The Melchionna equations sample the isothermal-isobaric ensemble only up to corrections of order 1/N in the volume distribution (the MTK equations remove them), and a single Nosé-Hoover thermostat need not be ergodic for small or nearly harmonic systems; for sampling small cells prefer `CRescale`. `Melchionna` also runs with `Bussi` or `Langevin`. On 32-atom Lennard-Jones argon (40 K, 0.1 GPa, `tau=100` and `300` fs, 5 fs steps, two replicas of 4 ps) the mean pressure is 0.101 GPa, the mean temperature 40.4 K, and the mean volume 1265.9 Å³ against 1266.2 Å³ from ASE's `MelchionnaNPT` (used as a black-box oracle with the same coupling times, `pfactor = τ_P²/β_T`).

The Langevin and Bussi kinetic energies follow the canonical (Gamma) distribution (`tests/test_md.py`), and so do the Andersen ones, with and without `fix_com` and with either noise source (`tests/test_md_andersen_berendsen.py`, which also checks the collision probability per step, momentum conservation, the Berendsen barostat's scaling in each mode and its convergence to the target pressure, and compares the rates with ASE's `Andersen` and `NPTBerendsen` run as black boxes on the same Lennard-Jones model: the heating of a 5 K crystal by a 40 K bath, which the collision frequency sets, and the volume trajectory from a compressed start, which the compressibility, `tau` and the scaling law set; a collision frequency off by a factor of 2 or a pressure coupling off by 3 fails them). Both are coupling times, not instant temperature control: the kinetic energy relaxes to the target over `tau` (Bussi) or about `1/(2 friction)` (Langevin). Structures that are still releasing potential energy, such as rattled or strained starts relaxing towards a minimum, run hot by roughly the heating rate times that time until they settle (on strained, rattled 2–24 atom cells, Bussi with `tau=100` fs averaged 318 K over 0.5–1 ps and 301 K over 2–4 ps). Equilibrate before sampling, or use a shorter `tau` or a larger `friction` for the equilibration.


NpT check (MACE-OMAT-0 medium, SrTiO3, 135 atoms, 300 K, Bussi, `CRescale(compressibility=0.006, tau=500)`, 2 fs, 20 ps per seed with neighbour-list rebuilds under the changing cell): the mean pressure over six independent seeds is −0.12 ± 0.06 GPa for a 0 GPa target, and the lattice constant goes from 3.957 Å at 0 GPa to 3.879 Å at 10 GPa. The volume fluctuations sample the
ensemble: four 40 ps runs at 0 GPa (`tau=200`) give a compressibility from the fluctuations,
`var(V) / (<V> kT)`, of 0.00768/GPa, against 0.00749/GPa from the mean volumes at ±1 GPa (ratio 1.03), with a
mean pressure of −0.02 GPa. With `anisotropic=True` (same settings, four 40 ps runs) the fluctuation compressibility is 0.00722/GPa against 0.00755/GPa from the mean volumes at ±1 GPa (ratio 0.96), the mean pressure is −0.05 ± 0.02 GPa, and the cubic cell stays cubic on average (lengths within 0.5%, angles within 0.6° of 90°).

Pressure across neighbour-list rebuilds (E20, {doc}`validation`): the lists are reused under the changing cell by the strain-aware skin rule. Over 150 steps a reused list (`skin=0.5`, 6-7 builds) and one rebuilt every step (151 builds) give the same trajectory and pressure series to 1e-13 Å and 2e-15 eV/Å³ (`tests/qualification/test_q6_dynamics.py`), and over three 16 ps runs per setting on the real model above the mean pressures differ by 0.0004 GPa (isotropic) and 0.0002 GPa (anisotropic), against a seed-to-seed spread of 0.12 GPa.

## Constraints

`md(..., constraints=[...])` and `relax(..., constraints=[...])` take the same classes, from
`turbomace.constraints` (also exported by `turbomace.md` and `turbomace.relax`). Indices refer to each structure's
atoms; a list applies to every structure and a list of lists (one entry per structure, `None` for none) gives
structures of one batch different constraints. The default `constraints="auto"` converts each structure's ASE
constraints (`FixAtoms`, `FixCom`, `FixCartesian`, `FixedLine`, `FixedPlane`, `FixBondLength(s)`, `Hookean` to an
atom or a point with `rt`, `ExternalForce`, `FixSymmetry`, read through ASE's public `todict()`); any other ASE
constraint raises `ValueError` (pass `constraints=[]` to ignore them). Every class validates its arguments
(`ValueError`), has a `repr` that is its constructor call and round-trips through `to_dict()` /
`turbomace.constraints.Constraint.from_dict`.

| Class | Arguments (units) | Effect | Degrees of freedom removed |
| --- | --- | --- | --- |
| `FixAtoms(indices)` or `FixAtoms(mask=...)` | atom indices or a boolean per atom | forces and velocities zero, positions kept | 3 per atom |
| `FixCartesian(indices, mask=(True, True, True))` | `mask`: `True` = component fixed | those Cartesian components kept | 1 per fixed component |
| `FixedLine(indices, direction)` | direction (normalised) | each atom moves on the line through its start | 2 per atom |
| `FixedPlane(indices, direction)` | plane normal (normalised) | each atom moves in the plane through its start | 1 per atom |
| `FixCom()` | | centre of mass fixed (exact, every step) | 3 |
| `FixBondLengths(pairs, bondlengths=None, tolerance=1e-10, maxiter=500)` | lengths (Å; default: the starting ones), relative tolerance, sweeps | rigid bonds by RATTLE (e.g. rigid water: the pairs O-H, O-H, H-H) | 1 per pair |
| `FixInternals(bonds=None, angles_deg=None, dihedrals_deg=None, bondcombos=None, tolerance=1e-10, maxiter=500)` | ASE's layout: `[(value, (a, b)), ...]` (Å), `[(value, (a, b, c)), ...]` (degrees, the angle at `b`), `[(value, (a, b, c, d)), ...]` (degrees, ASE's `get_dihedral` modulo 360), `[(value, ((a, b, coef), ...)), ...]` (`Σ coef \|r_ab\|`, Å); `value` `None` keeps the starting value | internal coordinates by SHAKE/RATTLE on their analytic gradients (dihedrals: Blondel and Karplus 1996) | 1 per coordinate |
| `Hookean(a1, a2, k, rt=0)` | `a2` an atom or a point (Å), `k` (eV/Å²), `rt` (Å) | restraint energy `k (d − rt)²/2` beyond `rt` | 0 |
| `ExternalForce(a1, a2, f_ext)` | `f_ext` (eV/Å; positive pulls apart) | energy `−f_ext d` | 0 |
| `FixSymmetry(symprec=0.01, adjust_positions=True, adjust_cell=True)` | `symprec` (Å) | relax only: keeps the space group (see {doc}`relax`) | |

The step is RATTLE, H. C. Andersen, J. Comput. Phys. 52, 24 (1983): after every drift the positions go back onto the
constraints (for bond lengths the SHAKE iteration of Ryckaert, Ciccotti and Berendsen, J. Comput. Phys. 23, 327
(1977), along the bond vectors of the previous positions with inverse-mass weights; for the linear constraints a
projection of the displacement) and the velocities take the same correction divided by the drift time (Andersen's
eqs. 2.4-2.9); after every force evaluation the forces are projected (restraint forces added first), and after the
second half kick and after every thermostat stage the velocities are projected onto the constraints' tangent space,
orthogonally in the mass metric (eqs. 2.10-2.12; for Langevin dynamics this is the noise step followed by the
projection, as in the geodesic BAOAB scheme of Leimkuhler and Matthews, Proc. R. Soc. A 472, 20160138 (2016)). The
SHAKE and velocity sweeps run colour by colour (no atom twice in a colour), which is the sequential sweep in
parallel; they check convergence every four sweeps (one host synchronisation each). Atoms fixed by `FixAtoms` take
part in bonds with zero inverse mass. When several constraint classes are present (a bond with one end in a
fixed plane, say), their projections are applied in turn until nothing changes (alternating projections, von
Neumann), which converges to the projection onto all of them; one class takes a single pass. This is
generic in `turbomace.md.stepper.MDStepper`: thermostats need not know about constraints.

The temperature, Bussi's and Berendsen's kinetic-energy targets and the Bussi chi-square variate use `3n` minus the
constrained degrees of freedom, minus 3 when `fix_com` acts. A structure anchored by a constraint (`FixAtoms`,
`FixCartesian`, `FixedLine`, `FixedPlane`, a `Hookean` spring to a point) has no free centre of mass, so `fix_com`
neither removes its centre-of-mass motion nor counts those 3 degrees of freedom; `FixCom` fixes it exactly. Initial
velocities are drawn as without constraints and then projected (the first steps start slightly below the
target). Restraint energies are part of the logged and returned potential energy; constraint and restraint forces
are not in the virial or the logged pressure.

Tests (`tests/test_constraints.py`, Lennard-Jones stand-in): bond lengths within 1e-9 (relative) at every step of NVE
with RATTLE (dimers and coupled triangles), `r_ij · v_ij = 0`, total energy conserved; fixed atoms do not move and the
centre of mass stays put; atoms stay on their lines and planes; Langevin and Bussi temperatures average the target
with the constrained count (a wrong count would read 23-35% low); restraint forces against finite differences of
their energy; a batch with a different constraint list per structure equals each structure run alone.

`FixInternals` (#45, item 15) holds bond lengths, angles, dihedral angles and linear combinations of bond lengths. Each
coordinate `σ_k(x) = s_k` is a holonomic constraint, so RATTLE carries over with its gradient in place of the bond
vector (the SHAKE iteration of Ryckaert et al. is written for any holonomic constraint): after a drift,
`x ← x + λ_k W ∇σ_k(x_old)` with `λ_k = (s_k − σ_k(x)) / (∇σ_k(x) · W ∇σ_k(x_old))`, colour by colour, until every
residual (Å or radians; dihedral residuals wrapped to (−π, π]) is within `tolerance`; velocities, forces and steps lose
their components along `W ∇σ_k`. The gradients are analytic (the derivative of `arccos` for angles; Blondel and
Karplus, J. Comput. Chem. 17, 1132 (1996), for dihedrals). In periodic structures each coordinate's atoms are unwrapped
along the chain of minimum images of the starting structure. `constraints="auto"` converts ASE's `FixInternals`.
Tests (`tests/test_constraints_internals.py`): the gradients against finite differences, the values against ASE's
`get_angle` / `get_dihedral`; relaxation of a 13-atom argon cluster with a bond, an angle, a dihedral and a bond
combination reaches the minimum of ASE's `LBFGS` with ASE's `FixInternals` (6e-9 eV apart); NVE keeps every coordinate
within 1e-7 (Å, degrees) and conserves the energy; a Langevin temperature with the constrained count; a molecule
across the periodic boundary; per-structure batches equal single runs to the solver tolerance (a batch iterates until
every structure is converged, so a structure may take a few more sweeps than alone: 5e-10 Å apart).

Not implemented (`NotImplementedError`): constraints with a barostat (`NPT`) and with `domains`; `FixSymmetry` in MD;
`FixInternals` with a variable cell. ASE's `FixScaled`, `FixSubsetCom`, `FixLinearTriatomic`, the parametric
relations, `MirrorForce`, `MirrorTorque` and `Hookean` to a plane have no equivalent.

## Adding a method

The driver runs one velocity-Verlet skeleton per step and calls the ensemble's components at named stages
(`turbomace.md.Stage`): `PRE_STEP` (before the first half kick; components run in reverse order there, barostat then thermostat, so a pair acting at `PRE_STEP` and `POST_STEP` is a symmetric, time-reversible splitting), `AFTER_KICK`, `MID` (between two half drifts:
the drift is split only when a component acts there, as BAOAB's O step does), and `POST_STEP` (after the second
half kick; thermostat first, then barostat). A new thermostat or barostat is one subclass of
`turbomace.md.Thermostat` or `turbomace.md.Barostat` that declares its `stages` and constructor `params` and
implements `apply(state, stage)`; neither the single-GPU nor the multi-GPU driver changes. A component may move the cell at any stage (`Melchionna` does it at `MID`, inside the drift). The state gives
per-atom tensors of this process (`pos`, `vel`, `forces`, `mass`, `system`, noise keys), per-system ones (`kt`,
`dof`, `cell`, `volume`, the virial `W` when `needs_virial`) and `state.sum`, which sums over the atoms of each
system on every rank. Per-run state is declared in `state_tags` (`"sys"` or `"atom"` rows, as the relax
optimisers' tags) and created by `init_state`, so requeued batches and migrating atoms carry it; `"step"` rows are per-atom scratch that lives only between two stages of one step (`GJF` keeps its velocity correction there): they migrate with atoms during the step but are neither checkpointed nor carried across requeues. A method with
extended variables (a thermostat's bath, a barostat's piston) reports their energy per system from
`energy(state)` (eV; both drivers add it to the logged `conserved` quantity; `NoseHooverChain` is the example), and a
component that must act inside the thermostat at `POST_STEP` (so that a deterministic step is a palindrome, as the MTK
barostats) sets `inner = True`; `state.centre_of_mass()` gives each system's centre of mass from the unwrapped positions (the domains keep theirs wrapped); the stepper runs `PRE_STEP` in the reverse of `POST_STEP`'s order. `Berendsen` in
`turbomace/md/thermostats.py` is the smallest example:

```python
class Berendsen(Thermostat):
    stages = (Stage.POST_STEP,)
    params = ("tau",)

    def __init__(self, tau=100.0):
        self.tau = positive("tau", tau)

    def apply(self, st, stage):
        k = st.kinetic()                               # per system, summed over every rank
        ok = (st.dof > 0) & (k > 0)
        ratio = 0.5 * st.dof * st.kt / torch.where(ok, k, torch.ones_like(k))   # T0 / T
        lam = torch.sqrt((1 + (st.timestep / self.tau) * (ratio - 1)).clamp_min(0))
        st.vel.mul_(torch.where(ok, lam, torch.ones_like(lam))[st.system][:, None])
```

## Batching

Every structure runs the same number of steps, so a batch never changes while it runs. Structures wait in a queue; a batch is filled up to `max_atoms` (and `max_systems`) in input order, runs to the end, and the next one starts. Small structures are therefore evaluated many at a time, and large ones fill the device on their own.

Each step evaluates the whole batch in one engine call and reads one small status tensor from the device: whether the neighbour list must be rebuilt, and whether the previous evaluation produced a non-finite energy or force. That is the only host synchronisation of a step; logs and trajectory frames are copied to the host asynchronously.

A structure whose energy or forces become non-finite is returned as `failed`, with its input geometry; the other structures of its batch go on from their last step. On CUDA, an out-of-memory error halves the atom budget and continues the batch's structures from their last completed step in smaller batches; a single structure that does not fit on its own is returned as `failed`.

Velocity Verlet does not depend on the batching: a structure's NVE trajectory is the same alone or in any batch. By default the thermostat noise comes from one random generator per batch, so a Langevin or Bussi trajectory depends on how the structures were batched (its statistics do not); with `noise="hash"` it does not.

## Many GPUs

`md(structure, model, ..., domains="auto")` runs one large structure over the ranks of a `torch.distributed` job,
one GPU per rank, with {doc}`compute`'s `turbomace.dd` underneath: the structure is split over a grid of domains,
each rank integrates its atoms, and ghost features are exchanged per layer. Every rank calls `md` with the same
arguments and gets the same result:

```python
from turbomace import load
from turbomace.domain import init_from_slurm
from turbomace.md import NVT, Langevin, md

rank, size, device = init_from_slurm()             # srun: one task per GPU
model = load("model.tmace", device=device, precision="fp32")
r = md(atoms, model, ensemble=NVT(Langevin()), temperature=300, timestep=2.0, steps=100_000, domains="auto")
```

The step is the same code as above (`turbomace.md.stepper.MDStepper`, NpT included: the grid's cell follows the
barostat, the domains keep their fractional bounds, and neighbour lists are rebuilt by the strain-aware skin rule),
with the per-structure sums (kinetic energy, centre-of-mass momentum, the Bussi chi-square variate, the kinetic
tensor, the momentum of the Andersen collisions) reduced over the ranks. Initial velocities come from the structure's
single-GPU stream and the thermostat noise is counter-based (`noise="hash"`, the default here), so a trajectory
does not depend on the number of GPUs: `md(atoms, model, noise="hash")` on one GPU gives the same trajectory to
rounding (`tests/test_md_domains.py`: NVE, Langevin, Bussi, Berendsen, Andersen and NpT with `CRescale`, `BerendsenBarostat` or the MTK barostats, eight ranks against one GPU, positions within
1e-8 Å after 30 steps with rebuilds and migration; the Nose-Hoover chain case in the same test has not yet been run on GPUs). Results come back in the same form (`MDResult`, `log`,
`trajectory`), gathered on every rank; `result.domain` is this rank's `DomainSystem`. For systems too large to
replicate, pass a `turbomace.dd.DistributedAtoms` instead of an `ase.Atoms`, `gather=False` (`result.atoms` is
then `None`) and `trajectory_dir` for per-rank trajectory files. Long runs checkpoint and resume through the same
call (`checkpoint_dir`, `checkpoint_interval`: a chain of jobs repeats one command), and `balance` moves the
domain boundaries by measured work. `domains` needs a fully periodic structure, a positive `skin` and one
structure per call: batches of structures go to `turbomace.MultiGPU`.

## Global search

Minima hopping (Goedecker 2004) uses batched NVE `md` runs as its escape moves; it and basin hopping are
documented with the relaxer, in {doc}`relax` ("Global search").

## Neighbour lists

The driver uses TurboMACE's own lists, as the relaxer does: the GPU cell list ({func}`turbomace.neighbors.cuda_neighbor_list`) on CUDA, the native list once per structure on the CPU. Lists are built at `r_max + skin` and reused while no pair can have entered the cutoff; a reused list gives the same trajectory as rebuilding every step.

## Benchmarks

`bench/compare_md.py` compares speed and accuracy with torch-sim's `integrate` (driving `TorchSimModel`) and ASE's MD classes (driving `TurboMACECalculator`); `bench/sweep_md.py` measures speed against structure size, also against mace-torch. See {doc}`performance` and `bench/README.md`.
