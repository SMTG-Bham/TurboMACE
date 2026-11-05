# Molecular dynamics

`turbomace.md.md` runs molecular dynamics for many structures at once on the model's device: NVE, NVT with a Langevin (BAOAB or G-JF), Bussi or Berendsen thermostat, or NpT with a thermostat and stochastic cell rescaling or a Langevin piston. Like {doc}`relax`, it drives the engine directly, without torch-sim or ASE, and needs torch.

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
| `fix_com` | `True` | Remove each structure's centre-of-mass momentum from the initial velocities and after every Langevin noise step; the temperature then counts `3n - 3` degrees of freedom |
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

Units are ASE's for the structures and results (Å, eV, amu; velocities in Å per ASE time unit, as `Atoms.get_velocities`). Structures that carry momenta keep their velocities (minus the centre-of-mass motion with `fix_com`); the others get Maxwell-Boltzmann velocities at their temperature, drawn from `seed` and their index (or `structure_ids`), so they do not depend on batching.

The `log` is a structured array with the fields `step`, `energy` (potential, eV), `kinetic` (eV), `temperature` (K) and `pressure` (GPa, including the kinetic term; NaN unless the structure is periodic in all three directions). The virial is computed only on log steps.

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
| `CRescale(pressure=0, compressibility=0.45, tau=1000, anisotropic=False)` | pressure (GPa), the barostat's estimate of the isothermal compressibility (1/GPa; water 0.45, solids about 0.005-0.03), time constant (fs) | stochastic cell rescaling, isotropic (the cell keeps its shape) or anisotropic (all cell lengths and angles fluctuate under the hydrostatic target). Any positive compressibility samples the right ensemble; with `tau` it sets how fast the volume relaxes |
| `GJF(friction=0.01)` | friction (1/fs); `friction * timestep < 2` | Langevin dynamics with the Grønbech-Jensen-Farago integrator (BAOAB with a Padé friction factor; the particle integrator of `LangevinPiston`) |
| `LangevinPiston(pressure=0, compressibility=0.45, tau=1000, friction=0.005, anisotropic=False)` | pressure (GPa), the barostat's estimate of the isothermal compressibility (1/GPa; sets the piston mass only), piston oscillation period (fs), piston friction (1/fs; `friction * timestep < 2`) | Langevin piston with the G-JF discretisation, on the volume (the cell keeps its shape) or on the three cell lengths (`anisotropic=True`: angles fixed, an orthorhombic cell stays orthorhombic). Pair it with `GJF` |

Every class has a `repr` that is its constructor call and round-trips through `to_dict()` and
`turbomace.md.ensemble_from_dict`. The methods are written from the papers:

- **NVE**: velocity Verlet, Swope, Andersen, Berens and Wilson, J. Chem. Phys. 76, 637 (1982). It matches ASE's `VelocityVerlet` step for step.
- **Langevin**: the BAOAB splitting of Leimkuhler and Matthews, Appl. Math. Res. Express 2013, 34 (2013), with the exact Ornstein-Uhlenbeck step `v ← c₁ v + √((1 − c₁²) kT/m) ξ`, `c₁ = exp(−γ Δt)`.
- **Bussi**: velocity Verlet followed by stochastic velocity rescaling, Bussi, Donadio and Parrinello, J. Chem. Phys. 126, 014101 (2007), eq. A7. The chi-square variate is a sum of squared normals, so it is exact for any number of degrees of freedom.
- **Berendsen**: velocity Verlet followed by the weak-coupling rescaling `λ = √(1 + (Δt/τ)(T₀/T − 1))`, Berendsen, Postma, van Gunsteren, DiNola and Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11. The temperature relaxes to `T₀` with time constant `τ`, but the kinetic-energy fluctuations are suppressed, so it does not sample the canonical ensemble.

- **GJF**: the Verlet-type Langevin integrator of Grønbech-Jensen and Farago, Mol. Phys. 111, 983 (2013) (arXiv:1212.1244), eqs. 19-20: `r(n+1) = r(n) + b Δt v(n) + b Δt²/(2m) f(n) + b Δt/(2m) β(n+1)`, `v(n+1) = a v(n) + Δt/(2m) (a f(n) + f(n+1)) + (b/m) β(n+1)`, with `b = 1/(1 + γΔt/2)`, `a = (1 − γΔt/2) b` (their eqs. 16 and 21) and one Gaussian `β` of variance `2 m γ kT Δt` per degree of freedom and step. In the velocity-Verlet skeleton it acts after the first half kick (the drift velocity becomes `u = b (v + Δt f/(2m) + β/(2m))`) and after the second half kick (the velocity is corrected by `u − (v + Δt f/(2m))`, kept between the two as in-step scratch state). Its configurational sampling is exact for harmonic forces at any stable time step (their Sec. III.B); the on-site velocities are not: their kinetic temperature is `1 − (ΩΔt)²/4` of the target for a mode of frequency Ω, so at large time steps the logged `temperature` reads low and configurational measures are the ones to judge (`tests/test_md_gjf.py`: harmonic springs at ΩΔt = 1 give the exact potential energy and 0.75 of the kinetic energy; Lennard-Jones argon at 60 K keeps its configurational temperature within 3% at 5 and 20 fs). The step is algebraically BAOAB with `c₁ = a` (the Padé form) instead of `exp(−γΔt)`: `(1 + a)/2 = b` and `1 − a² = 2γΔt b²`, so the G-JF drift equals BAOAB's two half drifts around its O step and its end-of-step velocity equals BAOAB's, for the same normals. `GJF(friction=γ)` therefore samples exactly as `Langevin(friction=−ln(a)/Δt)` (with `noise="hash"` the two trajectories agree to rounding, `tests/test_md_gjf.py`), and it does not improve the configurational sampling of the existing BAOAB thermostat: on Lennard-Jones argon at 60 K both give a configurational temperature of 60.2, 59.9 and 59.7 K (±0.4-0.9 K) at 10, 30 and 40 fs, with on-site kinetic temperatures of 60.4, 58.6 and 57.3 K. `GJF` exists as the particle integrator of `LangevinPiston`, whose position update scales the whole drift of a step, which BAOAB splits around its O step.

- **NpT** (`CRescale`): stochastic cell rescaling after the thermostat, isotropic: Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020), eq. 5, integrated with their Euler scheme: after each velocity Verlet step `ε = ln V` moves by `−(β_T/τ_P)(P₀ − P_int)Δt + √(2 kT β_T Δt/(V τ_P)) ξ` with `P_int = (2K − tr W)/(3V)` (W the engine's virial), positions and the cell scale by `exp(Δε/3)` and velocities by `exp(−Δε/3)`; forces are not recomputed after the volume change. The virial is computed every step. Fully periodic structures only. With `anisotropic=True` the cell matrix follows the fully anisotropic version, Del Tatto, Raiteri, Bernetti and Bussi, Appl. Sci. 12, 1139 (2022), eqs. 2.16 and 2.27-2.29: each step rescales the cell by `μ = I − (β_T/(3τ_P))[(P₀ − kT/V) I − P_int] Δt + √(2 β_T kT Δt/(3 V τ_P)) R` (P_int the pressure tensor from the kinetic tensor and the virial, R a matrix of standard normals), positions by μ and velocities by μ⁻¹. Rotations are removed by symmetrising μ (their Sec. 2.6), and the small rotation that products of symmetric steps still accumulate is undone after each step by rotating the whole system back to the input cell's orientation (polar decomposition).

- **NpT** (`LangevinPiston`): the G-JF Langevin piston of Grønbech-Jensen and Farago, J. Chem. Phys. 141, 194108 (2014) (arXiv:1408.2151). The volume is a coordinate of mass `Q` with Langevin dynamics (friction `Q γ_p`) in the effective potential `U + P V − N kT ln V` of the isothermal-isobaric configurational distribution (their eqs. 9-10), so its force is `f_V = (N kT − tr W/3)/V − P` (their eq. 11; `N` is the degrees of freedom over three): the kinetic energy of the particles is replaced by its average, so the piston does not inherit the time-step error of the discrete velocities. The volume takes their G-JF step, eqs. 13-16, and the positions their eq. 32, `r(n+1) = λ r(n) + (2λ/(1 + λ)) Δt u` with `λ = L(n+1)/L(n)` and `u` the thermostat's drift velocity; the velocities do not see the cell change (eq. 33). The mass is fixed per structure from the input volume, `Q = (τ/2π)²/(β_T V)`, so `τ` is roughly the period of small volume oscillations when `β_T` is close to the true compressibility; neither `Q` nor `γ_p` changes the sampled distribution. With `anisotropic=True` each cell length `L_μ` has its own piston, the Langevin piston on independent cell degrees of freedom of Quigley and Probert, J. Chem. Phys. 120, 11432 (2004) (arXiv:cond-mat/0403756), Sec. IV, restricted to the three lengths with the angles fixed: `f_μ = (N kT − (h W h⁻¹)_μμ − P V)/L_μ`, mass `Q_μ = (τ/2π)² V/(β_T L_μ²)`, the cell `h → diag(λ) h` and the positions `r → r h⁻¹ diag(λ) h` (rows of `h` are the cell vectors). The isotropic piston samples `V^N exp(−(U + PV)/kT) dV`, the anisotropic one `V^N exp(−(U + PV)/kT) dL_x dL_y dL_z`. The paper's scheme is `NPT(GJF(...), LangevinPiston(...))`; with another thermostat the particles drift with the velocity after the first half kick and the ensemble is right only as `Δt → 0`. The full flexible cell of Quigley and Probert (Parrinello-Rahman with the shape fluctuating) is not implemented; use `CRescale(anisotropic=True)` for it. Tests (`tests/test_md_gjf.py`): without interactions the piston samples the ideal-gas Gamma distribution, `⟨V⟩ = (N + 1) kT/P` and `var(V) = (N + 1)(kT/P)²`, at 20 and 40 fs (mean within 1%, variance within 8%; this pins the `N kT/V` term with `N = (3n − 3)/3`); on Lennard-Jones argon at 60 K and 0.2 GPa the mean volume at 5 and 20 fs agrees within 0.4% (measured 0.14%) and the mean pressure is the target within 0.02 GPa; with `anisotropic=True` the fluctuation compressibility `var(V)/(kT⟨V⟩)` agrees with `−d⟨V⟩/dP` from runs at 0.15 and 0.25 GPa within 25% (measured 0.421 against 0.426/GPa) and the cell angles stay at 90°; and the mean volume agrees with torch-sim's `npt_langevin_isotropic` (used as a black box, `b_tau=500 fs`) within 0.4% (measured 0.08%). With `anisotropic=True` the mean volume is about 0.3% above the isotropic piston's on this 32-atom cell (38.08 against 37.96 Å³ per atom), since letting the cell shape fluctuate is a different ensemble for a finite cell.

- **The existing Langevin + `CRescale` combination against these papers.** `NPT(Langevin(), CRescale())` is not a Langevin piston: the cell follows a first-order stochastic equation (Bernetti and Bussi) with no piston mass, and its internal pressure uses the instantaneous kinetic energy `2K` of the discrete velocities. Quigley and Probert 2004 keep the kinetic term in their piston force (the `X` of their Sec. III.A, MTK-style, but without the thermostat's noise), while Grønbech-Jensen and Farago 2014 (their item 4 and eq. 11) replace it by `N kT/V` because discrete velocities carry a time-step error; `LangevinPiston` follows the latter. Measured on Lennard-Jones argon (32 atoms, 60 K, 0.2 GPa, eight replicas of 24 ps, `noise="hash"`, compressibility estimate 0.3/GPa, `tau=500`; the first quarter of each run discarded), the mean volume per atom in Å³ is: `NPT(GJF(0.01), LangevinPiston(...))` 37.965 ± 0.010 at 5 fs and 37.949 ± 0.021 at 20 fs; `NPT(Langevin(0.01), CRescale(...))` 37.919 ± 0.044 and 37.934 ± 0.047; torch-sim's `npt_langevin_isotropic` (black box, `b_tau` default) 37.936 ± 0.044 and 37.939 ± 0.030. All six agree within 0.12%, so the existing combination shows no time-step bias of the mean volume up to 20 fs on this system (its BAOAB velocities after the full step are close to canonical). The fluctuation compressibilities `var(V)/(kT⟨V⟩)` of these runs are 0.41 and 0.39/GPa (Langevin piston), 0.37 and 0.33/GPa (`CRescale`) and 0.38 and 0.42/GPa (torch-sim) at 5 and 20 fs, against 0.43/GPa from the mean volumes at 0.15 and 0.25 GPa (anisotropic piston); the spread is mostly statistical (about 10% for these run lengths).

The Langevin and Bussi kinetic energies follow the canonical (Gamma) distribution (`tests/test_md.py`). Both are coupling times, not instant temperature control: the kinetic energy relaxes to the target over `tau` (Bussi) or about `1/(2 friction)` (Langevin). Structures that are still releasing potential energy, such as rattled or strained starts relaxing towards a minimum, run hot by roughly the heating rate times that time until they settle (on strained, rattled 2–24 atom cells, Bussi with `tau=100` fs averaged 318 K over 0.5–1 ps and 301 K over 2–4 ps). Equilibrate before sampling, or use a shorter `tau` or a larger `friction` for the equilibration.

NpT check (MACE-OMAT-0 medium, SrTiO3, 135 atoms, 300 K, Bussi, `CRescale(compressibility=0.006, tau=500)`, 2 fs, 20 ps per seed with neighbour-list rebuilds under the changing cell): the mean pressure over six independent seeds is −0.12 ± 0.06 GPa for a 0 GPa target, and the lattice constant goes from 3.957 Å at 0 GPa to 3.879 Å at 10 GPa. The volume fluctuations sample the
ensemble: four 40 ps runs at 0 GPa (`tau=200`) give a compressibility from the fluctuations,
`var(V) / (<V> kT)`, of 0.00768/GPa, against 0.00749/GPa from the mean volumes at ±1 GPa (ratio 1.03), with a
mean pressure of −0.02 GPa. With `anisotropic=True` (same settings, four 40 ps runs) the fluctuation compressibility is 0.00722/GPa against 0.00755/GPa from the mean volumes at ±1 GPa (ratio 0.96), the mean pressure is −0.05 ± 0.02 GPa, and the cubic cell stays cubic on average (lengths within 0.5%, angles within 0.6° of 90°).

Pressure across neighbour-list rebuilds (E20, {doc}`validation`): the lists are reused under the changing cell by the strain-aware skin rule. Over 150 steps a reused list (`skin=0.5`, 6-7 builds) and one rebuilt every step (151 builds) give the same trajectory and pressure series to 1e-13 Å and 2e-15 eV/Å³ (`tests/qualification/test_q6_dynamics.py`), and over three 16 ps runs per setting on the real model above the mean pressures differ by 0.0004 GPa (isotropic) and 0.0002 GPa (anisotropic), against a seed-to-seed spread of 0.12 GPa.

## Adding a method

The driver runs one velocity-Verlet skeleton per step and calls the ensemble's components at named stages
(`turbomace.md.Stage`): `PRE_STEP` (before the first half kick), `AFTER_KICK`, `MID` (between two half drifts:
the drift is split only when a component acts there, as BAOAB's O step does), and `POST_STEP` (after the second
half kick; thermostat first, then barostat). A new thermostat or barostat is one subclass of
`turbomace.md.Thermostat` or `turbomace.md.Barostat` that declares its `stages` and constructor `params` and
implements `apply(state, stage)`; neither the single-GPU nor the multi-GPU driver changes. The state gives
per-atom tensors of this process (`pos`, `vel`, `forces`, `mass`, `system`, noise keys), per-system ones (`kt`,
`dof`, `cell`, `volume`, the virial `W` when `needs_virial`) and `state.sum`, which sums over the atoms of each
system on every rank. Per-run state is declared in `state_tags` (`"sys"` or `"atom"` rows, as the relax
optimisers' tags) and created by `init_state`, so requeued batches and migrating atoms carry it; `"step"` rows
are per-atom scratch that lives only between two stages of one step (`GJF` keeps its velocity correction there):
they migrate with atoms during the step but are neither checkpointed nor carried across requeues. `Berendsen` in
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
tensor) reduced over the ranks. Initial velocities come from the structure's
single-GPU stream and the thermostat noise is counter-based (`noise="hash"`, the default here), so a trajectory
does not depend on the number of GPUs: `md(atoms, model, noise="hash")` on one GPU gives the same trajectory to
rounding (`tests/test_md_domains.py`: NVE, Langevin, Bussi, Berendsen and NpT, eight ranks against one GPU, positions within
1e-8 Å after 30 steps with rebuilds and migration). Results come back in the same form (`MDResult`, `log`,
`trajectory`), gathered on every rank; `result.domain` is this rank's `DomainSystem`. For systems too large to
replicate, pass a `turbomace.dd.DistributedAtoms` instead of an `ase.Atoms`, `gather=False` (`result.atoms` is
then `None`) and `trajectory_dir` for per-rank trajectory files. Long runs checkpoint and resume through the same
call (`checkpoint_dir`, `checkpoint_interval`: a chain of jobs repeats one command), and `balance` moves the
domain boundaries by measured work. `domains` needs a fully periodic structure, a positive `skin` and one
structure per call: batches of structures go to `turbomace.MultiGPU`.

## Neighbour lists

The driver uses TurboMACE's own lists, as the relaxer does: the GPU cell list ({func}`turbomace.neighbors.cuda_neighbor_list`) on CUDA, the native list once per structure on the CPU. Lists are built at `r_max + skin` and reused while no pair can have entered the cutoff; a reused list gives the same trajectory as rebuilding every step.

## Benchmarks

`bench/compare_md.py` compares speed and accuracy with torch-sim's `integrate` (driving `TorchSimModel`) and ASE's MD classes (driving `TurboMACECalculator`); `bench/sweep_md.py` measures speed against structure size, also against mace-torch. See {doc}`performance` and `bench/README.md`.
