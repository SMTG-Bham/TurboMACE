# Suzuki–Chin path integrals

Use `pimd(..., path_integral="suzuki-chin", beads=16)` to sample the fourth-order Suzuki–Chin distribution with
an even number of beads. The fixed-cell sampler supports equilibrium runs of unconstrained atoms with full-bead
forces. Positions and momenta follow the usual normal-mode spring step and thermostat. The kick uses the
Suzuki–Chin effective potential. [Kapil, Behler and Ceriotti (2016)](https://doi.org/10.1063/1.4971438)

With zero-based bead indices and $\omega_P=P k_B T/\hbar$, the even-bead effective potential is $2V/3$.
On odd beads it is $4V/3+\sum_i |F_i|^2/(9m_i\omega_P^2)$. The sampler estimates the gradient of the
force-squared term from forces at positive and negative displacements along $F_i/m_i$. `fd_epsilon`
sets the largest atomic displacement in each bead and walker, in Å (default 0.001). Vary this length to
check finite-difference accuracy, especially for fp32 potentials. The ordinary force call covers all $P$
beads. A second call batches the two displaced copies of each of the $P/2$ odd beads. Both calls honour
`max_atoms`. The scheme and displacement are part of the restart configuration.

Check the fp32 odd-bead forces on a small, fixed water path from the repository root.

```bash
python -m bench.pimd_sc_displacement --model /path/to/off23-small.tmace --seed 37
```

The reference differentiates the fp64 effective potential along each Cartesian coordinate. It uses two
displacement lengths and reports the change on halving the length. On two four-bead paths for a periodic
water dimer at 300 K (MACE-OFF23 small, CPU, seeds 37 and 83), displacements of 0.0003 and 0.001 Å both
met a maximum component error target of 1 meV/Å. At 0.001 Å the largest error was 0.290 meV/Å. The fp64
references changed by at most 0.007 meV/Å on halving their displacement. The RDF and energy convergence
tests below use independently sampled paths.

| Output | Suzuki–Chin estimator |
| --- | --- |
| `potential`, `PIMDResult.energy` | Potential operator, mean physical potential on even beads |
| `potential_td` | Thermodynamic potential, from scaling the physical interaction in the action |
| `kinetic_op` | Operator kinetic energy, from the physical even-bead forces and the full ring centroid |
| `kinetic_cv`, `kinetic_prim` | Thermodynamic kinetic energy, in centroid-virial and primitive forms, including the explicit mass derivative of the force-squared term |
| `kinetic_cv_atoms`, `kinetic_cv_tensors` | Per-atom and tensor forms of the centroid-virial mass derivative |
| `centroid_dipole` | For polar models, mean physical dipole on the even beads of the continuous path |
| `centroid_forces` | Bead mean of the effective action forces |
| `energy` in the log | `potential + kinetic_cv` |
| `conserved` | Extended ring-polymer Hamiltonian including the force-squared term and thermostat heat |

Use the even beads (`result.trajectory[:, ::2]` with `beads_in_trajectory=True`) for position operators such
as radial distribution functions. The operator and thermodynamic estimates can differ at finite $P$.

```bash
python examples/pimd/eco_water.py --model /path/to/off23-small.tmace --suzuki-chin --out build/water_sc.json
```

This sweep reports energies and wall time for Suzuki–Chin, Eco and Trotter at equal bead counts. The Trotter
rows also include TI-reweighted energies and the effective sample fraction for each walker. Pass two bead
counts to `--reference` to compare independent Trotter runs. The larger count supplies the reference for
the sweep. To compare costs at a specified energy tolerance, analyze the saved JSON:

```bash
python examples/pimd/eco_water.py --assess build/water_sc.json --energy-tolerance 1
```

The tolerance is in meV per molecule. An energy passes when its absolute difference from the
high-bead reference plus two combined standard errors fits within that tolerance (add `--walker-sem` to take the
standard errors from the scatter of the walker means, as {doc}`pimd` recommends). The report
names the shortest measured run for which both energies pass, provided a second independent
reference count also passes. Unknown uncertainty precludes a pass. A resumed trajectory has
unknown elapsed time. Trotter and its TI reweighting share one simulation timing, which excludes
offline analysis. Inspect the recorded TI weight fractions and the independently estimated RDFs
alongside this energy screen. Two standard errors are an approximate uncertainty margin.

**32 waters at 300 K (#529, #373).** MACE-OFF23 small (fp32) on an A100-PCIE-40GB, with eight walkers of 3 ps at
0.25 fs, the first picosecond discarded. The reference is Trotter at 64 beads, whose own kinetic energy is still
about 2 meV/molecule short of the converged value judging by the 1/P² trend of Trotter. Differences from it are in meV
per molecule. The bound is the larger of |ΔV| and |ΔK_cv| plus two combined standard errors. The GPU was shared with
other test processes, so the wall times are indicative; the per-step ratios match an unshared pilot within 15%.

| Scheme | P | ΔV | ΔK_cv | Bound | ms/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trotter | 16 | −23.8 ± 1.7 | −26.5 ± 0.5 | 27.4 | 10.4 |
| Trotter, TI-reweighted | 16 | +2.1 ± 2.0 | −0.7 ± 1.8 | 6.1 | 10.4 |
| Eco | 16 | −4.9 ± 1.7 | −5.0 ± 0.5 | 8.3 | 10.4 |
| Suzuki–Chin | 16 | −1.1 ± 1.7 | −2.1 ± 0.5 | 4.4 | 22.9 |
| Trotter | 32 | −1.5 ± 1.8 | −5.4 ± 0.5 | 6.4 | 19.8 |
| Eco | 32 | +2.5 ± 1.8 | +2.0 ± 0.5 | 6.1 | 18.1 |
| Suzuki–Chin | 32 | +3.1 ± 1.8 | +2.3 ± 0.5 | 6.6 | 34.7 |
| Trotter (reference) | 64 | — | — | — | 42.2 |

At eight beads every scheme is 25–75 meV/molecule off. Within 5 meV/molecule only Suzuki–Chin at 16 beads
passes, at about half the cost of the 64-bead reference. At a looser tolerance of about 6.5 meV/molecule, the
TI-reweighted 16-bead Trotter run passes at less than half the cost of Suzuki–Chin. The two are within each
other's errors, so with more sampling the ranking at 5 meV/molecule could change. Against 64 beads, this pointed to Suzuki–Chin
for tight energy targets at 16 beads and TI-reweighted Trotter otherwise; the 128-bead comparison below changes that. The report is archived in
`bench/baselines/pimd-water-schemes-a100-2026-11-27/water-300K.json`.

**A 128-bead reference (29 November).** The same box and settings with 16 walkers, a 128-bead Trotter reference and
a 64-bead check (`bench/baselines/pimd-water-schemes-a100-2026-11-29/water-300K-ref128.*`). The 64-bead reference is
resolved low: ΔK_cv = −2.26 ± 0.35 and ΔV = −2.72 ± 1.24 meV/molecule against 128 beads, so every difference from 64
beads above is offset by about that much. Against 128 beads, in meV/molecule:

| Scheme | P | ΔV | ΔK_cv | Bound | Wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trotter | 16 | −27.9 ± 1.1 | −28.0 ± 0.4 | 30.2 | 208 |
| Trotter, TI-reweighted | 16 | −1.4 ± 1.4 | −2.9 ± 1.6 | 6.1 | 208 |
| Eco | 16 | −7.9 ± 1.2 | −7.4 ± 0.3 | 10.3 | 210 |
| Suzuki–Chin | 16 | −2.8 ± 1.2 | −4.0 ± 0.4 | 5.1 | 395 |
| Trotter | 32 | −5.0 ± 1.3 | −8.0 ± 0.3 | 8.7 | 406 |
| Trotter, TI-reweighted | 32 | +3.4 ± 1.3 | +0.6 ± 0.7 | 6.0 | 406 |
| Eco | 32 | −0.1 ± 1.2 | −0.7 ± 0.3 | 2.6 | 413 |
| Suzuki–Chin | 32 | −1.2 ± 1.2 | +0.2 ± 0.4 | 3.6 | 783 |
| Trotter (check) | 64 | −2.7 ± 1.2 | −2.3 ± 0.4 | 5.2 | 738 |

Within 5 meV/molecule only Eco and Suzuki–Chin at 32 beads pass, and Eco costs half as much (34 against 65 ms/step).
At 16 beads Suzuki–Chin misses by 0.1 meV on the potential and has a resolved kinetic-energy bias of −4.0 ± 0.4
meV/molecule (1.1%); TI-reweighted Trotter misses on the kinetic energy at 16 and the potential at 32 beads, and its
weights are already uneven here (effective sample fractions 0.09-0.10, below the 0.1 at which TurboMACE warns that
the reweighted mean and error are unreliable). For a 5 meV/molecule target in a system like this, use Eco at
32 beads. Suzuki–Chin wins in none of the measured cases: at 32 beads it costs twice Eco's time for a larger bound, and
at 16 beads it costs about as much as Eco at 32 (395 against 413 s, from runs on different nodes) for twice the bound.
