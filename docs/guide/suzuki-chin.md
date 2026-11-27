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
high-bead reference plus two combined standard errors fits within that tolerance. The report
names the shortest measured run for which both energies pass, provided a second independent
reference count also passes. Unknown uncertainty precludes a pass. A resumed trajectory has
unknown elapsed time. Trotter and its TI reweighting share one simulation timing, which excludes
offline analysis. Inspect the recorded TI weight fractions and the independently estimated RDFs
alongside this energy screen. Two standard errors are an approximate uncertainty margin.
The 32-molecule production comparison remains outstanding.
