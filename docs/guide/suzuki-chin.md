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
rows also include TI-reweighted energies. The high-bead Trotter run provides the reference. Compare errors
and elapsed time at the accuracy required for the observable of interest. The 32-molecule production
comparison remains outstanding.
