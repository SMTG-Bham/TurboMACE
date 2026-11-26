# Fixed-cell crystal free energies

Use a relaxed periodic supercell, its potential energy and the full Cartesian Hessian in atom-major order. The reference
checks the three rigid translations and the stability of every internal mode. The Hessian costs dense storage
proportional to the square of the atom count.

```python
from turbomace.vibrations import Vibrations
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy

vibrations = Vibrations(model).run(relaxed_supercell)
reference = HarmonicCrystal.from_vibrations(vibrations)
f = crystal_free_energy(reference, model, beads=16, temperature=300, run_dir="phase-I",
                        points=4, mass_points=6, replicas=2, checkpoint_interval=1000)
print(f.harmonic, f.anharmonic, f.quantum.delta_f, f.free_energy, f.error)  # eV per cell
```

The reference includes the classical free energy of the internal oscillators and a free centre of mass with partition
factor $V/\Lambda_M^3$, where $M$ is the cell's total mass and $\Lambda_M=\sqrt{2\pi\hbar^2/(M k_B T)}$.
The site energy sets the absolute potential energy origin. The first sampling stage uses one bead and fixes the
centre of mass. Gauss–Legendre walkers sample $(1-\lambda)V_{\rm harm}+\lambda V$ and integrate
$\langle V-V_{\rm harm}\rangle_\lambda$. The second stage integrates the quantum excess along the mass path on the
physical potential. Free translation has zero quantum excess in the Boltzmann path integral used here.

Each result refers to one labelled, localized crystal basin. Account for degeneracies of the phases being compared.
The calculation assumes translational invariance and sustained localization about the reference sites. Use a separate
run directory for each crystal and convergence setting. Repeating the same call restores the two stages. The reported
error combines their sampling errors. Check the bead count, quadrature nodes, sampling time, integration timestep,
supercell and the physical model when comparing polymorphs. The result is the Helmholtz free energy at the input
volume. A Gibbs free energy also requires treating the cell's volume distribution or its free-energy dependence on
volume. [Kapil and Engel (2022)](https://doi.org/10.1073/pnas.2111769119)
