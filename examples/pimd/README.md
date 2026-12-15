# Path-integral MD examples

Runnable examples of `turbomace.pimd` (see the [path-integral MD guide](https://turbomace.readthedocs.io/en/latest/guide/pimd.html)):

| Script | Shows |
| --- | --- |
| `classical_vs_pimd.py` | Classical (P = 1) against quantum (P = 32) water: centroid-virial kinetic energy and hydrogen delocalisation |
| `isotope_substitution.py` | H2O against D2O with isotope masses (same potential) |
| `cayley_bcocb_water.py` | Larger timesteps: the Cayley step with the BCOCB splitting against the exact step at 0.25 fs, and RPMD correlation functions with the Cayley step |
| `liquid_water.py` | Liquid-water qualification (#146): per-element kinetic energies, bead RDFs, D2O, convergence in P and timestep, throughput |
| `slab_hydrogen.py` | Hydrogen on a Cu(100) slab with its bottom layers fixed (`FixAtoms`, #527): the hydrogen's quantum kinetic energy parallel and perpendicular to the surface, and a restart from a checkpoint halfway. Needs a model of Cu and H (default MACE-MP-0 medium, `~/.cache/mace/MACE-MP-0_medium.tmace`) |
| `eco_water.py` | Economised (Eco) against Trotter springs (#373): bead sweeps of liquid water's energies, bead spread and RDFs against a converged Trotter reference, with wall times |
| `water_spectra.py` | TRPMD against classical power spectra of liquid water: the quantum red shift of the O-H stretch |
| `water_fractionation.py` | Liquid-vapour D/H fractionation of water from one run per phase, every H substituted on its own by free-energy perturbation (`isotope_fep(..., per_atom=True)`), against experiment |
| `plumed_passthrough.py` | A water angle wall in classical MD and centroid PIMD with separate PLUMED records |
| `umbrella_restart.py` | Batched PLUMED umbrella windows on the malonaldehyde proton-transfer coordinate, interrupted and restarted, with MBAR/WHAM centroid PMFs, bootstrap errors and window overlap |
| `malonaldehyde_kie.py` | The H/D kinetic isotope effect of malonaldehyde's intramolecular proton transfer by PI-FEP along `r(O1-H) - r(H-O2)` (`kinetic_isotope_effect(..., cv=DistanceCV(...), reactant="bound")`, #536), substituting the transferring proton only: the centroid free-energy profile, the isotope shift along it and the flux factors' ratio |

They use MACE-OFF23 small from `~/.cache/mace/MACE-OFF23_small.tmace` by default (export one with
`turbomace-export`, or pass `--model`), on the GPU when there is one. `--synthetic` swaps in a small random MACE
model to check the workflow quickly. Its numbers mean nothing physically.

```bash
python examples/pimd/classical_vs_pimd.py
python examples/pimd/isotope_substitution.py
python examples/pimd/water_fractionation.py
python examples/pimd/water_spectra.py
python examples/pimd/liquid_water.py --out liquid_water.json
python examples/pimd/eco_water.py --out eco_water.json
python examples/pimd/slab_hydrogen.py
python examples/pimd/malonaldehyde_kie.py
export PLUMED_KERNEL=$PWD/.conda/plumed/lib/libplumedKernel.so
python examples/pimd/umbrella_restart.py --run-dir /tmp/pt
python examples/pimd/plumed_passthrough.py --run-dir /tmp/angle
```

Both PLUMED examples use PLUMED 2.10.2 (`build_tools/install_plumed.sh`). For the angle example,
choose a new output directory each time. With the [optional extension](../../build_tools/README.md#optional-plumed-batch-extension)
and a CUDA model, add `--backend native --overlap` to run PLUMED during inference.
