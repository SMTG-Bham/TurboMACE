# Path-integral MD examples

Runnable examples of `turbomace.pimd` (see the [path-integral MD guide](https://turbomace.readthedocs.io/en/latest/guide/pimd.html)):

| Script | Shows |
| --- | --- |
| `classical_vs_pimd.py` | Classical (P = 1) against quantum (P = 32) water: centroid-virial kinetic energy and hydrogen delocalisation |
| `isotope_substitution.py` | H2O against D2O with isotope masses (same potential) |
| `cayley_bcocb_water.py` | Larger timesteps: the default step, the Cayley step with the BCOCB splitting, and heavier hydrogens (`sampling_masses`), against BCOCB and Cayley at 0.25 fs; and RPMD correlation functions with the Cayley step |
| `liquid_water.py` | Liquid-water qualification (#146): per-element kinetic energies, bead RDFs, D2O, convergence in P and timestep, throughput |
| `ammonia_inversion.py` | Compare a J = 0 projected ring with a rigid-rotor instanton on the same potential (#1089). Supply `--model` with a trained N/H potential. |
| `slab_hydrogen.py` | Hydrogen on a Cu(100) slab with its bottom layers fixed (`FixAtoms`, #527): the hydrogen's quantum kinetic energy parallel and perpendicular to the surface, and a restart from a checkpoint halfway. Needs a model of Cu and H (default MACE-MP-0 medium, `~/.cache/mace/MACE-MP-0_medium.tmace`) |
| `eco_water.py` | Economised (Eco) against Trotter springs (#373): bead sweeps of liquid water's energies, bead spread and RDFs against a converged Trotter reference, with wall times |
| `water_spectra.py` | TRPMD against classical power spectra of liquid water: the quantum red shift of the O-H stretch |
| `water_fractionation.py` | Liquid-vapour D/H fractionation of water from one run per phase, every H substituted on its own by free-energy perturbation (`isotope_fep(..., per_atom=True)`), against experiment |
| `water_ti.py` | Takahashi-Imada reweighting of liquid water: energies at P = 8 and 16 against plain P = 64, and the effective sample size of the weights against system size |
| `dispersion_contraction.py` | Water with D3 on every bead against D3 on fewer beads (#137), or every few steps (`--cases 4/8`, #1069): paired energy and RDF errors, and speedups. Run it as `python -m bench.pimd contraction` |
| `tepigs_water.py` | Te-PIGS centroid correction for water (#534): label centroid forces, run the fitted correction, and compare its hydrogen spectrum with TRPMD. See [Centroid force matching](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html) for the fit between the stages |
| `umbrella_restart.py` | Batched PLUMED umbrella windows on the malonaldehyde proton-transfer coordinate, interrupted and restarted, with MBAR/WHAM centroid PMFs, bootstrap errors and window overlap |
| `plumed_passthrough.py` | One trusted PLUMED angle wall (passthrough input) in classical MD and on 4-bead centroids, each with its own COLVAR; `--backend native` uses the optional C++ context |
| `opes_walkers.py` | One OPES or metadynamics bias on the water angle, shared by walkers on MPI ranks. Needs `mpi4py` and a PLUMED kernel built with MPI (see [Share a PLUMED history across MPI walkers](https://turbomace.readthedocs.io/en/latest/guide/pimd.html#share-a-plumed-history-across-mpi-walkers)) |
| `malonaldehyde_kie.py` | The H/D kinetic isotope effect of malonaldehyde's intramolecular proton transfer by PI-FEP along `r(O1-H) - r(H-O2)` (`kinetic_isotope_effect(..., cv=DistanceCV(...), reactant="bound")`, #536), substituting the transferring proton only: the centroid free-energy profile, the isotope shift along it and the flux factors' ratio |
| `dispersion_contraction.py` | All-bead against contracted D3 on 32 waters at 300 K: energies, bead-resolved RDFs and speedups. `--fixed-paths` compares forces and estimators on the same paths, `--summarize FILE` reads an earlier report |
| `opes_walkers.py` | A PLUMED OPES bias on the bending angle of water, shared across MPI ranks. Needs `mpi4py`, a PLUMED kernel with OPES and `--run-dir` |
| `tepigs_water.py` | Te-PIGS centroid correction for water: writes the force-matching labels, then computes the spectrum with `--correction` ([guide](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html)) |
| `water_ti.py` | Takahashi-Imada reweighting of liquid water at P = 8 and 16 against plain P = 64, and the effective sample size of the weights against system size |

Unless a model is specified above, the examples use MACE-OFF23 small from `~/.cache/mace/MACE-OFF23_small.tmace` by default (export one with
`turbomace-export`, or pass `--model`), on the GPU when there is one. `--synthetic` swaps in a small random MACE
model to check the workflow quickly. Its numbers mean nothing physically.

```bash
python examples/pimd/classical_vs_pimd.py
python examples/pimd/isotope_substitution.py
python examples/pimd/water_fractionation.py
python examples/pimd/water_spectra.py
python examples/pimd/liquid_water.py --out liquid_water.json
python examples/pimd/eco_water.py --out eco_water.json
python examples/pimd/water_ti.py --out water_ti.json
python examples/pimd/slab_hydrogen.py
python examples/pimd/ammonia_inversion.py --model MODEL.tmace
python examples/pimd/malonaldehyde_kie.py
PLUMED_KERNEL=$PWD/.conda/plumed/lib/libplumedKernel.so python examples/pimd/umbrella_restart.py --run-dir /tmp/pt
PLUMED_KERNEL=$PWD/.conda/plumed/lib/libplumedKernel.so python examples/pimd/plumed_passthrough.py --run-dir /tmp/angle
```

For the ammonia comparison, use a trained potential with two stable
pyramidal minima. The example uses fp64 and exact radial evaluation. It
has no synthetic mode. To seed a colder instanton from a converged path,
keep the same model and relaxed endpoints.

```bash
python examples/pimd/ammonia_inversion.py --model MODEL.tmace --temperature 100 \
    --instanton-beads 24 --max-iter 1000 --save-path warm24.npy
python examples/pimd/ammonia_inversion.py --model MODEL.tmace --temperature 70 \
    --instanton-beads 48 --initial-path warm24.npy --instanton-tol 1e-6
```

The saved path initialises only the instanton. Vary the optimizer tolerance
and check that the action and splitting have settled. For the rings, repeat
with independent seeds, increase `--beads`, `--points` and `--replicas`, and
check equilibration and sampling length. The short defaults show the workflow.

For longer ring calculations, keep the sampler state and observations
in a separate directory per seed and setting. Here the second job
continues the same series to 20,000 total steps.

```bash
python examples/pimd/ammonia_inversion.py --model MODEL.tmace --steps 5000 \
    --run-dir nh3-seed7 --checkpoint-interval 250
python examples/pimd/ammonia_inversion.py --model MODEL.tmace --steps 20000 \
    --run-dir nh3-seed7 --checkpoint-interval 250 --rings-only
```

`--rings-only` skips the instanton calculation and its path files.
Each invocation prepares the same relaxed starting well. Keep the model,
device, seed and other ring settings fixed between jobs. The lengths
above illustrate how to resume a run. Check convergence independently.

For liquid examples that construct a water box, the initial oxygen sites are
at least 2.6 Å apart at 1 g/cm³. If a partial placement leaves too little room,
the generator retries with the same seeded random stream, up to 16 packings.
A restart can change a rare starting geometry that previously took more than
the allowed number of proposals. Save your prepared coordinates for exact
comparisons. The generator reports an error if placement or equilibration
fails.

The umbrella example needs PLUMED 2.10.2 (`build_tools/install_plumed.sh`).
