# User guide

Each page of the guide starts from a task, shows the code, and then lists the options that matter.
All examples assume a model converted with `turbomace-export` and saved as `model.tmace`
({doc}`export`), and that the model contains the elements the example uses.

```{mermaid}
:alt: Convert a mace-torch model once, load it on a device, then compute directly, through ASE, torch-sim, PyTorch or LAMMPS, or with the batched relax and MD drivers.
:align: center

flowchart LR
    A("Convert<br/>turbomace-export") --> B[(".tmace")]
    B --> C("Load<br/>tm.load")
    C --> D("Compute<br/>compute · ASE · torch-sim<br/>torch op · LAMMPS")
    C --> E("Simulate<br/>relax · md")
```

**Computing:** {doc}`compute` covers loading a model and evaluating structures; {doc}`interfaces`
and {doc}`lammps` cover using TurboMACE from other software. {doc}`training` gives second derivatives and weight
gradients (training and fine-tuning) through a slower pure-torch path.

**Simulating:** {doc}`relax` and {doc}`md` are TurboMACE's own batched drivers. They
run many structures at once on one device, without ASE or torch-sim in the loop.
{doc}`constraints` and {doc}`dispersion` work with all of them; {doc}`polar` covers models with long-range
electrostatics (MACE-POLAR) and {doc}`maceles` those with a latent Ewald term (MACELES, on the CPU and CUDA
engines). {doc}`pimd` adds nuclear quantum effects with batched path-integral MD.

**Vibrational analysis:** {doc}`vibrations` batches molecular and periodic displacement forces through
TurboMACE, uses ASE for the analysis, and passes the results to ASE thermochemistry.

**Scaling up:** {doc}`multi-gpu` spreads many structures over several GPUs; {doc}`large-systems`
splits one very large structure across GPUs; {doc}`hpc` shows Slurm job scripts; {doc}`gaudi` covers the Intel Gaudi2 backend (in development).

```{toctree}
:maxdepth: 1

compute
interfaces
training
lammps
relax
md
pimd
crystal-free-energy
pimd-coarse-graining
piglet
suzuki-chin
quantum-thermal-bath
vibrations
constraints
dispersion
polar
macefield
maceles
multi-gpu
large-systems
hpc
gaudi
export
hip-runtime-preparation
```
