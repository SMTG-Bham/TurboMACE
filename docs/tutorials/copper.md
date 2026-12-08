# Relax a copper crystal and run MD

Start with `copper.tmace` from the [first calculation](../getting-started/quickstart.md). This example assumes ASE and PyTorch are installed.

```python
from ase.build import bulk
from ase.io import write
import turbomace as tm
from turbomace.md import Langevin, MD, NVT
from turbomace.relax import NoCell, Relaxation

model = tm.load("copper.tmace")
atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
atoms.rattle(stdev=0.02, seed=7)
relaxed = Relaxation(model, cell=NoCell()).run(atoms, fmax=0.02)
if relaxed.failed or not relaxed.converged:
    raise RuntimeError("Relaxation did not converge")

driver = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0,
            seed=7, noise="hash")
run = driver.run(relaxed.atoms, temperature=300, steps=200)
if run.failed:
    raise RuntimeError(f"MD stopped at step {run.steps}")
write("copper-endpoint.extxyz", run.atoms)
print(run.steps, run.log["temperature"][-1])
```

The final temperature fluctuates around 300 K. This short run exercises the workflow. Use an equilibrated trajectory with a convergence check before estimating averages. See [Structure relaxation](../guide/relax.md) for variable-cell relaxation and [Molecular dynamics](../guide/md.md) for logging and continuing a run.
