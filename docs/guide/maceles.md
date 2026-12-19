# Evaluate latent charges with MACELES

A MACELES model predicts a latent charge on each atom and adds the long-range interaction of these charges to its short-range energy. Forces and stress include the response of the latent charges to geometry. Export requires mace-torch with the `les` package.

```bash
turbomace-export MACELES-OFF_small_converted.model -o maceles.tmace
```

```python
from ase.build import molecule
import turbomace as tm

water = molecule("H2O")
model = tm.load("maceles.tmace")
out = model.compute(water, node_energy=True)
print(out["latent_charges"], out["les_energy"], out["les_node_energy"])
```

`les_energy` is the long-range energy per system. `les_node_energy` partitions this energy over atoms, and `node_energy` includes both local and long-range contributions. Each sums to the corresponding system energy. The ASE calculator makes the latent charges available as `atoms.get_charges()`.

## Boundary conditions and devices

Fully periodic systems use a reciprocal-space sum. Fully open systems sum over atom pairs. Partially periodic systems are unsupported. Export supports single-head monopole models such as MACELES-OFF. Dipole, quadrupole, induced-charge and external-field extensions require different energy terms and are rejected.

CPU and CUDA evaluate the long-range term in fp64. Metal uses the fp64 host implementation with fp32 features. HIP is unsupported. [Molecular dynamics](md.md), [Structure relaxation](relax.md), [ASE, torch-sim and PyTorch](interfaces.md) and periodic CUDA [Distribute one structure across GPUs](large-systems.md) use the same potential. The reciprocal-space strain terms have no per-atom virial.

## Use particle mesh for large periodic cells

By default, all systems use the direct sum. Set `TM_LES_MESH` **before loading** a CPU or CUDA model to choose a minimum periodic atom count for the mesh approximation. Open systems continue to use the direct sum.

```bash
TM_LES_MESH=10000 python run_maceles.py
```

The default spline order is 10 and oversampling is 2. Check the energy and force errors against the direct sum for your cell. At these defaults, tests require relative errors of 10⁻⁶ for energy and 10⁻⁵ for forces, strain and per-atom energy against their largest entries. Mesh interpolation can leave a small net force and a changing cell can cross a mesh-size boundary. Distributed calculations use the direct sum. See [Options and environment variables](../reference/configuration.md) for mesh controls.
