# Relax a batch of copper crystals and run MD

Start with `copper.tmace` from the [quickstart](../getting-started/quickstart.md). Here we relax three 32-atom crystals in one call. Each starts with the same small atomic displacements but a different lattice constant. `NoCell()` keeps each volume fixed so the atoms can relax without losing that difference.

{download}`Download copper_md.py <../../examples/copper_md.py>` and run `python copper_md.py` in the directory containing `copper.tmace`.

```{literalinclude} ../../examples/copper_md.py
:language: python
:end-before: driver = MD
```

The output gives one row per input, in order. Look for `converged = True` in all three rows. Each crystal stops when its largest atomic force falls below 0.02 eV/Å. Now take the middle crystal (3.6 Å) and reuse the loaded model for 200 steps of molecular dynamics at a target temperature of 300 K.

```{literalinclude} ../../examples/copper_md.py
:language: python
:start-at: driver = MD
```

Open `copper-endpoint.extxyz` in an ASE-compatible viewer to see the final configuration after 0.2 ps. To save intermediate frames or continue from the final velocities, see [Molecular dynamics](../guide/md.md).

On a CUDA-enabled installation, change the model's device to `"cuda:0"` to run the same workflow on an NVIDIA GPU. For measured GPU throughput on larger cells, see [Performance](../performance.md#typical-speed).
