# Charge and spin features

Some MACE models condition on per-system features such as total charge and total spin (`embedding_specs` in mace-torch). TurboMACE supports these on CPU and CUDA. The embedding does not depend on positions, so it is evaluated on the host and handed to the engine as an extra input. When every feature is per system (charge and spin), it is evaluated once per system, and the CPU and CUDA engines gather each atom's row through the graph's system index; the rows are reused while the feature values do not change, so a simulation step does no embedding work, no upload and, on CUDA, no host read of the system array, and small CUDA systems replay a CUDA graph as models without an embedding do. Features declared per atom (and Metal) use per-atom rows evaluated on every call.

## Providing features

::::{tab-set}
:::{tab-item} ASE
Set them in `atoms.info`. The keys `total_charge` and `total_spin`, or the aliases `charge` and `spin`, are accepted.

```python
atoms.info["charge"] = -1
atoms.info["spin"] = 2
res = model.compute(atoms)
```
:::
:::{tab-item} torch-sim
The state's `charge` and `spin` attributes (or `total_charge` and `total_spin`) are used.
:::
:::{tab-item} Graph API
Pass a dictionary keyed by the feature names declared in the model.

```python
res = model.compute_graph(g, features={"total_charge": [0.0], "total_spin": [1.0]})
```
:::
::::

## Defaults and validation

If a feature is missing and has a default, the default is used: `total_charge` defaults to `0.0` and `total_spin` to `1.0`. A missing feature with no default raises `ValueError`; it is not silently filled with zero. Values are validated before embedding: they must be real and finite, have the right number of rows (one per system or per atom, as the model declares), and categorical values plus their offset must be valid integer class indices.

## Caching

The ASE calculator recomputes when the effective charge or spin changes, including in-place changes to `atoms.info`, and when a feature is removed so that its default applies.

The model keeps the per-system rows of the last call keyed by the feature values (a copy of their bytes), so changing a value, even in place, always gives new rows. `TM_EMB_SYSTEM=0` evaluates per-atom rows on every call instead (A/B).

:::{note}
Only synthetic models cover the embedding code paths so far; trained foundation models that use `embedding_specs` (for example OMOL) have not been run yet.
:::
