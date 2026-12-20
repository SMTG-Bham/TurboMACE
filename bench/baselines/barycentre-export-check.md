# Can a barycentre replace angular features at export?

[Z. Keresztély et al., *BAD is Good*, v1](https://arxiv.org/pdf/2612.13189v1#page=5)
add a learned, geometry-dependent scalar embedding before conventional MACE
message passing. Their [3BPA comparison](https://arxiv.org/pdf/2612.13189v1#page=7)
suggests that a smaller correlation order can be useful when training a new model.
It does not establish a speedup or checkpoint equivalence for TurboMACE.

## A collision for a proposed shortcut

Consider replacing a trained network's angular information with just radial
and species features and the local barycentre projections of equations 20–23.
At the centre of an environment with neighbours at ±p and ±q, all four
vectors have the same length and species. Each learned radial channel
therefore applies the same scalar weight to all four vectors. Their sum
vanishes and so does every projection onto it, independent of the angle.
A subsequent scalar network sees identical inputs in both geometries.
Keep the outer atoms beyond mutual cutoff and each outer atom sees only
the centre at a constant distance. Scalar message passing over these inputs
cannot recover the angle.

The full paper architecture keeps angular message passing. The argument above
only rules out this particular substitution. The paper's other descriptors,
such as the quadrupole, can also distinguish this pair.

## Reproduce with a trained model

Baskerville CPU job 1022075, 18 December 2026. TurboMACE
`37ec70192d5f97af315a13550fcff29132b540b9`, original r2SCAN program SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.
This synthetic environment tests function equivalence. It says nothing about
physical accuracy on a silicon dataset.

```python
import numpy as np
from ase import Atoms
import turbomace as tm

model = tm.load("r2scan.tmace", device="cpu", precision="fp64", radial="exact")
for cosine in (0., 0.1):
    p = 4.5 * np.array([1., 0., 0.])
    q = 4.5 * np.array([cosine, np.sqrt(1 - cosine**2), 0.])
    r = np.stack([p, -p, q, -q])
    assert np.all(r.sum(axis=0) == 0)
    d = np.linalg.norm(r[:, None] - r[None, :], axis=-1)
    assert d[np.triu_indices(4, 1)].min() > model.r_max > 4.5
    atoms = Atoms("Si5", positions=np.vstack([np.zeros(3), r]), pbc=False)
    out = model.compute(atoms, forces=True, stress=False, node_energy=True)
    print(np.ravel(out["energy"])[0], np.asarray(out["forces"]).reshape(-1, 3)[1, 1])
```

| Cosine | Nearest outer pair (Å) | Energy (eV) | y force at +p (eV/Å) |
|---:|---:|---:|---:|
| 0 | 6.364 | −21.480630952 | ≈0 |
| 0.1 | 6.037 | −21.482239346 | 0.003557259 |

## What to try for speed

Train or distil a smaller model with the extra descriptor. Compare to a
plain student with the same reduced width and correlation order. Keep the
cutoff and training set fixed. Measure held-out energies, forces and stresses,
including near-centrosymmetric crystals and distorted cells. Time full
force and stress inference on the same inputs, including the derivative
through the local barycentre. The B200 and RTX 3060 results for ordinary
r2SCAN are independent of this proposal.

The descriptor needs a weighted vector sum per centre, followed by a second
edge traversal for the projections and nonlinear map. Weighted radial
functions could use spline tables. The projection sum alone can reduce
to a squared vector norm, but the nonlinear map in equation 23 intervenes
before summation. Also, TurboMACE's first-layer [CUDA basis path](../../cpp/src/cuda/cuda_conv.cu)
requires species-only scalar input. Adding the descriptor to that input
introduces geometry derivatives and can cost that optimisation. Include
this loss when deciding whether reducing the model pays off.
