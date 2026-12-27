# Compressed MACE-POLAR inputs on CPU, 26 December 2026

The failure in [#1119](https://github.com/SMTG-Bham/TurboMACE/issues/1119) depends on the geometry.
Two checks distinguish sensitivity to the input lookup from amplification later in the model.
Keep fp64 for these cells. The existing numerical thresholds still apply.

## Round one input at a time

AMD EPYC 9V74, GCC 14, OpenBLAS, one thread, exact radial MLPs. With the original
fp64 exports, all 75 CPU predictions passed against the fp64 reference executor.
The native fp32 run failed the scaled stress threshold of 2 × 10⁻⁵ eV/Å³ on
0, 3 and 7 of the 25 frames for S, M and L respectively.

In each control, round selected rows of the initial `h0` table to fp32, then
store them as fp64. Everything else stays in fp64. Each table entry below is
the maximum absolute stress error over all 25 frames, divided on each frame
by the larger of 1 and its largest absolute reference stress component.

| Model | Hydrogen only | Oxygen only | Both |
| --- | ---: | ---: | ---: |
| MACE-POLAR-1-S | 1.14e-8 | 4.56e-9 | 1.60e-8 |
| MACE-POLAR-1-M | 1.23e-5 | 4.22e-5 | 5.45e-5 |
| MACE-POLAR-1-L | 1.11e-5 | 5.21e-5 | 4.10e-5 |

All energy checks passed. Only `rattle-0.02-seed-2` exceeded the derivative
thresholds. Rounding oxygen changed the largest coefficient by 5.09e-9 in M
and 6.55e-9 in L. Either change sufficed to break the stress limit. In L the
scaled force error also reached 2.77e-4 eV/Å. Rounding hydrogen as well
reduced the errors in L. Cancellation matters.

Run from the checkout with trusted MACE-POLAR-1 models exported in fp64.
For example, the last command should write the full report and exit with
status 1 on the L checkpoint below.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
turbomace-export MACE-POLAR-1-L.model -o polar-L.tmace
python -m bench.polar_precision --model polar-L.tmace --precision fp64 --output original.json
python -m bench.polar_precision --model polar-L.tmace --precision fp64 --round-embedding O --output oxygen.json
```

Repeat with `H` and `HO`, then with M and S. The reference always uses
the original embedding. The original checkpoint SHA-256 values were

| Size | Checkpoint |
| --- | --- |
| S | `e4495612037b3b3312633182882a38a694ecac9ea0be2b9889ac0b2a84a99510` |
| M | `fab8b8713c832f31a2a853aaa22fd638be8a369cbf5095e6b3e982a18d10e93a` |
| L | `9f65f8dc6ddaff1d631e299cb531376a7da5e68d1bef04f34a2d5073d5ef114b` |

## Test the original L cell separately

The original L cell passes every fp64 embedding control. In native fp32,
one of the changes that matters here is at the input to `fu0_dq_g2`.
The oxygen value at scalar column 57 (zero-based) moves from −1.2455572
to −1.2452444. It controls a sigmoid multiplier of a vector channel.

To measure the sensitivity, add the difference between the two inputs to
the corresponding bias in a disposable copy. Repeat in the opposite direction.
The offset applies to **both atoms** and uses the reference value for each
frame. It cannot be used to correct new predictions. These are the maximum
absolute stress errors against native fp64, scaled as above.

| Structure | Native fp32 | Towards fp64 | Away from fp64 |
| --- | ---: | ---: | ---: |
| Base | 2.67e-5 | 9.20e-6 | 4.96e-5 |
| Rattle 0.02 Å, seed 2 | 7.05e-4 | 7.05e-4 | 7.07e-4 |

This control demonstrates amplification at the gate. It cannot locate the
source of the input error. The displaced cell remains sensitive elsewhere.
Check all frames before evaluating a precision change.

The following uses the internal CPU debug layout at this revision with
memory reuse disabled. The first block contains 64 scalars per atom,
followed by a block of 32 vectors per atom. Run as `TM_PLAN=0 python probe.py`
with the same thread settings as above and the L export only.

```python
from dataclasses import replace
import numpy as np
from turbomace import Program, load
from bench.polar_precision import compressed_cells, compare

p = Program.load("polar-L.tmace")
op, = [o for o in p.ops if o.output == "fu0_dq_lm" and o.op == "linear"]
key = op.params["b0"]
assert p.tensors[key].shape == (64,)


def check(model, atoms):
    result = model.compute([atoms])
    values, _ = model.engine.debug_value(model.value_ids[op.output])
    assert len(values) == 2 * (64 + 3 * 32)
    return np.asarray(values)[:128].reshape(2, 64)[1, 57].item(), result


ref = load(p, device="cpu", precision="fp64", radial="exact")
low = load(p, device="cpu", precision="fp32", radial="exact")
cells = dict(compressed_cells())
for name in ("base", "rattle-0.02-seed-2"):
    target, expected = check(ref, cells[name])
    value, actual = check(low, cells[name])
    print(name, target, value, compare(actual, expected, 2)["stress"])
    for sign in (1, -1):
        bias = p.tensors[key].copy()
        bias[57] += sign * (target - value)
        probe = replace(p, tensors={**p.tensors, key: bias})
        test = load(probe, device="cpu", precision="fp32", radial="exact")
        shifted, got = check(test, cells[name])
        print(sign, shifted, compare(got, expected, 2)["stress"])
        del test
```
