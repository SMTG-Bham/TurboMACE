# Which errors change when only the energy offsets are fitted?

An element shift can remove much of an apparent energy gain without
changing forces or stresses. Measure the errors with this shift before
judging a final readout fit. On four held-out slabs the joint readout
fit cut the force and stress errors but increased the energy error.

## Four elements in one fit and two separate fits

Use the [mlearn structures and OMAT-0 medium export](materials-transfer-cpu-2026-12-26.md#protocol)
from the earlier periodic comparison. Keep the same train, validation and
test IDs. For the combined set concatenate the files for Ni/Cu and Si/Ge,
metals first, separately within each split. The combined train, validation
and test sets have 8, 4 and 4 structures. The separate sets have 4, 2
and 2 each. Every structure contains one element, so all four offsets
are determined in the joint fit and both offsets in each separate fit.

Compare the following **test RMSEs**. Within each pair, the first number
uses only the element offsets fitted on the training energies. The second
also changes the final readout weights. Energy is total energy per
structure. Forces pool all Cartesian components. Stress pools the six
ASE components with each structure weighted equally.

| Fit | Energy (meV) | Forces (meV/Å) | Stress (GPa) |
| --- | ---: | ---: | ---: |
| Combined | 223.76 / 336.61 | 88.74 / 37.73 | 0.636 / 0.350 |
| Ni/Cu | 46.28 / 48.20 | 22.96 / 24.24 | 0.809 / 0.648 |
| Si/Ge | 313.04 / 241.05 | 123.38 / 77.19 | 0.3933 / 0.3932 |

On Ni/Cu the original validation energy RMSE was 3,213.59 meV per
structure. The offsets alone reduced it to 3.40 meV. The joint fit
gave 7.74 meV. The score compares with the original model and would
miss that distinction without a separate control. Passing the validation force limit does not bound the test
force error. None of these test sets is large enough to rank training
methods. For the [mlearn download](https://doi.org/10.6084/m9.figshare.22721047.v2)
([source study](https://doi.org/10.1021/acs.jpca.9b08723)), use the
same convention as the earlier check. Interpret stress
as positive under compression in kbar, scaled by the entire cell volume,
and convert it with `-0.1 * ase.units.GPa`. The sign was checked against
other cells. The absolute scale remains an assumption.

## Reproduce

Use the trusted fp64 `mace-omat-0-medium.model` file identified in the
earlier comparison with PyTorch 2.8.0+cpu, ASE 3.30.0 and NumPy 2.3.5.
Run on one CPU thread with [the readout refit](https://github.com/osoulas/mace-lean/blob/f666778/python/mace_lean/refit.py)
and TurboMACE. Supply the original files for the separate fits.
For the combined fit use the concatenated files.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mace_lean_refit mace-omat-0-medium.model train.xyz validation.xyz fitted.model \
    --batch-size 4 --stress-weight 10 --max-force-ratio 1.03
```

All fits have 144 weights. Choose among energy weights 0.004, 0.03,
0.1, 0.3, 1 and 3 and penalties from 10⁻¹² through 1 in powers of ten.
Leave the force weight at one. Reject a validation force increase above
3%. Minimise the sum of the three validation RMSEs divided by their
respective original values. Keep the original in a tie. Use no test
data in these decisions.

Validation energies below are in meV per structure, first with just
the offset and then with the joint fit. Forces and stresses use the
joint fit.

| Fit | Energy weight | Penalty | Energy (meV) | Force (meV/Å) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | 0.1 | 0.0001 | 335.80 / 252.73 | 72.05 | 0.001570 |
| Ni/Cu | 0.004 | 1 | 3.40 / 7.74 | 17.50 | 0.004055 |
| Si/Ge | 0.3 | 0.0001 | 474.88 / 115.34 | 127.89 | 0.001387 |

Use `valid.errors(train.fit_offsets())` to obtain the control on validation
data. For an independent check, form the matrix of atom counts by element
in each training cell. Solve against reference minus original total energies
with `numpy.linalg.lstsq` and relative cutoff 1e-10. Apply those same
coefficients to the held-out counts. For the fitted column, export the
updated checkpoint and run the native fp64 CPU engine with exact radial
networks. The re-exported validation RMSEs matched the selection report
to within 1e-10 in eV, eV/Å and eV/Å³. Exporting just the offsets
with `apply_fit(program, train.fit_offsets(), train)` preserved all
validation and test forces and stresses exactly.
