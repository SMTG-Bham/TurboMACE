# Historical simulation recordings

`md.npz` and `relax.npz` were recorded with the string API at `3b5e492`
and committed with their recorder in `09542e7`. `relax_45.npz` was recorded
with the corrected FIRE variants and committed in `a1fb7c4`; its `fire2_*`
cases were recorded again for #517 (`record_45.py fire2_`, on BlueBEAR's
cluster environment: FIRE 2.0 now evaluates the forces after its half step
back), and its other arrays were kept byte for byte. `md_aniso.npz` holds the
`npt_*_aniso_*` cases, recorded on macOS arm64 after the full-cell barostat was
corrected for #1083 (`record_aniso.py`); the same cases in `md.npz` are no
longer compared. The original
recordings did not retain package versions or platform metadata. Keep these
files unchanged unless a deliberate simulation change requires new references.

The NPT recordings store the energy and derivatives just before CRescale
moves the cell. The replay checks this energy against the final log row.
For the calculator returned with the scaled cell (#1126), the test evaluates
the Lennard-Jones potential separately at the recorded positions and cell.
All recorded trajectories, cells, velocities and logs retain their original
comparisons and tolerances.

The fixed-cell 13-atom cluster now uses the atom indices from those recordings:
`[28, 7, 10, 17, 21, 25, 15, 14, 12, 23, 26, 24, 20]`. The old expression
selected the closest FCC atoms with an unstable `numpy.argsort`; equal radii
make its tie order depend on the NumPy implementation. That changed which
atoms received each seeded displacement. Simply selecting a stable sort also
chooses a different boundary atom. All three saved FIRE variants independently
identify the same original indices: their final positions are within 0.115 Å
of those lattice sites.

On 11 November 2026, the original Python recorder revisions were replayed with
the fixed atom identities on Linux x86-64, Python 3.11.5, NumPy 1.26.4,
PyTorch 2.8.0+cpu and ASE 3.29.0, with one numerical-library thread. They used
the same native neighbour-list extension as the current tests. All **987
arrays** from the historical Python implementations were byte-identical to the
current implementations. The historical Python algorithms therefore reproduce
current results exactly under today's native/runtime stack. The remaining
differences from the stored files are consistent with numerical-stack drift
rather than the API refactor; the original native extension was not replayed.
No saved `.npz` was regenerated.

After correcting the input, all keys, shapes, dtypes, step counts, flags and
non-finite masks matched. The largest absolute floating differences were:

| Field | Maximum difference |
| --- | ---: |
| Positions | 8.58e-13 Å |
| Cell | 1.51e-12 Å |
| Energy | 6.64e-14 eV |
| Forces | 9.80e-14 eV/Å |
| Stress | 6.67e-15 eV/Å³ |
| Logged volume | 1.18e-11 Å³ (reference about 1183 Å³) |

`assert_record_matches` therefore permits `atol=rtol=1e-12` only when comparing
floating fields to these cross-environment recordings. Discrete fields and
array contracts remain exact. The tests also repeat every case in the current
environment and compare those results exactly; speculative MD chunks are
compared exactly with one-sync-per-step runs. Comparator regression cases
reject changed counts/status, missing/extra fields, shape/dtype changes,
unexpected NaNs and 1e-9 energy/force perturbations. Engine accuracy targets
and same-environment determinism requirements are unchanged.
