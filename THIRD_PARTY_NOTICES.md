# Third-party notices

TurboMACE's MACE inference implementation is MIT licensed. Its integrated
dispersion source, migrated from Vanderfast, is also MIT licensed.

The shipped D3/D4 reference tables and functional parameters derive from
simple-dftd3 and dftd4 (LGPL-3.0-or-later), and mctc-lib and multicharge
(Apache-2.0). See [the full dispersion notices](cpp/dispersion/THIRD_PARTY_NOTICES.md),
[pinned source records](cpp/dispersion/data/sources.toml), and
[D4 source records](cpp/dispersion/data/sources-d4.toml).

The corresponding licence texts are kept in `cpp/dispersion/data/licenses/`
and installed under `turbomace/licenses/dispersion/`, including in CPU-only
packages that contain the functional parameter tables.

## PLUMED wrapper (optional extension)

The optional `turbomace._plumed_native` extension, built only with `-DTURBOMACE_PLUMED_ROOT`, links PLUMED's
wrapper from the PLUMED installation given (`plumed/wrapper/Plumed.h` and `libplumedWrapper.a`, LGPL-3.0-or-later;
[PLUMED source and licence](https://github.com/plumed/plumed2/tree/v2.10.2),
[LGPL text](https://www.gnu.org/licenses/lgpl-3.0.html)). The PLUMED kernel is supplied separately at run time.
Default builds and packages omit this extension.
