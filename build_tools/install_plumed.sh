#!/usr/bin/env bash
# Build the PLUMED kernel used by turbomace.pimd's PLUMED bias and install the Python binding.
#
#   bash build_tools/install_plumed.sh [prefix]        # default prefix: .conda/plumed
#   export PLUMED_KERNEL=$PWD/.conda/plumed/lib/libplumedKernel.so
#
# The kernel is built from the official release tarball with the system C++ compiler and its OpenMP runtime
# (libgomp, the one TurboMACE links), without MPI by default. PLUMED_OPES=1 adds the OPES module (OPES_METAD,
# OPES_EXPANDED, ...); PLUMED_SYMFUNC=1 adds the symmetry functions (Q4, Q6, ...) with the modules they build on,
# for the Steinhardt CV oracle; PLUMED_MPI=1 builds with the MPI compilers (MPICXX, MPICC; default mpicxx, mpicc).
# conda-forge's plumed package is not used in .conda/dev
# because it switches OpenBLAS and the OpenMP runtime of that environment to LLVM's. The binding is installed
# with pip --no-deps into the active Python (PYTHON, default python3), so no other package changes.
set -euo pipefail

VERSION=2.10.2
BINDING=2.10.0  # latest PyPI binding of the 2.10 series; it loads any kernel with a compatible API
SHA256=42f097dd148275bbcd72034815655391d4743be06d1cea500ef848c84b8462dc  # plumed-src-2.10.2.tgz from the v2.10.2 release
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=${1:-$ROOT/.conda/plumed}
PYTHON=${PYTHON:-python3}
WORK=${WORK:-$ROOT/build/plumed-$VERSION}
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
URL=https://github.com/plumed/plumed2/releases/download/v$VERSION/plumed-src-$VERSION.tgz

mkdir -p "$WORK"
cd "$WORK"
if [ ! -f "plumed-src-$VERSION.tgz" ]; then
    curl -fL --retry 3 -o "plumed-src-$VERSION.tgz.part" "$URL"
    mv "plumed-src-$VERSION.tgz.part" "plumed-src-$VERSION.tgz"
fi
echo "$SHA256  plumed-src-$VERSION.tgz" | sha256sum -c -
rm -rf "plumed-$VERSION"
tar xzf "plumed-src-$VERSION.tgz"
cd "plumed-$VERSION"
flags=(--disable-mpi)
if [[ ${PLUMED_MPI:-0} == 1 ]]; then
    flags=(--enable-mpi)
    CXX=${MPICXX:-mpicxx}
    CC=${MPICC:-mpicc}
fi
modules=""
if [[ ${PLUMED_OPES:-0} == 1 ]]; then
    modules+="+opes"
fi
if [[ ${PLUMED_SYMFUNC:-0} == 1 ]]; then
    modules+="+symfunc+adjmat+volumes+clusters"
fi
if [[ -n $modules ]]; then
    flags+=(--enable-modules="$modules")
fi
./configure --prefix="$PREFIX" "${flags[@]}" --disable-python CXX="${CXX:-g++}" CC="${CC:-gcc}" > configure.log
make -j"$JOBS" > make.log
make install > install.log
echo "PLUMED $VERSION kernel: $PREFIX/lib/libplumedKernel.so"

# The binding loads the kernel named by PLUMED_KERNEL at run time.
"$PYTHON" -m pip install --no-deps --no-build-isolation "plumed==$BINDING" \
    || "$PYTHON" -m pip install --no-deps "plumed==$BINDING"
PLUMED_KERNEL="$PREFIX/lib/libplumedKernel.so" "$PYTHON" -c \
    "import plumed, numpy as np; p = plumed.Plumed(); a = np.zeros(1, dtype=np.intc); p.cmd('getApiVersion', a); print('PLUMED API', a[0])"
