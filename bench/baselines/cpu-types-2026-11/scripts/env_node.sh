# Software of this node type's own BEAR 2024a tree (EL8-ice, EL8-spr; EL8-emr points at the EL8-spr builds): compiler,
# CMake, OpenBLAS and Python, plus the Python packages that the PyTorch module brings on Ice Lake (pytest, NumPy 1.26,
# SciPy, sympy, networkx, PyYAML, matplotlib). The PyTorch module of scripts/cluster/env.sh exists only in EL8-ice, so it
# is not loaded on any node type here: torch, mace-torch, ase and nanobind come from the pip environment
# wt/.venv-deps-2026-11, after the tree in PYTHONPATH.
module purge
module load bear-apps/2024a/live
module load GCC/13.3.0 CMake/3.31.8-GCCcore-13.3.0 OpenBLAS/0.3.27-GCC-13.3.0 Python/3.12.3-GCCcore-13.3.0
for m in Python-bundle-PyPI/2024.06-GCCcore-13.3.0 SciPy-bundle/2024.05-gfbf-2024a sympy/1.13.3-gfbf-2024a \
         networkx/3.4.2-gfbf-2024a PyYAML/6.0.2-GCCcore-13.3.0 matplotlib/3.9.2-gfbf-2024a; do
  module load $m || echo "optional $m not loaded"
done
module list 2>&1
