# Software of this node type's own BEAR 2024a tree (as bench/baselines/cpu-types-2026-11/scripts/env_node.sh),
# for Sapphire and Emerald Rapids, where scripts/cluster/env.sh fails. torch, mace-torch, ase, nanobind come from
# the shared pip environment through the venv's tm_deps.pth.
module purge
module load bear-apps/2024a/live
module load GCC/13.3.0 CMake/3.31.8-GCCcore-13.3.0 OpenBLAS/0.3.27-GCC-13.3.0 Python/3.12.3-GCCcore-13.3.0
for m in Python-bundle-PyPI/2024.06-GCCcore-13.3.0 SciPy-bundle/2024.05-gfbf-2024a sympy/1.13.3-gfbf-2024a \
         networkx/3.4.2-gfbf-2024a PyYAML/6.0.2-GCCcore-13.3.0 matplotlib/3.9.2-gfbf-2024a; do
  module load $m || echo "optional $m not loaded"
done
export PIP_NO_INDEX=1
