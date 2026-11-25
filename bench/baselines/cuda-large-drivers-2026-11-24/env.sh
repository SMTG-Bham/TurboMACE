# Source in a stream-C worktree (default cuda-large-drivers-499): modules, venv, temp and caches off the home quota.
# BlueBEAR wants 'module purge; module load bluebear' before other module commands; without it some GPU nodes leave
# the module PyTorch (2.7.1) unloaded and the venv falls back to the PyPI torch pip put there.
W=${W:-<worktree>}
module purge; module load bluebear
module load bear-apps/2024a/live
module load CUDA/12.6.0 CMake/3.31.8-GCCcore-13.3.0 OpenBLAS/0.3.27-GCC-13.3.0 PyTorch/2.7.1-foss-2024a-CUDA-12.6.0
source $W/.venv-cluster/bin/activate
export TMPDIR=<project>/wt/.tmp PIP_CACHE_DIR=<project-root>/conda/pip-cache
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TM_OMAT_MODEL=<project>/models/mace-omat-0-medium.model
export TM_OMAT_TMACE=<project>/models/mace-omat-0-medium.tmace
export TM_KERNEL_CACHE=$W/build/kernel-cache
python -c "import torch; print('env torch', torch.__version__)"
cd $W
