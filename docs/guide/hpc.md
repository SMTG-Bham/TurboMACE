# Run a Slurm job

The examples assume NVIDIA GPUs and the BlueBEAR modules. Use your site's module names, GPU partition or QoS, account and GPU resource syntax. Put scripts, models and output directories on a filesystem visible to the compute nodes. For AMD jobs, see [Run on AMD GPUs with HIP](hip.md).

## Install from PyPI

On Linux x86_64 nodes with GPUs of compute capability 8.0 or newer, the PyPI wheels may be enough: `pip install "turbomace[export]"` in a virtual environment. If the site's PyTorch is a CUDA 12 build, which is common on clusters, add the CUDA 12 engine with `pip install "turbomace[cuda12]"`. Run `turbomace doctor` on a GPU node to check which engine loads. Build from source, as below, to link the site's own CUDA and BLAS or for LAMMPS on the GPU. For Turing nodes, see the [experimental SM75 source build](../getting-started/installation.md#build-from-source).

## Build against the cluster environment

From the checkout on BlueBEAR, load BEAR Apps and build the virtual environment against its PyTorch, CUDA and BLAS packages.

```bash
source scripts/cluster/env.sh
bash scripts/cluster/build.sh
```

Load the same runtime and compiler modules in each job. Use a GPU compute node to test the CUDA build. See [Build from source](../getting-started/installation.md#build-from-source) for a manual build.

## Submit a single-node job

Save the following as `run.slurm` and submit it from the checkout with `sbatch --account=YOUR_PROJECT run.slurm`. Here `run.py` is your calculation script, using a model loaded on `device="cuda"`.

```bash
#!/bin/bash
#SBATCH --qos=bbgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
set -euo pipefail
source scripts/cluster/env.sh
source .venv-cluster/bin/activate
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python run.py
```

For independent structures on several GPUs in the same node, increase `--gpus` and use `MultiGPU` in one process. See [Split independent structures across GPUs](multi-gpu.md).

## Run one structure across nodes

Allocate one task per GPU. Set a common rendezvous address and port, then launch the same script on every rank. The Python example in [Run distributed dynamics](large-systems.md#run-distributed-dynamics) calls `init_from_slurm()` to select the local device.

```bash
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
srun --export=ALL python run_md.py
```

The repository includes `scripts/cluster/fetch_model.sh` for checkpoint setup, `relax_cpu.slurm` for CPU relaxation, `cpu_gate.slurm` for the CPU benchmark gate and `comparison_repeats.sh` for repeated comparisons. Inspect the script settings for your site.

For a complete restartable job, see [the distributed MD job script](https://github.com/SMTG-Bham/TurboMACE/blob/main/scripts/cluster/dd_md.slurm). Set `TM_PROFILE=1` for operation timings and use the same hardware and allocation when comparing wall times.
