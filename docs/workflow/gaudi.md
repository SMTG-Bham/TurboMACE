# Gaudi2 backend: port notes and measurements

Status: **in development**. No Gaudi engine is available from Python yet. This page records the
environment, the de-risking experiments (E0–E4) and the decisions they drive. The implementation
plan lives with the port's working notes. Every number here is from physical Gaudi2 hardware
unless marked otherwise.

## Environment (ASU Sol)

- **Nodes:** `gaudi` partition. Each node is Rocky Linux 9.8 with 8× HL-225 (Gaudi2, 96 GB HBM2E).
- **Habana stack:** driver and SDK 1.24.2. The SDK provides
  `/usr/include/habanalabs/synapse_api.h` and `tpc_kernel_lib_interface.h`, `libSynapse.so`,
  `libtpc_kernels.so`, and `tpc-clang` 2.7.33 from the `habanalabs-tools` rpm.
- **No PyTorch-HPU bridge on the host.** The backend uses only the native Synapse C API and
  custom TPC kernels.
- **Requesting a card:** `salloc -p gaudi -q public -N1 -n1 --gpus=1 -c 18 -t 4:00:00`, then
  `source scripts/cluster/sol_gaudi_env.sh`. That script:
  - sets `LD_LIBRARY_PATH` so the environment's libstdc++ comes first;
  - moves `HABANA_LOGS` to scratch;
  - reports the assigned card.
- **Selecting the card.** Slurm's `SLURM_JOB_GPUS` lists `/dev/accel/accelK` minors, while the
  runtime acquires cards by module id (`/sys/class/accel/accelK/device/module_id`). The two
  numberings differ (accel6 is module 1 on gaudi002), and so does the hl-smi index. All 8 cards
  are visible to every job, so a process must never assume module 0.
- **Python environment.** `module load mamba/latest` fails on the Gaudi nodes. Build the
  environment with `PATH=/packages/apps/mamba/2.9.0/bin:$PATH bash build_tools/create_env.sh`.
  It takes 11 min with 18 cores.
- **libstdc++ load order.** Without `LD_LIBRARY_PATH`, importing torch before turbomace loads
  the system libstdc++ (GCC 11). `_core` then fails with `GLIBCXX_3.4.31 not found`.
