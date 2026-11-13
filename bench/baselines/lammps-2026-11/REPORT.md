# LAMMPS pair style: parity with the bare engine, memory and two-node scaling (#121)

`pair_style turbomace/kk` (KOKKOS plugin) on A100-SXM4-80GB nodes of BlueBEAR, MACE-OMAT-0 medium in fp32, SrTiO3
supercells, `-pk kokkos newton on neigh half`, `neighbor 0.5 bin`, NVE at 300 K, 1 fs. The inputs, job scripts
and LAMMPS logs are in `inputs/` and `logs/` (the jobs' own output, with the bare-engine timings and GPU peaks, is
in `logs/*_job*.txt`); `manifest.json` gives every job, commit and node.

## 1. Plugin against the bare engine at 40,000 atoms (one GPU)

Job 61626913, `main` 12abbe9 (#275 `ghbuf`, #276 no dE/dH rows for edges past the cutoff; run from 92e36d4, which
adds only #328's two test commits), one node, three interleaved rounds. Bare engine: `compute(atoms, forces=True, stress=True)` with its own neighbour list every call,
median of 20 calls after 3 warm-up calls (`inputs/bare_40k.py`). Plugin: LAMMPS loop time of 100 steps
(`inputs/in.40k`).

| Round | Bare engine (atom-steps/s) | Plugin, `ghbuf auto` | Plugin, `ghbuf no` |
|---|---|---|---|
| 1 | 5.080e5 | 5.012e5 (-1.3%) | 4.167e5 |
| 2 | 5.081e5 | 5.016e5 (-1.3%) | 4.179e5 |
| 3 | 5.047e5 | 5.018e5 (-0.6%) | 4.182e5 |
| GPU peak (`nvidia-smi`) | 9.3 GB | 12.9 GB | 4.9-5.0 GB |

- **Throughput:** the plugin is within 0.6-1.3% of the bare engine, inside the 3% target. Before #276 the gap was
  3.3% (4.74e5 against 4.90e5).
- **Memory:** with `ghbuf no` the plugin peaks at 4.9-5.0 GB, 1.4x Symmetrix-XL 0.1.2's 3.5 GB at the same size
  (`compete-2026-11/REPORT.md`, section 5), inside the 2x target, at 17% lower throughput. The default `ghbuf auto`
  keeps the per-edge dE/dH rows whenever they fit, which costs 8 GB here for 20% more speed.
- The step-0 energies are identical in every run; the pressure differs between `ghbuf auto` and `no` in the
  fifth decimal place (49753.35 against 49753.36 bar: the dE/dH sums run in another order).

## 2. Two nodes (one GPU per node)

Jobs 61595396 (1-GPU runs) and 61618125 (2-GPU runs), branch `lmp-ghbuf-121` at 013132b (merged as #275; it does
not yet have #276), nodes bear-pg0102u04a and bear-pg0102u31a, OpenMPI 5.0.3, one rank per node. 10 warm-up steps,
then 50 timed steps (`inputs/in.scaling.tmpl`, `inputs/scaling.sbatch`; the job sets `SLURM_EXPORT_ENV=ALL`, see #327).

| Run | GPUs | Atoms | Loop time, 50 steps | Atom-steps/s |
|---|---|---|---|---|
| weak, 1 GPU (`w1`) | 1 | 486,680 | 49.78 s | 4.89e5 |
| weak, 2 GPUs, host exchange (`w2`, `gpu_aware no`) | 2 | 975,560 | 51.95 s | 9.39e5 |
| weak, 2 GPUs, device exchange (`w2d`, `gpu_aware yes`, `--mca pml ucx`) | 2 | 975,560 | 51.98 s | 9.38e5 |
| strong, 1 GPU (`s1`) | 1 | 975,560 | 99.57 s | 4.90e5 |

- **Strong scaling:** 975,560 atoms run 1.92x faster on 2 GPUs than on 1 (95.8% efficiency).
- **Weak scaling:** 0.49M atoms on 1 GPU against 0.98M on 2 is 96.0% efficient in atom-steps/s (9.39e5 against
  2 x 4.89e5; the 1-GPU run has 486,680 atoms, a 2-GPU rank 487,780, so the loop-time ratio alone gives 95.8%).
- Each rank owns 487,780 atoms and holds 130,764 ghosts. Communication is 0.14% of the loop (`Comm` 0.07 s of
  52 s), so device exchange gains nothing at this size.
- The thermo output at steps 10 and 60 is identical on 1 and 2 GPUs.

## Not measured

More than two nodes or GPUs per node; device exchange where communication matters (small systems per GPU); the
two-node runs on a build with #276.
