# Trained committee crossover

Use the compiled mean only when a mean suffices. Per-member values,
variance and force-deviation stopping require the committee. With a stop
limit, both committee modes deliberately evaluate every member.

## Reproduction

Run from the repository root with a trusted six-head MACE-MH-1 checkpoint
and the single-head OMAT-0 medium export. The preparation step reads the
checkpoint with PyTorch pickle loading enabled. Use a fresh output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bench.committee_trained_mean macemh1model --mode prepare --cache data --omat omat.tmace
for device in cpu cuda; do
  for width in 0 1 2 3 4; do
    set -- --device "$device" --width "$width" --cache data --omat omat.tmace
    TM_DETERMINISTIC=1 python -m bench.committee_trained_mean "$@" --mode validate --steps 8
    other=affine
    if [ "$width" = 0 ]; then other=mean; fi
    for mode in direct "$other"; do
      python -m bench.committee_trained_mean "$@" --mode "$mode" --steps 32 --calls 30 --repeats 3
    done
  done
done
```

Width zero uses all six trained MH-1 heads. The other widths count
independent scalar coefficients fitted to the first OMAT energy readout.
Five bootstrap fits use the same atom resamples at each width. The labels
come from the MH-1 OMAT-PBE task on eight pairs of randomly perturbed Si and
Cu unit cells. Fits use exact radial functions, a ridge penalty of 1e-4 and
a held-out evaluation batch. This isolates the cost of changing affine
dimension with the same trunk. The training targets are model predictions.
The [earlier study](committee-affine-2026-12-16.md) used DFT phonon forces.

Each timing process starts with programs in host memory. Setup includes
loading the engines and any compilation of the mean or certification of
the basis. The first call includes lazy preparation. For a warm call, the
batch contains eight Si atoms and four Cu atoms in separate periodic cells.
Screening uses eight different pairs. Both request energy, forces, stress
and site energies. Report the median of three batches of 30 calls and
the spread of those three means. Each NVE sample starts a new 32-step
trajectory with both structures, timestep 0.25 fs, initial temperature
150 K, logging and recording coordinates every step. The first trajectory
includes MD initialisation. Timings use synchronised wall time. RSS is the
Linux process high-water mark, including the input programs.

Validation uses the same mixed batch in fp64, both head orders for the
compiled mean, and fourth-order finite differences in one coordinate and
one normal strain. For each fit, record the certified basis and intercept
actual member calls outside the timer to identify dynamic fallback.
At limits one floating-point step below, equal to and above the direct
trajectory's peak force deviation, compare failure flags, step counts and
final positions. Enable deterministic CUDA for these adjacent limits.
Independent runs on the default CUDA path can differ by several last
digits of force deviation, even with a full-rank direct committee.
