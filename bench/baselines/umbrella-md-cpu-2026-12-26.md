# Batched molecular umbrella windows on one CPU thread

These small tests address the classical MD measurement in #1026. Each
window sampled a 10 ps trajectory of an isolated molecule at 300 K with
MACE-MP-0b2 small in fp64. The driver used eight harmonic restraints on
the first bond, evenly spaced from −0.13 to +0.13 Å relative to its ASE
length. All spring constants were 30 eV/Å². Langevin friction was
0.02 fs⁻¹ and the step was 0.5 fs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for molecule in H2O CO2
do
    python -m bench.umbrella_md --model mp0b2-small.tmace --device cpu \
        --molecule "$molecule" --windows 8 --steps 20000 --repeats 2
done
```

Each 240-step check gave identical bond-length logs with separate and
packed runs using the same structure IDs and noise. Packing took 1.40 s
against 5.63 s for water and 1.73 s against 5.80 s for carbon dioxide.
These are single short comparisons on a shared Linux host. The table
times full packed runs including setup and equilibration. RSS is the
high-water mark of the process across runs.

| Bond | Seed | Wall s | Atom-steps/s | RSS MiB | Min overlap | Distance ESS/s | Variance ESS/s | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O–H | 962 | 158.5 | 3029 | 602 | 0.131 | 184 | 9.2 | 22000 |
| O–H | 1026 | 164.8 | 2913 | 603 | 0.131 | 177 | 8.9 | 22000 |
| C–O | 962 | 186.0 | 2580 | 612 | 0.113 | 148 | 36.0 | 24000 |
| C–O | 1026 | 154.3 | 3111 | 612 | 0.113 | 181 | 26.4 | 24000 |

After discarding the first 2 ps, each window supplied 4000 samples
spaced by 2 fs. The overlap is the smallest adjacent entry of the MBAR
overlap matrix, checking both directions. For each observable, divide
each window's sample count by its statistical inefficiency, sum across
windows and divide by wall time. The two observables are distance and
squared deviation from the window mean. The profile estimator retains
every ceil(g)-th sample with g estimated from distance. The slower
amplitude relaxation, particularly for O–H, means that retained samples
can still be correlated for some observables.

MBAR and WHAM used 40 bins over the centre range extended by 0.04 Å on
both sides. Each profile has its minimum at zero. Within 0.1 eV of the
MBAR minimum, the maximum difference between methods across both seeds
was 1.44 meV for O–H and 1.68 meV for C–O. The RMS difference between
seeds for MBAR on bins within 0.1 eV of both minima was 2.74 and
1.39 meV respectively. Agreement between estimators on shared samples
cannot establish convergence. More independent trajectories would be
needed to estimate the uncertainty of a production profile.
