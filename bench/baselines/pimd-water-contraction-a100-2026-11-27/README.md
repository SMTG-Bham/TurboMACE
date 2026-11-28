# Water with contracted D3 on an A100: 16 and 4 D3 beads (#137)

The issue's equilibrium check: 32 waters at 300 K and 32 beads, where D3 is evaluated on fewer
contracted beads instead of all of them. It is compared with full D3 on every bead, using the same
walker IDs and random streams.

| D3 beads | ms/step for eight walkers | Speed-up | Change in kinetic energy (meV/molecule) | Change in potential (meV/molecule) |
| --- | ---: | ---: | ---: | ---: |
| 32 | 184.48 | 1.00× | reference | reference |
| 16 | 104.51 | 1.77× | +0.085 ± 0.095 | −1.31 ± 1.75 |
| 4 | 43.23 | 4.27× | +0.141 ± 0.138 | −0.25 ± 0.98 |

**Run settings**
- Eight walkers ran for 2 ps at 0.25 fs each, after a common 2 ps classical equilibration (4000 steps of 0.5 fs). The first 0.5 ps of each path was discarded.
- MACE-OFF23 small in fp32 (sha256 `4324e5ee…`), PILE with a 100 fs time constant, and D3(BJ)/PBE with a 2 Å dispersion skin.
- All eight walkers ran in one batch on one A100-PCIE-40GB (ASU Phoenix, interactive job 22806532).
- The node was shared, so the timings are indicative.

**Uncertainties**
- Intervals are 95% Student intervals with seven degrees of freedom, on the per-walker paired differences from the full-D3 run.
- **16 D3 beads:** both intervals include zero.
  - The intermolecular RDFs changed by an RMS of 0.0166 (O–O), 0.0033 (O–H) and 0.0034 (H–H).
  - Of the 102 resolved bins, 7 exclude zero in pointwise 95% intervals, close to what chance gives. None does after a Bonferroni adjustment.
- **4 D3 beads:** the kinetic-energy increase is just resolved, as in the 4-walker RTX 4080 SUPER comparison in `../pimd-rtx4080s-2026-11-20/`.

```bash
python -m bench.pimd contraction --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda \
  --walkers 8 --steps 8000 --cases full 16 4 --output water-contraction.json
python -m bench.pimd contraction --summarize water-contraction.json
```
