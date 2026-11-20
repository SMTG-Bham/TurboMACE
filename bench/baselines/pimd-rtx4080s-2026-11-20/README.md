# Water with contracted D3 on an RTX 4080 SUPER

On 32 waters at 300 K, reducing D3 from 32 beads to four or one preserved the mean potential within
the paired sampling uncertainty. Both choices increased the centroid-virial kinetic energy. The paired
95% intervals exclude zero for that observable, leaving the accuracy criterion in #137 open.

| D3 beads | ms/step for four walkers | Speedup | Change in kinetic energy (meV/molecule) | Change in potential (meV/molecule) |
| --- | ---: | ---: | ---: | ---: |
| 32 | 147.89 | 1.00× | reference | reference |
| 4 | 34.41 | 4.30× | +0.246 ± 0.024 | +0.182 ± 0.499 |
| 1 | 19.51 | 7.58× | +0.308 ± 0.063 | +0.312 ± 0.987 |

Each of four walkers ran for 1 ps at 0.25 fs after a common 2 ps classical equilibration. Each
path started with identical bead coordinates, and the first 0.25 ps of each path was discarded.
The runs used MACE-OFF23 small in fp32, 32 beads, PILE with a 100 fs time constant and D3(BJ)/PBE
with a 2 Å dispersion skin. A single walker at a time fit the 16 GB device. Speedup uses a single
wall-clock measurement per method after warm-up, including trajectory collection.

For each observable, subtract the full-D3 time mean from the contracted mean for the walker with
the same ID and random stream. The table reports the mean of the four differences and its 95%
Student interval half-width (three degrees of freedom). Beads and frames from one trajectory
are correlated. Matching the streams resolves a smaller kinetic-energy difference than comparing
the separately averaged energies from the archived A100 experiment.

| D3 beads | O–O RDF RMS change | O–H RDF RMS change | H–H RDF RMS change |
| --- | ---: | ---: | ---: |
| 4 | 0.00350 | 0.00199 | 0.00143 |
| 1 | 0.00627 | 0.00292 | 0.00135 |

RDFs exclude pairs within a molecule. Each of the 38 retained frames per walker contributes all
32 equal-time bead slices. RMS is taken across the 50 equal-width radial bins up to half the box length.
In pointwise paired 95% intervals, two of the 300 bin comparisons excluded zero (one O–H and one H–H
bin for four beads). All intervals include zero after Bonferroni adjustment across the 300 comparisons.
Four walkers limit the precision of this comparison.

```bash
python -m bench.pimd contraction --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda \
  --walkers 4 --walker-batch 1 --steps 4000 --output water-contraction.json
```

To compare another contraction against this reference, keep the model, precision, walker IDs and run
length fixed. For example, add `--cases 8 --output water-contraction-8.json` to run just eight D3 beads.

The [per-walker energies and RDFs](water-contraction.json) include bin edges, the model checksum,
sampling parameters, and the timing of the bare short-range model.
