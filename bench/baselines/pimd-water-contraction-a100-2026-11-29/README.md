# Water with 8 contracted D3 beads on an A100 (#137, 29 November 2026)

Adds the 8-bead case to `../pimd-water-contraction-a100-2026-11-27/` (16 and 4 beads, full D3 on all 32 beads), same
command and settings (seed 7, 32 waters, 32 beads, 300 K, MACE-OFF23 small fp32, D3(BJ)/PBE with a 2 A skin, eight
walkers of 2 ps after a 2 ps classical equilibration, 0.5 ps discarded):

```bash
python -m bench.pimd contraction --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda \
  --walkers 8 --steps 8000 --cases 8 --output water-contraction-8.json
```

`paired-with-2026-11-27.json` is `--summarize` of the 27 November report with this run's `runs["8"]` added: the full-D3
reference was not rerun. The walkers pair by walker ID, seed and the deterministic box preparation, but the two runs used
different builds (`ls_dev` 9a33b8f3-era on 27 November, 10b6e869 + b907f171 here), so the pairing may be weaker than
within one run. A100-PCIE-40GB on ASU Phoenix pcg052 (interactive job 22825626).

| D3 beads | ms/step (8 walkers) | speed-up | ΔK_cv (meV/molecule, 95%) | ΔV (meV/molecule, 95%) | RDF bins resolved (pointwise / Bonferroni) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 (27 Nov) | 104.5 | 1.77x | +0.085 ± 0.095 | −1.31 ± 1.75 | 7 / 0 of 102 |
| 8 | 57.9 | 3.18x | +0.101 ± 0.100 | +1.17 ± 2.13 | 18 / 0 of 103 |
| 4 (27 Nov) | 43.2 | 4.27x | +0.141 ± 0.138 | −0.25 ± 0.98 | 1 / 0 of 103 |

All three contracted settings shift K_cv by about +0.1 meV/molecule (0.03% of K_cv); at 8 and 4 beads that is just
resolved, at 16 just not. The potential and the RDFs (after a Bonferroni adjustment) agree within errors at every setting.
