# Liquid-vapour D/H fractionation of water at P = 32 and 64 (#528, 29 November 2026)

`examples/pimd/water_fractionation.py --beads P --method both` (jobs 22825837 and 22825838, `frac*.sbatch`): MACE-OFF23
small in fp64 on one A100-PCIE-40GB each (ASU Phoenix pcg052, `ls_dev` 210dfec5), the example's defaults otherwise
(32 waters at 1 g/cm^3, 8 liquid and 64 gas walkers, frames every 40 steps, seed 7). Criterion fixed in the scripts:
"converged in P" if the scaled-coordinate (SC) values of 1000 ln alpha at P = 32 and 64 agree within two combined errors.

| P | liquid SC F(D) - F(H) per site (eV) | gas SC (eV) | Delta Delta F (meV) | 1000 ln alpha (SC) | TD (Kish frames liquid / gas) | wall time |
| ---: | --- | --- | --- | --- | --- | ---: |
| 32 | -0.09220 +- 0.00013 | -0.08968 +- 0.00026 | -2.52 +- 0.29 | **98 +- 11** | -277 +- 515 (28 / 4) | 20 min |
| 64 | -0.09346 +- 0.00011 | -0.09125 +- 0.00023 | -2.21 +- 0.26 | **86 +- 10** | 2208 +- 1092 (1.6 / 1.8) | 37 min |

- **No resolved P dependence:** 98 +- 11 against 86 +- 10 (difference -12 +- 15, as large as the gap to experiment). Each phase's own site free energy
  still moves by 1.3-1.6 meV from 32 to 64 beads, but the two move together. Experiment (Horita and Wesolowski 1994): 76
  at 298 K, within one error of P = 64.
- **The thermodynamic (TD) estimator is unusable here:** its weights collapse to a few effective frames out of 2,008
  (liquid) and 16,064 (gas), and the collapse worsens with P. Use the scaled-coordinate estimator for H/D in water.
- Not checked: box size (32 molecules only) and a longer liquid run.
