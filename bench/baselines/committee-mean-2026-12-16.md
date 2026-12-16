# Compiled committee mean

The six trained MACE-MH-1 heads gave the same mean on silicon and copper as evaluating each head separately. Over 32 NVE steps in fp64, the maximum position differences were 1.4e-17 Å on Si and zero on Cu. The largest energy difference was 3.7e-12 eV. With three synthetic OMAT heads and 64 Si atoms on one CPU thread, linear folding reduced the compiled call from 47.8 to 31.0 ms. Sequential calls with folding took 94.7 ms.

```sh
python bench/committee_trained_mean.py CHECKPOINT.model
```
