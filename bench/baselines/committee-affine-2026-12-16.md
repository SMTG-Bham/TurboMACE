# Affine committee readouts

Frozen OMAT readouts were fitted on DFT phonon forces for IrO₂ and Ba₄IrO₆. Each fit resampled configurations and atoms, holding out the final displacement. With one fitted coefficient, two evaluations recovered five members within 3.3e-15 eV/Å in fp64. CPU times fell from 2.36 to 0.94 s on IrO₂ and from 0.89 to 0.36 s on Ba₄IrO₆. With all 144 readout weights fitted, every member was required at committee sizes 3, 5 and 8 on both datasets. For a five-member synthetic CUDA committee on an A100, the two-member reconstruction agreed within 3.5e-7 eV/Å in fp32 and 8.9e-16 eV/Å in fp64.

```sh
python bench/committee_trained_readouts.py MODEL.tmace DFT_DATA --all-readouts
```
