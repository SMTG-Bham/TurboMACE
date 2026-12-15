# First interaction projection

Run each case in a fresh process for comparison between schedules. In one
process the model remembers the union of elements. Check a return to Si after
the oxide in addition to single-composition timings.

```sh
python -m scripts.experiments.projection_776.run mpa0.tmace 4 8 binary oxide alloy --md --save selected
TM_CONV_BASIS=0 TM_LIN_COMPOSE_DIV=0 python -m scripts.experiments.projection_776.run mpa0.tmace 4 8 binary oxide alloy --md --save control
python -m scripts.experiments.projection_776.run mpa0.tmace 4 8 binary oxide alloy --reference --save exact
TM_DEBUG=1 python -m scripts.experiments.projection_776.run mpa0.tmace 4 8 4 oxide 4 8 4
```

The current CUDA implementation folds the linear map following the first
convolution into the basis products where eligible. The MPA-0 density path
can compose the next element linear too. The bias and density terms must
stay in their original order. Inspect the basis fit, local errors and folding
diagnostics in stderr. Use `--host` to compare with programs lacking a device graph.

On a shared Baskerville B200, MPA-0 fp32 with both optimisations took 1.676 ms
versus 2.160 ms with both disabled at Si 4096. Disabling only the basis took
1.992 ms. BaTiO₃ 20480 took 10.578, 11.948 and 11.229 ms respectively.
These are existing speedups on resident graphs. No new dispatch is warranted
by these timings. The hidden and Gram-Schmidt bases both selected 64 columns
on these fixtures. The experiment does not establish the best width on other
models. The setup timer includes the first call and the memory report samples
after it. For transient preparation peaks, use an allocation trace.
