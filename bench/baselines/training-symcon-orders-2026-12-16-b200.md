# The projected symmetric contraction at higher correlation orders (16 December 2026, #799)

`python -m bench.training_symcon_orders --device cuda --channels 128 --orders 1 2 3 4` on one NVIDIA B200
(Baskerville `ncr-gpu08`, shared with another job; PyTorch 2.9.1+cu130), main a602e937. Synthetic MACE models from
`turbomace._testing.make_model`: H, C and O, two interactions, `max_ell` 3, 128 channels per hidden irrep, randomised
weights. The step is a full force-training step in fp32 (energies and forces with `create_graph=True`, energy plus
force MSE, backward, Adam) on eight ethanol molecules 8 Å apart (72 atoms, open boundaries), the median of 10 rounds
after 3 warm-up rounds with the two paths alternating. Raw rows: [`training-symcon-orders-2026-12-16-b200.json`](training-symcon-orders-2026-12-16-b200.json).

Columns: monomials and sparse couplings summed over the symmetric-contraction blocks of both layers; the projected
plans `U` (`n_mono × O K`) in fp32 and their fill (non-zero fraction, smallest and largest block); the elements per
atom of the per-block tensors each path forms and keeps for the backward pass, at `C` = 128: `couplings × C` for the
reference (its expanded terms) and `C × O K` for the projected path (`mv^T U`); the monomials `n_mono × C`, which both
form; the step time and the CUDA peak above the pre-step allocation; the largest force difference (eV/Å).

| hidden | ν | monomials | couplings | plan MiB | plan fill | per atom: reference | projected | monomials | step ms ref → proj | peak MiB ref → proj | force diff |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 128x0e | 1 | 2 | 2 | 0.00 | 1.000–1.000 | 256 | 256 | 256 | 18.8 → 16.8 | 88 → 63 | 3.1e-07 |
| 128x0e | 2 | 64 | 34 | 0.00 | 0.106–0.106 | 4,352 | 1,280 | 8,192 | 19.5 → 17.5 | 105 → 74 | 2.5e-07 |
| 128x0e | 3 | 330 | 586 | 0.04 | 0.063–0.063 | 75,008 | 7,168 | 42,240 | 20.1 → 18.5 | 299 → 188 | 3.0e-07 |
| 128x0e | 4 | 1,940 | 11,394 | 1.38 | 0.032–0.032 | 1,458,432 | 47,616 | 248,320 | 23.8 → 19.1 | 3168 → 1109 | 6.0e-07 |
| 128x0e+128x1o | 1 | 5 | 5 | 0.00 | 0.333–1.000 | 640 | 640 | 640 | 26.3 → 22.5 | 216 → 98 | 2.7e-07 |
| 128x0e+128x1o | 2 | 108 | 107 | 0.00 | 0.079–0.106 | 13,696 | 3,968 | 13,824 | 27.2 → 23.9 | 252 → 117 | 2.7e-07 |
| 128x0e+128x1o | 3 | 746 | 2,224 | 0.31 | 0.023–0.063 | 284,672 | 29,440 | 95,488 | 28.0 → 25.0 | 906 → 385 | 3.1e-07 |
| 128x0e+128x1o | 4 | 4,074 | 43,704 | 9.73 | 0.015–0.032 | 5,594,112 | 178,944 | 521,472 | 59.0 → 32.2 | 11513 → 2242 | 6.5e-07 |
| 128x0e+128x1o+128x2e | 1 | 10 | 10 | 0.00 | 0.200–1.000 | 1,280 | 1,280 | 1,280 | 34.6 → 28.9 | 440 → 148 | 2.5e-07 |
| 128x0e+128x1o+128x2e | 2 | 190 | 212 | 0.02 | 0.032–0.106 | 27,136 | 9,088 | 24,320 | 35.7 → 30.6 | 504 → 183 | 3.1e-07 |
| 128x0e+128x1o+128x2e | 3 | 1,255 | 6,276 | 1.02 | 0.022–0.063 | 803,328 | 76,160 | 160,640 | 36.6 → 31.9 | 2095 → 623 | 3.3e-07 |
| 128x0e+128x1o+128x2e | 4 | 6,945 | 107,246 | 33.33 | 0.010–0.032 | 13,727,488 | 454,784 | 888,960 | 120.6 → 58.2 | 25262 → 3803 | 4.4e-07 |

## Findings

- **The gain grows with the correlation order and the hidden irreps.** The sparse couplings grow about 20× from
  ν = 3 to ν = 4 (2,224 → 43,704 with `0e+1o`), the projected intermediates only about 6× (29,440 → 178,944 per
  atom). At ν = 4 the peak falls from 11.5 to 2.2 GB (`0e+1o`, 5.1×) and from 25.3 to 3.8 GB (`0e+1o+2e`, 6.6×),
  and the step is 1.8× and 2.1× faster. With `0e` alone the gain at ν = 4 is smaller: 2.9× in peak and 1.25× in
  step. At ν ≤ 2 both paths are small and launch-bound here (72 atoms).
- **The plans stay small.** The dense `U` is 1.0–3.2% filled at ν = 4, but even the largest (`0e+1o+2e`, ν = 4) is
  33 MiB in fp32 and builds in 9 ms on the host: storage does not call for factorising the fixed map at these
  orders.
- **The monomials are the next bottleneck.** The `n_mono × C` monomial tensor, which both paths form, is larger
  than the projected intermediates at every ν ≥ 2 for all three hidden irreps: 2.7–6.4× at ν = 2 and 2.0–5.2× at
  ν = 4. With the projection it is the largest per-atom tensor of the contraction. Shared monomial prefixes, which
  the issue lists, would act on this term; this run does not measure them.
- **Same function.** Forces agree to 7e-7 eV/Å in fp32 at every order.
- The measured step and peak also include #798's projected convolution, which `contraction="projected"` switches on
  together with the symmetric contraction (ν = 1 has no coupling expansion, so its gain is the convolution's). The
  per-atom columns are the symmetric contraction's alone.
