# Bound the cost of packing CUDA spline coefficients

See the [follow-up qualification](qualification.md) for guarded layouts, CUDA decoding, pinned scheduling, compressed cells and the final decision.

**Decision.** Retain ordinary fp32 spline storage. Keep the existing mixed-precision
policy. On a B200 the extra copy with fp16 curvature slowed fp32 force calls
on both 4096-site Si systems by 1.9–2.1% and on both 20480-site oxides by
2.6–3.2%. The same forward packing saved 1.8–2.8% on those mixed cases.
The latter path already exists. These switches also select their corresponding
load and warp schedules. See [measurements](measurements.md) for the full data.

## Why a smaller table did not save device memory

The original layout uses 16 bytes per column. The midpoint copy uses 12,
plus one scale and padding to a multiple of 128 bytes per row. Only some
kernels consume it, so its 46–195 MiB per table adds to existing storage.
A full replacement could save at most one quarter of coefficient traffic,
even if all columns qualified and there were no metadata, extra instructions
or cache hits. This bound applies to coefficient traffic alone.

For the midpoint polynomial with |s| ≤ 1/2 and interval width h, bound
the added value error by |δa| + |δb|/2 + |δc|/4 + |δd|/8. The derivative
bound is (|δb| + |δc| + 3|δd|/4)/h. We used a generous additional budget
of 1e-7 on the maximum of the first bound and 0.1 Å times the second.
The stored-table diagnostic can already exceed 1e-7 without packing.
These bounds say nothing about interpolation or propagated force error.

At most two complete rows per fixture qualified. A separate left-endpoint
trial scales each group of 32 columns by a power of two. It leaves the
last partial group and each failing group in full precision. With four bytes
per block for an index and four more per compact block for a scale, it would
**increase** memory by 0.44–0.78% even before padding or dispatch costs.
This optimistic storage calculation rules out the tested layout without
adding mixed-format branches to every load. No claim is made about other
encodings. The audit counts underflows and reports an upper bound on the
added endpoint jump by including adjacent table boundaries.

## Reproduce

Use an isolated checkout at `8af2fbd4`, which contains the instrumentation patch,
the measurement scripts and the matching CUDA source. Later revisions changed
the convolution kernel. Run from the repository root. The patch is for diagnostics only.
Apply it before a normal CUDA build. Ensure the imported package points at
that build. The dump switch synchronises the device and writes binary arrays.
Never set it when timing. Run each mode in a fresh process.

```sh
d=scripts/experiments/spline_779
git apply --check "$d/measure.patch" && git apply "$d/measure.patch"
# Build CUDA, select the resulting package and supply an exported model.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p build/rows
TM_TEST_PACK_FP32=1 TM_MX_H16=2 TM_TEST_PACK_DUMP=build/rows/mpa0 \
  python "$d/cases.py" mpa0.tmace fp32 build/rows mpa0 si8 oxide --dump
python "$d/bound.py" build/rows
for mode in 0 2 2 0; do
  TM_TEST_PACK_FP32=1 TM_MX_H16=$mode python -m scripts.experiments.projection_776.run \
    mpa0.tmace 4 8 oxide --precision fp32 --md
done
```

Repeat with mixed precision, MP-0 medium and the same fixture sequence.
For validation invoke cases.py without the dump switch for fp32 and mixed
with modes 0 (float), 2 (forward only), and 1 (forward and eligible receivers).
Use tags such as mpa0-fp32-0a and mpa0-mixed-2a. Use precision exact and
tag mpa0-exact for the independent fp64 reference. The MP-0 and MPA-0 cases
are si4, si8, oxide, cutoff and compressed. OMAT uses alloy, cutoff and
compressed. Run report.py on the directory containing the JSONL logs
(one per tag, named TAG.jsonl) and arrays. The force, site and stress errors
include close contacts, the cutoff pair and the Fe/Co/Ni/Cu alloy.
NVE covers Si512 and the alloy for 100 steps at 0.5 fs with a fixed velocity
seed. This is a short diagnostic. Device snapshots and torch peaks cannot
establish the transient native peak. All measurements used shared nodes.
