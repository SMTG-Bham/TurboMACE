# A100 capacity experiments

These tests reproduce the [ASE and node arena measurements](../../../bench/baselines/capacity-2026-12-15.md) for #816 and #817. They require a CUDA build, one 80 GB A100, MP-0 medium exported as `mp0_medium.tmace`, and ample host memory. For the largest test allow more than 100 GiB of pinnable host memory and room for the structure and Python copies. Use a separate job and a local temporary directory. The large controls can exhaust GPU memory.

## Stock controls

Use the CUDA source at `95a64018` for the measured control and both experimental builds. The scripts were added later. Run the commands below from the root of a checkout containing this directory. Set `MODEL_DIR` to the model directory and select the appropriate built Python package for each run. The two integer arguments give the number of unit cells along each axis and the tile height in rows. Each call runs in a fresh Python process. The small reference files stay in `CAP_REF`.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
experiment="$PWD/scripts/experiments/stream_817"
export CAP_REF=$(mktemp -d)
export TM_COUNTS_GRAPH=1 TM_TILE_HOST=1 TM_REGEN_ONCE=0
export TM_H_STREAM_FWD=0 TM_DETERMINISTIC=1
run="$experiment/capacity.py"
python "$run" counts 33 16384
python "$run" ase 33 16384
python "$run" zero 33 16384
python "$run" oxide 16 257
TM_H_STREAM_FWD=1 python "$run" oxide 16 257
python "$run" oxide 40 1024
TM_DETERMINISTIC=0 python "$run" ase 130 1024
TM_DETERMINISTIC=0 TM_H_STREAM_FWD=1 python "$run" oxide 173 1024
```

For the ASE allocation comparison use `counts 80 1024` followed by `ase 80 1024` and then `STORED_ASE=1 python "$run" ase 80 1024`. The final command disables the early capacity decision on that single calculator to exercise the stored topology. The counts and stored paths can use different edge orders.

For the failing allocation, enable `TM_DEBUG=1` to show the live node buffers at the plan peak. In the root of a separate diagnostic checkout, run `git apply "$experiment/allocation.patch"` before compiling to print the requested bytes and free space immediately before the allocation. Run `TM_DETERMINISTIC=0 TM_H_STREAM_FWD=1 python "$run" oxide 192 1024`. This size can fail inside the node arena allocation. The exception handler records the Torch peaks. CUDA memory reported after unwinding can be much lower.

## Narrow readout experiment

In another clean checkout at `95a64018`, run only `git apply "$experiment/readout.patch"` from its root. Rebuild the extension and verify the imported module path. Keep the same model, shell settings and reference directory as above. The experimental value 2 only has the following meaning in the patched binary.

```sh
export TM_H_CHUNKED=0 TM_H_STREAM_FWD=2
TM_DEBUG=1 python "$run" oxide 16 257
python "$run" oxide 40 1024
TM_DETERMINISTIC=0 python "$run" oxide 192 1024
```

Check for `streamed readout 12 width 20` in the debug output and `CAP_EXACT` for each of the four small frames. The experiment uses one contiguous pinned allocation. It tests the MP-0 fp32 layout with a single-block readout. General models, concurrent execution, registration fallback and other precision modes remain unqualified. The original `host_offload_streamed` counter covers the sender rows only. Use `host_offload_pinned` for total pinned storage.
