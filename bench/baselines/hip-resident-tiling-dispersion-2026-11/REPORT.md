# MI210 resident, tiling and host-dispersion qualification

The final candidate is actual main 899eebf plus the compact PR271 changes and the
resident/tiling/dispersion integration. Its 73-file overlay digest is
`1c1983b248c932e89b971258dd04e8140132809e550506930e8a29f6c117e293`.
All fourteen unrelated new-main source/test files are preserved exactly, including
the six canonical CUDA files and neighbor/driver changes. HIP explicitly keeps
full-graph exact weights, global lazy edge IDs and public int32 counts; no CUDA
feature is reverted. Accuracy202, roadmap203's Radeon work and prototype218 remain open.

## Final source and minimum gates

| Gate | Verified result |
| --- | --- |
| Local changed-risk checks / offline build |109 passed,1 optional skip; gfx90a build passed192.886s |
| CPU component reuse |140 relevant source/header/data files identical to c235 build source; source/binary proof verified in R3 |
| GNU14 / ROCm6.3 final native build | PASS; HIP b3af1cc6…b238, same ON core c235bfec…dddf |
| Four-mode GPU cross-feature interactions | 4 passed in11.04s; corrected untiled queued-work/mutator drain checks |
| Final strict124 ON-core matched comparison | 116 standard +8 mixed pass oracle/repeats and strict3% comparisons |
| Representative tiling / host-dispersion cost and profiles | 7 tiling +6 dispersion workers complete; full before/end source proof passes |
| Physical fp64/exact keep/replay recovery | Component PASS; real hipMalloc rc=2 verified; one fp64/exact case only |

The reference is the explicitly identified old 948/ON-core snapshot; the candidate
uses current899 source. Both load the same verified ON core and matched
hardware/runtime/configuration. The comparator is byte-identical at948/899.
Its separately reviewed adapter permits only the exact seven declared capability
additions after source verification; all other provenance, accuracy, repeat and
3% threshold checks remain unchanged. No ON/OFF build-flag waiver applies.

Final standard wall changes are -0.5505% to +2.6852%; mixed changes are -1.3215% to +1.3611%. All124 native-owned peaks match. Pre-validation process RSS ratios are 0.997627–1.002174; these include imports/setup. Across the heterogeneous default cases, candidate wall times span 4.002–71.770ms and throughput 1494.5–171829.2 atom-steps/s; compare matched cases, not these extrema.

Profiles and shared-node correctness are not controlled timing evidence. Any
enabled >3% cost requires a measured, scoped benefit; defaults keep tiling and
checkpoint replay off. Native requested capacity excludes Torch, runtime/driver,
BLAS, pinned host/external allocations and padding; RSS includes process imports
and allocator retention. Memory categories overlap and are not additive.

## Preserved component evidence

Resident default124 passes on its original snapshot: standard -0.6205..+2.9921%,
mixed -0.1425..+0.8730%; tiling default124: standard -1.4131..+1.2546%,mixed
-0.2145..+0.5723%. Each has124 identical paired native-owned peaks and independent
oracle/bitwise-repeat passes. These verify their component snapshots, not the new
canonical inputs in the final 899 source. The union77 combined tests is also a
component gate, not proof of simultaneous resident/control interactions.

Resident enabled32 and profiles8 are verified in R3; eight multi-device checks pass.
Across eight residual host/prepared pairs (four modes, 22/5632 atoms), prepared
wall time improves1.13–4.97% and throughput rises1.01–1.05x. At22atoms,
host6.84–7.22ms becomes6.51–6.88ms; at5632atoms,39.69–75.45ms becomes
38.94–74.59ms. These are original-resident component measurements,7 blocks of
35 calls, not final 899 whole-workflow or ASE speedups. Eight attention/embedding
out/prepared workers complete too; their near-equal wall times are not a speed claim.
Native peak reductions are1611bytes (small) and412800bytes (large), not total VRAM savings;
Torch allocated/reserved and whole-process RSS remain separately recorded. Preserve the corrected partial-PBC helper:
filter nonperiodic image edges rather than zeroing shifts, and reject nonfinite
outputs. Original defective-fixture attempts remain archived and are not counted
as corrected acceptance.

## Caller streams and memory recovery scope

Warmed UNTILED cached nonnegative topology with stable capacities and unchecked geometry
is the asynchronous target. The four original resident 948 component cached trace ranges and actual unprofiled
pending-return probes are raw-verified: no traced copy, synchronization or allocation API
inside 30 cached calls; exact modes query memory 30 times. The final 899 fp64/exact
diagnostic independently repeats this result. Tiled enqueue/host-list behavior is
outside that asynchronous measurement scope. The
negative-version control intentionally rebuilds topology, copying metadata and
synchronizing. First/new/default-negative setup, feature value validation and
explicit geometry checks may block; no blanket zero-copy/zero-sync claim applies.

Keep/replay physical acceptance is one calibrated fp64/exact case, not all modes
or arbitrary exhaustion. Injection is separate evidence. The archive retains the real typed
OOM, unchanged-pressure automatic/replay success, same-engine recovery, reserve,
actual owned peaks and zero external-allocation cleanup.
Raw physical fixture:327680nodes/491520edges,1024-row tiles,three layers;
forced keep2626682880-byte hipMalloc fails rc=2 with1452015616bytes free.
Automatic replay succeeds under the same63183781888bytes of external pressure;
cleanup reaches0. Roomy current native capacity is4541084812bytes replay versus
6363509900bytes keep; the latter is also the cumulative process peak, so it
must not be described as a fresh per-phase replay peak. The512MiB reserve and
64MiB allocator slack bound this experiment. Automatic physical success chooses
replay before an OOM retry; injected failure separately exercises retry. The historical HSA abort
at extreme exhaustion is outside Python recovery and remains documented.

Explicit D3/D4 is synchronous host work after ordinary HIP result readback. It
preserves charges, ATM, PBC, optional outputs and cache rules; corrected resident
compute and preparation fail before state/device work rather than returning
MACE-only values or silently copying. D4 retains full/no-PBC and dense EEQ limits.

## Enabled cost and memory tradeoffs

Final899 fp64/exact three-layer synthetic model,704 atoms/41280edges,64-row tiles,7 blocks of30+ warmed calls:

| Policy | Wall ms | Atom-steps/s | Native peak bytes | Process peak RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| tile-untiled | 24.655 | 28553.5 | 324783684 | 2064416 |
| tile-replay | 134.002 | 5253.7 | 316487164 | 2068332 |
| tile-keep | 104.971 | 6706.6 | 320275964 | 2071688 |
| tile-lazy | 136.757 | 5147.8 | 316469658 | 2070992 |

Replay adds443.50% wall time versus untiled while reducing native capacity2.55%; keep adds325.75% and lazy454.67%. keep recovers21.66% of replay wall time at greater retained memory. Lazy lists add2.06% versus eager replay and save17,506 native bytes here. These are memory controls, not default speed optimizations: leave tiling off unless capacity requires it. The separate physical case above demonstrates bounded capacity recovery. Full-graph exact Wm/dWm remains dominant; logical kept values overlap node values. The5632-atom replay capacity worker holds tile arena at738304bytes (also704-atom value), but node arena grows1,723,392→13,787,136bytes and total native capacity reaches2,474,798,728bytes. Only the tile workspace is bounded here. Separate keep/replay profiles complete; profiles are diagnostic, not timing-gate replacements.

Final899 fp64/exact22-atom host dispersion, same compiled CPU component:

| Correction | Wall ms | Atom-steps/s | Native peak bytes | Process peak RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| dispersion-none-r1 | 3.503 | 6280.6 | 1951672 | 1943620 |
| dispersion-d3-r1 | 6.958 | 3161.9 | 1951672 | 1944452 |
| dispersion-d4-r1 | 9.904 | 2221.4 | 1951672 | 1944396 |

D3/D4 add98.64%/182.74% whole-compute wall time; same-process ASE medians are3.222ms none,6.440ms D3 and9.153ms D4. These costs exceed3% because they compute additional requested physics synchronously on the host; no dispersion speedup is claimed. Native GPU peak is unchanged. Separate176-atom host-stage/ROCm profiles cover none/D3/D4. Those instrumented wall times are not controlled overhead estimates. The13-worker matrix uses a frozen private source with full controller proof before and after; workers verify pinned component and executed-source hashes. The end proof validates the entire matrix. Failed earlier synthetic-module provenance enumeration remains archived and is not promoted.

## Evidence and reproduction

[The compact index](evidence.json) gives exact ignored local archive paths, sizes, transport and full-index checksums. Full logs, traces, failed attempts, historical helpers and original/derived reports are retained locally, not committed. Copy these local archives before reproducing elsewhere; no public download is promised. Restore beneath an ignored build directory and verify its inventory:

```bash
# Set ARCHIVE to one indexed raw.tar.xz and EXPECTED to its transport SHA256.
printf '%s  %s\n' "$EXPECTED" "$ARCHIVE" | sha256sum -c -
mkdir -p build/amd-evidence-restored
tar -xJf "$ARCHIVE" -C build/amd-evidence-restored
python - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path('build/amd-evidence-restored')
for path,row in json.loads((root/'inventory.json').read_text())['files'].items():
    data=(root/path).read_bytes()
    assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],path
PY
```

The final archive includes `compare_capabilities_main899.py`, its exact source manifests, original reports and strict derived comparisons. Restore R3 and R4 into separate ignored directories. The adapter's `--help` describes its manifest-pinned invocation; it accepts only the seven reviewed capability additions, retaining all other provenance/math/runtime and3% checks. Canonical benchmark entry point remains `python -m bench.suite`; its implementation is identical at948 and899. Model weights/native binaries are not in the raw archives.

Radeon/wave32, #202 trained-model findings, remaining #203 scope, MD/relaxation, graph replay and HIPRTC are not qualified. The older five accepted reports retain their original scopes and local-evidence archive links.

Saved comparison recipe (from archived R3 `final899_gate_sequence.sh`); this requires the retained exact source snapshots and native binaries on RDS, which are not in the raw archives:

```bash
O=/work/e05/e05/ogs353/turbomace-hip-20261111/amd-next-20261112
python3 "$O/compare_capabilities_main899.py" --profile main-899 \
  --baseline "$O/base-on-warm-r1/standard.json" \
  --candidate "$O/final899-on-warm-r1/standard.json" \
  --overlay-manifest "$O/final-899-deploy/integration.json" \
  --candidate-source-root "$O/final-main899-r1" \
  --baseline-extension "$O/base-948abad-on-r1/python/turbomace/_hip.cpython-311-x86_64-linux-gnu.so" \
  --candidate-extension "$O/final-main899-r1/python/turbomace/_hip.cpython-311-x86_64-linux-gnu.so" \
  --suite "$O/base-948abad/bench/suite.py" --output build/replayed-standard.json
# Use mixed.json in both inputs for the eight mixed-system cases.
```