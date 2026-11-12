# HIP host topology-upload reuse (#218)

The real ROCm build, four changed-risk GPU tests and strict 124 comparison pass. The before/after measurements below show reduced cached-copy work and lower whole-call medians on one small fixture, with an explicit temporal-control limitation. No universal or causally isolated speedup is claimed. The implementation/direct-copy reduction, strict regression gate and minimal reversed-order warmed graph/ASE confirmation pass.

The candidate starts from merged main 83ad849b5ebe9faef66c6b4ce9200ff4d5c048d8. Its only production change is `cpp/src/hip/hip_host_engine.hpp`, SHA256 `28904d93f964e0576442e889b166346969c98cbef1c9ccddb36dcb6c762eb3b9`. A successful synchronous host evaluation publishes the owned staging generation. Calls at unchanged nonnegative version/counts reuse species/system/sender/receiver device copies even when fresh equal-valued host arrays have new addresses. Positions and Cartesian shifts still upload on every call. Negative/new versions or changed dimensions rebuild; errors, workspace release and resident/prepared entry clear readiness. Feature and requested-output updates preserve their existing per-call behavior. Shape/type validation and the immutable graph-version contract are unchanged.

| Check | Verified result |
| --- | --- |
| Focused native host contract | 1 pass; queued host-pointer lifetime, 6→2 H2D submissions, fresh arrays/live geometry/features/outputs, versions/counts, partial-copy/compute/geometry errors and release/path invalidation |
| Real target compiler/build | GNU14/ROCm6.3 pass; native 5682d127007ca2b1c74ba727e9d2e40cde3ed86f15c87652c02bb7bffeb4560c |
| Four GPU lifecycle cases | 4 pass in 155.53s; fp64/fp32×exact/spline with embedding/live geometry, outputs, invalid new graph and same-object recovery |
| Baseline reuse | 110 native build inputs byte-identical to merged main; baseline b3af1cc6…b238 reused from its recorded qualified build |
| Runtime/components | Same ON core c235bfec…dddf; strict build settings differences[]; one loaded HIP/one GNU runtime |
| Strict default gate | 116 standard cases pass (-2.9667% to +2.9641%), 8 mixed pass (-0.2179% to +0.7445%); oracle/bitwise checks pass and all 124 native peaks match |
| Whole-compute/ASE cost and transfer profile | 35 total calls/path and two separate trace processes complete; all end source proofs pass |

The four GPU cases compare against a fresh-version CPU oracle so a second cache cannot hide stale geometry. Existing tolerances and bitwise-repeat checks remain unchanged. This is a staging optimization, not a kernel or mathematical-policy change.

## Measured scope

Separate baseline and candidate processes use one seeded 8-atom fp64/exact residual fixture (170 cutoff edges) on the same MI210 UUID 0x6f2327d18f86aa35. Each path measures 35 completed calls after 5 warmups: cached `compute_graph`, full `compute` including host neighbor construction, and real ASE property/state checks with alternating sub-skin position changes. No timing wrapper is active inside these loops. Source inventories are checked before and after each process; all loaded source/native/core/runtime pins pass. All three baseline/candidate result hashes and same-geometry bitwise repeats match.

| Path | Baseline ms | Candidate ms | Observed wall change | Baseline atom-steps/s | Candidate atom-steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| compute_graph | 4.197714 | 4.081097 | -2.778% | 1905.8 | 1960.3 |
| compute | 4.754890 | 4.626201 | -2.706% | 1682.5 | 1729.3 |
| ase | 4.899863 | 4.823683 | -1.555% | 1632.7 | 1658.5 |

Minimal confirmation reverses the process order to **candidate then baseline**, with35 total warmed calls/path and no additional graph/ASE matrix:

| Path | Baseline ms | Candidate ms | Observed wall change | Baseline atom-steps/s | Candidate atom-steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| compute_graph | 4.205132 | 4.115333 | -2.135% | 1902.4 | 1943.9 |
| ase | 4.946855 | 4.853972 | -1.878% | 1617.2 | 1648.1 |

Both reverse-process end source proofs pass, outputs match bitwise and native-owned peaks remain1,710,356bytes graph/2,019,004bytes ASE. Reverse RSS is2,046,916KiB baseline and2,045,888KiB candidate; its direction changes between pairs, so no host-memory saving is inferred. The lower graph/ASE medians in both phased orders support keeping the measured optimization. These are two order pairs, not a continuous interleaved ABBA design.

In the initial pair baseline runs precede candidate runs; this is not an interleaved ABBA experiment. Full `compute` creates negative-version graphs on every call and does not skip topology uploads, so its 2.706% reduction is an control without upload reuse, not evidence of benefit from upload reuse. Temporal variation or other compilation/runtime effects prevent assigning the full graph/ASE differences to this cache. The reverse pair confirms lower graph/ASE medians after changing order, but the exact percentage still is not universally or causally isolated. These are small synthetic observations, not trained-model or medium-system speed promises.

compute_graph sample MAD: baseline 5.991µs, candidate 6.281µs. compute sample MAD: baseline 7.735µs, candidate 12.334µs. ase sample MAD: baseline 5.229µs, candidate 7.544µs.

Native-owned peaks match: 1,710,356bytes for graph/compute and 2,019,004bytes for ASE. Whole-process peak RSS is 2,046,468KiB baseline and 2,047,300KiB candidate (+832KiB); it includes imports/export/setup and is cumulative across paths, not an incremental allocation measurement. The 124-case regression archive additionally has identical native-owned peaks in every pair and pre-validation RSS ratios 0.998726–1.002287.

The separate diagnostic profiles one new graph generation and one stable hit. Stable HostEngine asynchronous H2D submissions fall 6→2 and 5696→4272bytes; D2H count 4 is unchanged. First-generation H2D staging remains 6 on both builds, and native graph construction separately adds 13 synchronous metadata uploads. The surviving cached H2D copies are positions and Cartesian shifts. Nested CPU scopes cover real whole-compute neighbor construction, ASE skin/geometry handling and the native boundary; HIP API/kernel events distinguish transfer/inference/readback. Python work outside the native scope includes validation/packing ; validation and packing are aggregated in that scope. The failed first trace-only wrapper attempt is retained; it failed before profiling and did not affect the uninstrumented timing results. Count HostEngine **asynchronous H2D staging** separately from native graph construction's additional synchronous metadata uploads. Positions/shifts and requested D2H outputs remain. Instrumented trace timings are not the wall-time gate. Pinned staging and further batching were considered but are not added without evidence that they improve the measured bottleneck.

Native-owned capacity excludes Torch, hipBLAS/runtime/driver, pinned/external allocations and padding. Process RSS includes fixture/export/import allocations and allocator retention; it is cumulative across the three paths within each process, not an incremental per-path host allocation. Reports distinguish graph scope from full compute/ASE.

## Retention and reproduction

[The compact index](evidence.json) records exact local archive sizes/SHA256, inventory checksums and component/helper pins. Full logs, traces, original reports, source inventories and failed diagnostic attempts remain ignored locally; no public download is promised. Model weights/native binaries are not in the raw archives. Shared archives also contain other next-set evidence; this report uses only their 218 and matched-baseline records and makes no claim for those other issues. The31-file third archive contains the first timing/trace evidence; the36-file fifth archive adds the minimal reverse confirmation and separate CBLAS investigations outside this issue.

Restore each archive into its own ignored build directory, check its transport SHA256 against the index, then verify every indexed length/hash:

```bash
# Set ARCHIVE to an indexed local raw.tar.xz; use a fresh restore directory.
printf '%s  %s\n' "$EXPECTED_SHA256" "$ARCHIVE" | sha256sum -c -
mkdir -p build/next-r2-restored
tar -xJf "$ARCHIVE" -C build/next-r2-restored
python - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path('build/next-r2-restored')
for row in json.loads((root/'inventory.json').read_text())['files']:
    data=(root/row['path']).read_bytes()
    assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],row['path']
PY
```

Existing Radeon/wave32, trained-model #202, remaining #203, MD/relax and graph-replay limits are unchanged. This report does not qualify another backend or issue.

## Saved strict comparisons

Restore the verified R2 archive under an ignored directory and verify every `inventory.json` entry before replaying:

```bash
python -m bench.suite compare build/next-r2-restored/matched-baseline-final899/standard.json build/next-r2-restored/default-218/standard.json --output build/replayed-218-standard.json
python -m bench.suite compare build/next-r2-restored/matched-baseline-final899/mixed.json build/next-r2-restored/default-218/mixed.json --output build/replayed-218-mixed.json
```

These compare saved reports; they do not repeat GPU work. The unchanged benchmark comparator requires no capability normalization for #218. Original build/native/runtime provenance is retained, and native reuse is tied to 110 byte-identical build inputs. Rebuilding/re-measuring requires the explicitly pinned native/core/runtime/source inventories; saved raw archives do not contain model weights or native binaries.
