# AMD evidence retained outside the source tree

PR271 keeps its five benchmark reports and the trained-model investigation in
`archive/reports/hip-foundation-2026-11.md`. The user requested that bulk benchmark
data stay off main. The 1,604 PR-added raw files are preserved, byte for byte, in
an ignored local archive; no pre-existing main asset was removed.

[The compact index](amd-pr271-evidence-2026-11.json) records the six scopes,
source commit, archive size/checksum and full-index checksum. The archive is:

`D:/TurboMACE/wt/amd-engine-plan/build/pr271-evidence-cleanup/pr271-raw-evidence-948abad.tar.gz`

- Archive: 27,387,378 bytes, SHA256
  `c10d05956da8df970657c8b21a40acb1b17721c44d45e650b9a81fe87a31c818`.
- Embedded `RAW-EVIDENCE-MANIFEST.json`: SHA256
  `c40331cbbd5e9d5317e40e47b5a9caace772f717c8b1c5a06b6f3fa3c3d32e96`.
- Every raw member's length/SHA256 and original Git blob ID were verified before
  removal. The uncompressed files total 126,860,290 bytes. Failed attempts,
  rejected comparisons and earlier source/helper revisions remain included.

This is local retention, not a public download service. Copy the archive from
that workspace before reproducing these historical records elsewhere. Report
references labelled “local evidence archive” identify paths inside the archive.
Model weights and native binaries were never part of these raw Git additions.

## Restore and verify

On Linux/WSL, set the archive location explicitly and restore into an ignored
directory. These commands do not replace files in the source tree:

```bash
export TM_EVIDENCE_ARCHIVE=/mnt/d/TurboMACE/wt/amd-engine-plan/build/pr271-evidence-cleanup/pr271-raw-evidence-948abad.tar.gz
export TM_EVIDENCE_RESTORE="$PWD/build/pr271-evidence-restored"
printf '%s  %s\n' c10d05956da8df970657c8b21a40acb1b17721c44d45e650b9a81fe87a31c818 "$TM_EVIDENCE_ARCHIVE" | sha256sum -c -
mkdir -p "$TM_EVIDENCE_RESTORE"
tar -xzf "$TM_EVIDENCE_ARCHIVE" -C "$TM_EVIDENCE_RESTORE"
python - "$TM_EVIDENCE_RESTORE" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
raw = (root / 'RAW-EVIDENCE-MANIFEST.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'c40331cbbd5e9d5317e40e47b5a9caace772f717c8b1c5a06b6f3fa3c3d32e96'
rows = json.loads(raw)['files']
for row in rows:
    data = (root / row['path']).read_bytes()
    assert len(data) == row['bytes']
    assert hashlib.sha256(data).hexdigest() == row['sha256'], row['path']
    header = b'blob ' + str(len(data)).encode() + b'\0'
    assert hashlib.sha1(header + data).hexdigest() == row['git_blob_sha1']
print(f'Verified {len(rows)} original raw Git blobs')
PY
```

## Replay comparisons and measurements

For example, replay the accepted host-table warm comparisons from their original
JSON inputs. No GPU or new measurement is involved in comparing saved reports:

```bash
e="$TM_EVIDENCE_RESTORE/bench/baselines/hip-host-tables-2026-11/raw/host-tables-210"
python -m bench.suite compare "$e/old-warm/standard.json" "$e/new-warm/standard.json" --output build/restored-standard-compare.json
python -m bench.suite compare "$e/old-warm/mixed.json" "$e/new-warm/mixed.json" --output build/restored-mixed-compare.json
```

A fresh controlled baseline uses the restored configuration, an appropriately
built HIP engine and an otherwise idle matching AMD allocation:

```bash
python -m bench.suite run --config "$TM_EVIDENCE_RESTORE/bench/baselines/hip-mi210-controlled-2026-11/main/baseline-config.json" --output build/replayed-mi210-baseline.json
```

Preserve the report's exact models, hardware/runtime/compiler/BLAS, threads,
precision, radial/output scopes, build provenance and source/import isolation.
The existing 3% threshold and numerical gates remain unchanged; historical
failures must not be treated as accepted comparisons. Per-op profiles are
diagnostics and do not replace uninstrumented whole-call timing.

Canonical checks remain tracked in `scripts/hip/validate.py`,
`qualify_foundation.py`, `qualify_batching.py` and `bench_displacements.py`.
Historical runner/helper copies and original source/configuration manifests are
archive-only records under their original paths; restore them before following
the corresponding report's recipes, and adapt absolute machine/allocation paths
explicitly. They are not substituted for the maintained canonical checks.
