# First CUDA calibration cache lookup on a shared filesystem (#1023)

On Baskerville's GPFS, a cache hit in a fresh process cost the same as on node-local NVMe: 151 ms for the first hit
and 56 ms for a second hit in the same process. The cost is hashing, not file access. 93 ms goes to the SHA-256 of
the 110.8 MB native extension, which `_binary_digest` keeps for the rest of the process. 47 ms goes to the 72.6 MB
of model arrays, which `_fingerprint` hashes again on every `autotune` call. About 10 ms is the lookup and the six
confirmation steps.

## Results

MPA-0 medium (`mpa-0-medium.tmace`), fp32, diamond Si with 512 atoms and an automatic skin. Each row is the median
of 8 fresh processes, after a ninth populated the cache. The populating process ran a full calibration and chose
`four`. That took 1.26 s for the first directory, which included compiling schedule kernels into the disk kernel
cache, and 0.36 s for the second. Every later process found the cached schedule.

| Cache directory | Extension digest | Fingerprint, first | Fingerprint, again | First `autotune` hit | Second hit |
|---|---:|---:|---:|---:|---:|
| `/bask` (GPFS, shared) | 93.4 ms | 140.3 ms | 47.3 ms | 151.0 ms | 55.8 ms |
| `$TMPDIR` (local NVMe) | 93.3 ms | 140.1 ms | 47.3 ms | 150.9 ms | 55.6 ms |

The 8 processes in each directory spread by at most 2.4 ms on the first hit and 0.24 ms on the second. Data:
[b200-tune-cache-1023.json](b200-tune-cache-1023.json).

- **The filesystem makes no difference.** The two directories agree to 0.2 ms. Each directory ends up holding two
  95-byte entries, and the lookup, including confirmation, costs about 10 ms in both.
- **The extension digest is SHA-256 throughput.** In memory, SHA-256 of the same 110.8 MB takes 71 ms
  (1.56 GB/s on one Xeon 8568Y+ core). Reading in 1 MiB blocks from the page cache adds about 20 ms. The
  extension was already in the page cache here, because earlier processes had read it. The first read on a node
  after the file changes would add GPFS I/O time. This job could not measure that: it can't drop the page cache.
- **Model hashing repeats on every call.** The second hit in the same process still pays 47 ms: the model's
  72.6 MB of float64 and int32 arrays are hashed each time. A run that calls `autotune` more than once per model
  pays this repeatedly. Caching the fingerprint per program would remove it, if programs are treated as immutable.
  That isn't changed here.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200 and 8 pinned cores.
- **Software:** engine main `d18b9766`, CUDA 13.3, torch 2.9.1+cu130.
- **Cache directories:** `/bask` is IBM Storage Scale (GPFS), shared by every node. `$TMPDIR` is the job's private
  local NVMe.
- **Each process:**
  1. loads the model;
  2. times `_binary_digest` on the extension with an empty `lru_cache`;
  3. times `_fingerprint` twice;
  4. clears the digest cache again;
  5. evaluates the structure once through `TurboMACECalculator`;
  6. times two `autotune(atoms, cache_dir=...)` calls.

  The first `autotune` call therefore starts as it would in a new process.

```sh
python -m bench.tune_cache mpa-0-medium.tmace --dirs /shared/tm-tune $TMPDIR/tm-tune --processes 8 --output tune.json
```

**Not covered:** A100, other shared filesystems such as NFS or Lustre, and a cold page cache.
