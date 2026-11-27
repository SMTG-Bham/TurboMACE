"""List CUDA porting sites in the native engine and dispersion sources (issue #126)."""

import argparse
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCOPES = ["cpp/src/cuda", "cpp/include/turbomace/cuda*", "cpp/dispersion"]
PATTERNS = {
    "ptx": r"\basm\s*(?:volatile\s*)?\(|\b(?:mma\.sync|cp\.async|cvt\.rna|__cvta_generic_to_shared)\b",
    "subgroup": r"\b(?:warpSize|__shfl\w*|__ballot\w*|__syncwarp|__activemask|__any_sync|__all_sync)\b",
    "width32": r"&\s*31\b|>>\s*5\b|<<\s*5\b|(?:/|%)\s*32\b|\b0xffffffff\b|\b0xffffffffu\b|\bkWarp\w*\b",
    "cooperative": r"\b(?:cooperative_groups|cg::\w+|cudaLaunchCooperativeKernel|cudaOccupancy\w+|cudaDevAttrCooperativeLaunch)\b",
    "jit": r"\b(?:nvrtc\w*|NVRTC\w*|cu(?:Ctx|Module|Func|LaunchKernel)\w*|CU(?:module|function|context)|CUBIN)\b",
    "graph": r"\bcuda(?:Graph\w*|Stream\w*Captur\w*)\b",
    "libraries": r"\b(?:cub::\w+|thrust::\w+|cublas\w*|CUBLAS_\w+|cusolver\w*|cufft\w*|curand\w*)\b",
    "memory": r"\bcuda(?:Malloc\w*|Free\w*|Mem\w*|Host\w*)\b",
    "queues": r"\bcuda(?:Stream\w*|Event\w*|DeviceSynchronize)\b",
    "synchronization": r"\b(?:__syncthreads\w*|__threadfence\w*|atomic(?:Add|CAS|Exch|Max|Min|Or|And|Sub|Xor))\b",
    "arithmetic": r"\b(?:__(?:dadd|ddiv|dmul|dsub|fma)_rn|__\w+_as_\w+|__ldg|__ldcg|__popc|(?:double|float|int|uint)[234])\b",
    "kernel": r"<<<|\b(?:__global__|__device__|__host__|__shared__|__constant__|__launch_bounds__|__grid_constant__|threadIdx|blockIdx|blockDim|gridDim|dim3)\b",
    "runtime": r"\b(?:cuda[A-Z]\w*|cuda_runtime\w*|CUDA_[A-Z_0-9]+|__CUDACC__|__CUDA_ARCH__|CUDART_\w*)\b",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", choices=PATTERNS, help="print every matching source line for this category")
    args = parser.parse_args()
    categories = [args.sites] if args.sites else PATTERNS
    patterns = {key: re.compile(PATTERNS[key]) for key in categories}
    counts = {key: [0, 0] for key in categories}
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", *SCOPES], cwd=ROOT).decode().split("\0")
    for name in sorted(filter(None, paths)):
        path = Path(name)
        if path.suffix not in {".cu", ".cuh", ".cpp", ".hpp", ".h", ".in"} or "tools" in path.parts or not (ROOT / path).is_file():
            continue
        group = int(path.is_relative_to("cpp/dispersion"))
        for number, line in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), start=1):
            for key, pattern in patterns.items():
                if pattern.search(line):
                    counts[key][group] += 1
                    if args.sites:
                        print(f"{name}:{number}: {line.strip()}")
    if not args.sites:
        print(f"{'Candidate lines':18} {'Engine':>8} {'Dispersion':>12}")
        for key, (engine, dispersion) in counts.items():
            print(f"{key:18} {engine:8} {dispersion:12}")


if __name__ == "__main__":
    main()
