"""Compare conv JIT kernels in two TM_KERNEL_CACHE directories using cuobjdump."""

import argparse
import hashlib
import re
import struct
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

# FileHeader in cpp/src/cuda/cuda_kernel_cache.hpp
HEADER = struct.Struct("<8sI4xQ32s32s")
INSTRUCTION = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?(\w+)", re.M)


def payload(path):
    data = path.read_bytes()
    if data.startswith(b"\x7fELF"):
        return data
    if len(data) >= HEADER.size:
        magic, version, size, key, digest = HEADER.unpack_from(data)
        body = data[HEADER.size:]
        if (magic == b"TMKCUBN\0" and version == 1 and size == len(body)
                and key.hex() == path.stem and hashlib.sha256(body).digest() == digest):
            return body
    raise ValueError(f"Invalid TM_KERNEL_CACHE entry {path}")


def kernels(path):
    with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
        tmp.write(payload(path))
        tmp.flush()
        dump = subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", "--dump-sass", tmp.name], text=True
        )

    resources = dict(re.findall(r"Function\s+(\w+):\s*([^\n]+)", dump))
    sections = re.split(r"Function\s*:\s*(\S+)", dump)
    if len(sections) == 1:
        raise ValueError(f"No SASS found in {path}")
    for name, sass in zip(sections[1::2], sections[2::2]):
        if not re.fullmatch(r"conv_\w+_jit\w*", name):
            continue
        fields = dict(re.findall(r"(\w+):\s*(\d+)", resources.get(name, "")))
        ops = INSTRUCTION.findall(sass)
        if not ops or not {"REG", "LOCAL", "STACK"}.issubset(fields):
            raise ValueError(f"Incomplete cuobjdump output for {name} in {path}")
        yield name, (len(ops), int(fields["REG"]), int(fields["LOCAL"]),
                     int(fields["STACK"]), ops.count("LDL"), ops.count("STL"))


def collect(directory, names):
    results = defaultdict(list)
    for filename in sorted(names):
        for name, metrics in kernels(directory / filename):
            results[name].append((Path(filename).stem, metrics))
    return results


def compare(baseline, candidate):
    files = [{p.name for p in directory.iterdir() if p.suffix == ".cubin"}
             for directory in (baseline, candidate)]
    old, new = files
    print(f"Ignored {len(old & new)} shared cache keys.")
    before = collect(baseline, old - new)
    after = collect(candidate, new - old)
    if not before and not after:
        print("No changed conv JIT kernels.")
        return

    print("Static SASS includes NOPs. LDL/STL counts indicate possible spills, not proof.")
    print(f"{'side':10} {'insns':>8} {'regs':>6} {'local_B':>8} {'stack_B':>8} "
          f"{'LDL':>6} {'STL':>6}  cache key")
    for name in sorted(before.keys() | after.keys()):
        left, right = before[name], after[name]
        if len(left) > 1 or len(right) > 1:
            status = f"ambiguous ({len(left)} baseline, {len(right)} candidate)"
        elif not left or not right:
            status = "candidate only" if right else "baseline only"
        else:
            status = "paired"
        print(f"\n{name} [{status}]")
        for side, rows in (("baseline", left), ("candidate", right)):
            for key, values in rows:
                print("%-10s %8d %6d %8d %8d %6d %6d  %s" % (side, *values, key))
        if len(left) == len(right) == 1:
            delta = tuple(b - a for a, b in zip(left[0][1], right[0][1]))
            print("delta      %+8d %+6d %+8d %+8d %+6d %+6d" % delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Delta is candidate minus baseline.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        compare(args.baseline, args.candidate)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
