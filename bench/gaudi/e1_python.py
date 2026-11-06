"""E1 (last check): a Synapse graph with a custom TPC kernel inside a Python process with torch loaded.

    source scripts/cluster/sol_gaudi_env.sh; python bench/gaudi/e1_python.py PROGRAM.tmace

Builds run_node.cpp as a shared library with the conda toolchain (what a `_gaudi` extension module
would use), runs the E3 conv forward once through the standalone build/gaudi/run_node, then imports
torch and turbomace (conda's libstdc++ first), loads the library with ctypes, runs the same spec in
process and checks that the output is bitwise identical and that only one libstdc++ is mapped.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GLUE = os.path.join(ROOT, "build", "gaudi", "libtm_bench.so")
SYN_INC, SYN_LIB = "/usr/include/habanalabs", "/usr/lib/habanalabs"


def main() -> int:
    program = sys.argv[1]
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "build", "gaudi")) as tmp:
        lib = os.path.join(tmp, "librun_node.so")
        # The conda linker needs -rpath-link to resolve libSynapse's own dependencies.
        cxx = os.environ.get("CXX", "x86_64-conda-linux-gnu-g++")
        subprocess.run([cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-Dmain=tm_run_node_main", f"-I{SYN_INC}",
                        os.path.join(HERE, "run_node.cpp"), f"-L{SYN_LIB}", f"-Wl,-rpath,{SYN_LIB}",
                        f"-Wl,-rpath-link,{SYN_LIB}:/usr/lib64:/lib64", "-lSynapse", "-ldl", "-o", lib], check=True)
        work = os.path.join(tmp, "fwd")
        subprocess.run([sys.executable, os.path.join(HERE, "e3_conv.py"), program, "--atoms", "300", "--degree", "20",
                        "--reps", "1", "--keep", work], check=True, capture_output=True)
        out = os.path.join(work, "out.bin")
        with open(out, "rb") as f:
            ref = f.read()
        os.remove(out)

        import torch  # noqa: F401
        import turbomace  # noqa: F401
        from turbomace import _core  # noqa: F401

        handle = ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        run = handle._Z16tm_run_node_mainiPPc  # int tm_run_node_main(int, char**)
        run.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        argv = (ctypes.c_char_p * 3)(b"run_node", GLUE.encode(), os.path.join(work, "spec.txt").encode())
        rc = run(3, argv)
        with open(out, "rb") as f:
            got = f.read()
    with open("/proc/self/maps") as f:
        stdcxx = sorted({line.split()[-1] for line in f if "libstdc++" in line})
    ok = rc == 0 and got == ref and len(stdcxx) == 1
    print(f"rc {rc}  bitwise identical {got == ref}  libstdc++ {stdcxx}  {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
