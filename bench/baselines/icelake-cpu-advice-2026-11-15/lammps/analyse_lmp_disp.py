"""Tables of lammps.sbatch and misc_icl.sbatch (#318 round 2).
    analyse_lmp_disp.py lammps <job .out>      analyse_lmp_disp.py disp <rows .jsonl>"""
import json
import statistics as st
import sys


def lammps(path):
    bare, lmp = {}, {}
    for line in open(path):
        if line.startswith("BARE "):
            r = json.loads(line[5:])
            bare.setdefault((r["precision"], r["atoms"], r["mode"]), []).append(r["median_ms"])
        elif line.startswith("LMP "):
            kv = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
            lmp.setdefault((kv["prec"], int(kv["atoms"]), kv["lib"], f"{kv['ranks']}x{kv['threads']}"), []).append(
                float(kv["ms_per_step"]))
    print("| prec | atoms | bare graph ms | bare compute ms | LAMMPS 1x16 | 2x8 | 4x4 | 8x2 | 1x16, portable library |")
    print("|---|---:|---|---|---|---|---|---|---|")
    for prec in ("fp32", "fp64"):
        for n in (1080, 10985):
            g = st.median(bare[(prec, n, "graph")])
            cells = [prec, n, f"{g:.1f}", f"{st.median(bare[(prec, n, 'compute')]):.1f}"]
            for lib, lay in (("v4", "1x16"), ("v4", "2x8"), ("v4", "4x4"), ("v4", "8x2"), ("port", "1x16")):
                v = lmp.get((prec, n, lib, lay))
                cells.append(f"{st.median(v):.1f} ({g / st.median(v):.2f}; {min(v):.1f}-{max(v):.1f})" if v else "–")
            print("| " + " | ".join(str(c) for c in cells) + " |")
    print("\nms per step (LAMMPS) or per call (bare engine), median of three rounds; in brackets the bare engine's "
          "graph-mode rate as a share of LAMMPS's (atom-steps/s ratio) and the round range.\n")
    print("| prec | atoms | 2x8 / 1x16 | 4x4 / 1x16 | 8x2 / 1x16 | portable / v4 (1x16) |")
    print("|---|---:|---|---|---|---|")
    for prec in ("fp32", "fp64"):
        for n in (1080, 10985):
            one = st.median(lmp[(prec, n, "v4", "1x16")])
            cells = [prec, n] + [f"{st.median(lmp[(prec, n, 'v4', lay)]) / one:.3f}" for lay in ("2x8", "4x4", "8x2")]
            cells.append(f"{st.median(lmp[(prec, n, 'port', '1x16')]) / one:.3f}")
            print("| " + " | ".join(str(c) for c in cells) + " |")


def disp(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    keys = [k for k in rows[0] if k not in ("round", "threads", "atoms", "size", "maxrss_mb") and not k.endswith("_info")
            and isinstance(rows[0][k], (int, float))]
    by = {}
    for r in rows:
        for k in keys:
            if isinstance(r.get(k), (int, float)):
                by.setdefault((r["atoms"], r["threads"], k), []).append(r[k])
    print("| atoms | threads | " + " | ".join(keys) + " |")
    print("|---:|---:|" + "---|" * len(keys))
    for n, t in sorted({(a, t) for a, t, _ in by}):
        cells = [n, t] + [f"{st.median(by[(n, t, k)]):.1f} ({min(by[(n, t, k)]):.1f}-{max(by[(n, t, k)]):.1f})"
                          if (n, t, k) in by else "–" for k in keys]
        print("| " + " | ".join(str(c) for c in cells) + " |")
    print("\nms, median of three rounds (fresh process each) of the median of warm calls; round range in brackets.")


if __name__ == "__main__":
    {"lammps": lammps, "disp": disp}[sys.argv[1]](sys.argv[2])
